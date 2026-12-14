"""Unit and integration tests for Phase 3 modules (Quantization, Adaptive Speech, Quality Guard, Multimodal UI)."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import onnx
import pytest

from e_module.adaptive_speech import (
    ENHANCEMENT_METHODS,
    AdaptiveSpeechController,
    EnvironmentProfile,
    PersonalizedVoiceStore,
    SemanticContext,
    UserProfile,
    analyze_environment,
    apply_acoustic_enhancement,
    plan_dynamic_segments,
)
from e_module.config import SAMPLE_RATE
from e_module.dual_asr_eval import compute_cer, compute_field_recall_and_ker, compute_term_accuracy
from e_module.e_service import EModuleService
from e_module.audio_player import MockAudioPlayer
from e_module.events import make_reply_request, make_turn_context
from e_module.fetch_models import SHERPA_MODELS_DIR
from e_module.handoff_store import HandoffStore
from e_module.multimodal_app import MultimodalRuntime, create_multimodal_server, seed_multimodal_demo_data
from e_module.onnx_quantizer import (
    MatchaTokenizerFrontend,
    quantize_onnx_model,
    vocos_istft_numpy,
)
from e_module.quality_guard import (
    SpeechQualityGuard,
    VerificationTier,
    check_audio_signal,
)
from e_module.tts_backends import AdaptiveBackendRouter, AdaptivePromptCache, create_tts_engine


def test_quantize_preserves_metadata_and_istft(tmp_path: Path):
    vocos_src = SHERPA_MODELS_DIR / "vocos-22khz-univ.onnx"
    matcha_dir = SHERPA_MODELS_DIR / "matcha-icefall-zh-baker"
    if not vocos_src.is_file() or not matcha_dir.is_dir():
        pytest.skip("Sherpa Matcha+Vocos models not present")

    dst = tmp_path / "vocos_dyn.onnx"
    info = quantize_onnx_model(
        vocos_src,
        dst,
        scheme="dynamic_int8_perchannel",
        calibration_feeds=[{"mels": np.zeros((1, 80, 40), dtype=np.float32)}],
    )
    assert info["ort_runnable"] is True
    assert info["compression_ratio"] > 2.0
    m = onnx.load(str(dst), load_external_data=False)
    meta = {p.key: p.value for p in m.metadata_props}
    assert meta.get("model_type") == "vocos"
    assert meta.get("sample_rate") == "22050"

    fe = MatchaTokenizerFrontend(matcha_dir)
    clauses = fe.encode_clauses("康复科张医生，对吗？")
    ids = clauses[0][0][0].tolist()
    assert fe.space_id not in ids
    assert ids[0] == fe.pad_id and ids[-1] == fe.pad_id

    wav = vocos_istft_numpy(np.ones((1, 513, 12), dtype=np.float32) * 0.1, np.ones((1, 513, 12), dtype=np.float32), np.zeros((1, 513, 12), dtype=np.float32))
    assert wav.size > 0 and np.all(np.isfinite(wav))


def test_adaptive_controller_scenarios_and_no_clipping(tmp_path: Path):
    ctrl = AdaptiveSpeechController()
    store = PersonalizedVoiceStore(tmp_path / "voice.sqlite3")
    u_slow = store.record_slow_down_request("u_p01", step=0.10)
    assert u_slow.explicit_slow_request is True
    assert u_slow.preferred_rate_scale == pytest.approx(0.90, abs=1e-3)

    # 1. Quiet low-risk -> natural
    p_quiet = ctrl.decide(
        EnvironmentProfile("quiet", 35.0),
        UserProfile("u0", 1.0, False, 0),
        SemanticContext("prompt", 0, [], [], False, 12),
    )
    assert p_quiet.strategy_mode == "natural"
    assert p_quiet.pause_ms <= 200

    # 2. Repeated relisten -> reinforced_restate with tighter segment bounds
    p_rep = ctrl.decide(
        EnvironmentProfile("public_indoor", 10.0),
        UserProfile("u0", 1.0, False, 2),
        SemanticContext("multi_field_confirm", 2, [{"field": "duration", "spoken_text": "三天"}], [], False, 24),
    )
    assert p_rep.strategy_mode == "reinforced_restate"
    assert p_rep.max_segment_chars <= 12
    assert p_rep.pause_ms >= 300

    # 3. Correction restatement -> highlights corrected field
    sem_corr = SemanticContext(
        "correction_restate",
        2,
        [{"field": "duration", "spoken_text": "三天"}],
        ["duration"],
        False,
        24,
    )
    p_corr = ctrl.decide(EnvironmentProfile("quiet", 30.0), UserProfile("u0"), sem_corr)
    assert p_corr.strategy_mode == "reinforced_restate"
    assert p_corr.corrected_field_speed < p_corr.base_speed
    _, segs = plan_dynamic_segments("已帮您把持续时间改到三天，康复科张医生，对吗？", sem_corr, p_corr)
    assert any("三天" in s.text and s.is_key_field for s in segs)

    # 4. All 6 acoustic enhancement methods stay bounded without clipping
    t = np.arange(SAMPLE_RATE) / float(SAMPLE_RATE)
    tone = (0.35 * np.sin(2.0 * np.pi * 440.0 * t) + 0.15 * np.sin(2.0 * np.pi * 2400.0 * t)).astype(np.float32)
    env_noisy = analyze_environment((0.08 * np.random.default_rng(1).standard_normal(SAMPLE_RATE)).astype(np.float32), sr=SAMPLE_RATE, known_snr_db=5.0)
    for method in ENHANCEMENT_METHODS:
        out = apply_acoustic_enhancement(tone, sr=SAMPLE_RATE, method=method, env=env_noisy, plan=p_rep)
        assert float(np.max(np.abs(out))) <= 0.93
        assert float(np.mean(np.abs(out) >= 0.985)) == 0.0
    store.close()


def test_quality_guard_signal_and_tier_logic():
    sr = SAMPLE_RATE
    t = np.arange(int(1.8 * sr)) / float(sr)
    clean_speech_like = (0.25 * np.sin(2.0 * np.pi * 320.0 * t) * np.exp(-0.3 * t)).astype(np.float32)
    clean_speech_like[-int(0.1 * sr) :] *= np.linspace(1.0, 0.05, int(0.1 * sr), dtype=np.float32)

    ok_sig = check_audio_signal(clean_speech_like, sr, "请问您想约哪天？")
    assert ok_sig.passed is True

    # Silence fault
    silent = (clean_speech_like * 0.005).astype(np.float32)
    assert "silence_abnormal" in check_audio_signal(silent, sr, "请问您想约哪天？").issues

    # Clipping fault
    clipped = np.clip(clean_speech_like * 12.0, -0.999, 0.999).astype(np.float32)
    assert "clipping_distortion" in check_audio_signal(clipped, sr, "请问您想约哪天？").issues

    # Tier classification
    guard = SpeechQualityGuard(evaluator=None)
    assert guard.classify_tier("您好，请慢慢说", action="greeting") == VerificationTier.TIER_0_SIGNAL_ONLY
    assert guard.classify_tier("复诊请带好医保卡", action="faq") == VerificationTier.TIER_1_SAMPLED
    assert guard.classify_tier("目前没有吃药，对吗？", action="restate_confirm") == VerificationTier.TIER_2_FULL_ASR

    # Never mutates clinical records even on signal failure
    rep = guard.check_wav(silent, sr, "目前没有吃药，对吗？", policy="selective", action="restate_confirm")
    assert rep.passed is False
    assert rep.record_mutated is False


def test_dual_asr_scoring_helpers_and_adaptive_routing():
    assert compute_cer("目前没有吃药", "目前没有吃药") == 0.0
    rec, ker = compute_field_recall_and_ker("康复科张医生12月5日下午两点半", ["康复科", "张医生", "12月5日", "14:30"])
    assert rec == 1.0 and ker == 0.0
    neg_miss = compute_term_accuracy("目前在吃药", ["没有吃药"], is_negation=True)
    assert neg_miss == 0.0

    cache = AdaptivePromptCache(max_entries=4, prewarm_min_hits=2)
    for idx, k in enumerate(("a", "b", "c", "d", "a", "e")):
        cache.record_access(k, was_hit=(idx == 4))
    st = cache.stats()
    assert st["entries"] == 4 and st["evictions"] == 1

    router = AdaptiveBackendRouter()
    b_high_cpu, _ = router.select(tier=0, cpu_load_pct=85.0, has_key_fields=False)
    b_t2_high_cpu, _ = router.select(tier=2, cpu_load_pct=85.0, has_key_fields=True)
    assert b_high_cpu == "piper_zh_xiaoya_int8"
    assert b_t2_high_cpu == "matcha_vocos"


def test_handoff_authorized_history_isolation(tmp_path: Path):
    store = HandoffStore(tmp_path / "hist.sqlite3")
    store.save_summary(
        summary_id="sum-h1",
        session_id="sess-h1",
        revision=1,
        fields={"chief_complaint": {"value": "头疼", "source": "self_report"}, "duration": {"value": "两天", "source": "self_report"}},
        shared=False,
    )
    store.save_summary(
        summary_id="sum-h1",
        session_id="sess-h1",
        revision=2,
        fields={"chief_complaint": {"value": "头疼", "source": "self_report"}, "duration": {"value": "三天", "source": "self_report"}},
        shared=False,
    )
    # Hidden before patient authorization
    assert store.read_authorized_history("sum-h1")["status"] == "not_shared"
    assert store.read_authorized_history("sum-h1")["history"] == []

    assert store.authorize_handoff("sum-h1", revision=2) is True
    hist = store.read_authorized_history("sum-h1")
    assert hist["status"] == "shared"
    all_changes = [ch for entry in hist["history"] for ch in entry["changes"]]
    assert any(ch["field"] == "duration" and ch["old_value"] == "两天" and ch["new_value"] == "三天" and ch["action"] == "corrected" for ch in all_changes)

    # Hidden again after revoke
    store.revoke_handoff("sum-h1")
    assert store.read_authorized_history("sum-h1")["status"] == "not_shared"
    assert store.read_authorized_history("sum-h1")["history"] == []
    store.close()


def test_e_service_with_optional_quality_guard(tmp_path: Path):
    class _DummySynth:
        def synthesize(self, text: str, output_wav: Path, **kwargs):
            from e_module.tts_common import SynthResult, _save_normalized_int16_wav

            sr = SAMPLE_RATE
            t = np.arange(int(1.2 * sr)) / float(sr)
            w = (0.25 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
            w[-int(0.1 * sr) :] *= np.linspace(1.0, 0.05, int(0.1 * sr), dtype=np.float32)
            _save_normalized_int16_wav(w, output_wav, sr)
            return SynthResult(
                wav_path=str(output_wav),
                sample_rate=sr,
                num_samples=len(w),
                audio_duration_s=1.2,
                frontend_ms=1.0,
                tacotron2_ms=10.0,
                vocoder_ms=10.0,
                postprocess_ms=1.0,
                total_ms=22.0,
                rtf=0.02,
                cache_hit=False,
                hit_max_steps=False,
                quantized=False,
                quantize_mode="mock",
                vocoder_mode="mock",
                mode="mock",
                trace={},
            )

    guard = SpeechQualityGuard(evaluator=None)
    svc = EModuleService(
        synthesizer=_DummySynth(),
        player=MockAudioPlayer(speed_factor=0.0),
        work_dir=tmp_path / "svc",
        quality_guard=guard,
        quality_policy="selective",
    )
    svc.handle_turn_context(make_turn_context("s1", 1, "collecting", "targeted", ["appointment_date"], "2026-12-14"))
    res, _ = svc.handle_reply_request(make_reply_request("s1", 1, "r1", "请问您想约哪天？", action="ask_date"))
    assert res["payload"]["status"] == "completed"
    assert "quality_guard" in res["payload"]["timing"]


def test_multimodal_server_routes_and_apis(tmp_path: Path):
    rt = MultimodalRuntime(db_path=tmp_path / "mm.sqlite3", monitor_trace_path=tmp_path / "missing.jsonl", lazy_models=True)
    seed_multimodal_demo_data(rt)
    server = create_multimodal_server(rt, host="127.0.0.1", port=0)
    port = server.server_address[1]
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        for route in ("/patient", "/doctor", "/monitor", "/workbench"):
            with urlopen(f"http://127.0.0.1:{port}{route}") as resp:
                assert resp.status == 200
                assert "E 模块" in resp.read().decode("utf-8")

        with urlopen(f"http://127.0.0.1:{port}/api/handoff_history/sum-p001-demo") as resp:
            hd = json.loads(resp.read().decode("utf-8"))
            assert hd["status"] == "shared" and len(hd["history"]) >= 3

        with urlopen(f"http://127.0.0.1:{port}/api/monitor/snapshot") as resp:
            ms = json.loads(resp.read().decode("utf-8"))
            assert len(ms["modules"]) == 5

        req_rev = Request(f"http://127.0.0.1:{port}/api/handoff_revoke/sum-p001-demo", method="POST", data=b"{}")
        with urlopen(req_rev) as resp:
            rv = json.loads(resp.read().decode("utf-8"))
            assert rv["revoked"] is True
    finally:
        server.shutdown()
        server.server_close()
        rt.handoff_store.close()
        rt.voice_store.close()
