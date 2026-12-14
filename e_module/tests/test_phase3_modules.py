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
    estimate_environment_blind,
    plan_dynamic_segments,
)
from e_module.config import SAMPLE_RATE
from e_module.dual_asr_eval import _match_term, clean_for_cer, compute_cer, compute_field_recall_and_ker, compute_term_accuracy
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
    verify_medical_utterance,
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
        rt.close()


def test_blind_env_estimation_and_selector_v2():
    ctrl = AdaptiveSpeechController()
    sr = 16000
    rng = np.random.default_rng(7)
    # 1. Quiet floor -> blind estimate quiet -> natural/raw
    quiet_clip = (rng.normal(0.0, 0.001, size=sr)).astype(np.float32)
    env_q = estimate_environment_blind(quiet_clip, sr=sr)
    assert env_q.env_type == "quiet" and env_q.estimated_snr_db >= 28.0
    p_q = ctrl.decide(env_q, UserProfile("u", 1.0, False, 0), SemanticContext("multi_field_confirm", 2, [], [], False, 20))
    assert p_q.selected_strategy == "raw" and p_q.base_speed == 1.0

    # 2. Loud wideband noise -> blind low SNR + white_noise -> adaptive_clear_speech
    loud_white = (rng.normal(0.0, 0.14, size=sr)).astype(np.float32)
    env_w = estimate_environment_blind(loud_white, sr=sr)
    assert env_w.estimated_snr_db <= 4.0 and env_w.env_type == "white_noise"
    p_w = ctrl.decide(env_w, UserProfile("u", 1.0, False, 0), SemanticContext("multi_field_confirm", 2, [], [], False, 20))
    assert p_w.selected_strategy == "adaptive_clear_speech" and p_w.key_field_speed < 1.0

    # 3. Mild & moderate regimes stay intact speed without over-fragmenting
    p_mild = ctrl.decide(EnvironmentProfile("multi_talker", 18.0), UserProfile("u"), SemanticContext())
    p_mod = ctrl.decide(EnvironmentProfile("public_indoor", 8.0), UserProfile("u"), SemanticContext())
    assert p_mild.selected_strategy == "multiband_eq" and p_mild.key_field_speed == 1.0
    assert p_mod.selected_strategy == "noise_aware_eq" and p_mod.key_field_speed == 1.0


def test_hhmm_time_equivalence_and_negation_polarity_flip():
    hyp = "门诊取号时间是上午8点05分到11点半，下午1点半到4点半。"
    hc = clean_for_cer(hyp)
    for t in ("08:05", "11:30", "13:30", "16:30"):
        assert _match_term(t, hyp, hc)
    assert not _match_term("14:30", "下午两点见", clean_for_cer("下午两点见"))
    assert not _match_term("08:00", "上午8点半", clean_for_cer("上午8点半"))

    class _PolarityFlipEval:
        sensevoice = True
        zipformer = True

        def transcribe_sensevoice(self, wav, sr):
            return "头疼三天目前在吃药", 5.0

        def transcribe_zipformer(self, wav, sr):
            return "头疼三天目前在吃药", 6.0

    t = np.arange(int(1.2 * SAMPLE_RATE)) / float(SAMPLE_RATE)
    wav = (0.2 * np.sin(2.0 * np.pi * 300.0 * t)).astype(np.float32)
    res_flip = verify_medical_utterance(
        wav, SAMPLE_RATE, "头疼三天，目前没有吃药。", _PolarityFlipEval(), use_dual_asr=True, negation_terms=["没有吃药"]
    )
    assert res_flip.passed is False and "negation_polarity_flip" in res_flip.issues

    class _DisagreeEval:
        sensevoice = True
        zipformer = True

        def transcribe_sensevoice(self, wav, sr):
            return "目前用药阿司匹", 4.0

        def transcribe_zipformer(self, wav, sr):
            return "目前用药阿司匹林", 5.0

    res_ok = verify_medical_utterance(
        wav, SAMPLE_RATE, "目前用药阿司匹林。", _DisagreeEval(), use_dual_asr=True, drug_terms=["阿司匹林"]
    )
    assert res_ok.passed is True


def test_e_service_fail_closed_quality_guard_blocks_playback(tmp_path: Path):
    class _CleanToneSynth:
        def synthesize(self, text: str, output_wav: Path, **kwargs):
            from e_module.tts_common import SynthResult, _save_normalized_int16_wav

            sr = SAMPLE_RATE
            t = np.arange(int(1.4 * sr)) / float(sr)
            w = (0.25 * np.sin(2.0 * np.pi * 320.0 * t)).astype(np.float32)
            _save_normalized_int16_wav(w, output_wav, sr)
            return SynthResult(
                wav_path=str(output_wav), sample_rate=sr, num_samples=len(w), audio_duration_s=1.4,
                frontend_ms=0.5, tacotron2_ms=5.0, vocoder_ms=5.0, postprocess_ms=0.5, total_ms=11.0,
                rtf=0.01, cache_hit=False, hit_max_steps=False, quantized=False,
                quantize_mode="mock", vocoder_mode="mock", mode="mock", trace={},
            )

    class _RejectAllEval:
        sensevoice = True
        zipformer = True

        def transcribe_sensevoice(self, wav, sr):
            return "主要不适头疼，目前在吃药", 5.0

        def transcribe_zipformer(self, wav, sr):
            return "主要不适头疼，目前在吃药", 5.0

    player = MockAudioPlayer(speed_factor=0.0)
    guard = SpeechQualityGuard(evaluator=_RejectAllEval(), max_retries=2)
    svc = EModuleService(
        synthesizer=_CleanToneSynth(),
        player=player,
        work_dir=tmp_path / "fail_closed",
        enable_pipelined=True,
        quality_guard=guard,
        quality_policy="selective",
    )
    svc.handle_turn_context(make_turn_context("s-fc", 1, "confirming", "yes_no", ["current_medication"], "2026-12-14"))
    res, listen = svc.handle_reply_request(
        make_reply_request("s-fc", 1, "r-fc-1", "您说的是头疼，目前没有吃药，对吗？", action="restate_confirm")
    )
    assert res["payload"]["status"] == "failed"
    assert res["payload"]["error_code"] == "quality_guard_rejected"
    assert player.played_paths == []  # Strictly blocked before playback
    assert svc.mic_open is False and listen is None
    assert res["payload"]["timing"]["needs_clarification"] is True
    assert res["payload"]["timing"]["record_mutated"] is False
    assert res["payload"]["timing"]["quality_guard"]["retry_count"] == 2


def test_multimodal_live_c_and_e_session_and_handoff(tmp_path: Path):
    rt = MultimodalRuntime(db_path=tmp_path / "live_mm.sqlite3", monitor_trace_path=tmp_path / "live_trace.jsonl", lazy_models=True)
    try:
        rt.start_live_session(session_id="sess-live-test")
        rt.handle_patient_action("user_utterance", "头疼")
        rt.handle_patient_action("user_utterance", "两天")
        rt.handle_patient_action("user_utterance", "没有吃药")
        st_corr = rt.handle_patient_action("user_utterance", "不对，不是两天，是三天")
        assert st_corr["gate_state"] == "WAIT_CONFIRM"
        dur_card = next(c for c in st_corr["cards"] if c["field"] == "duration")
        assert dur_card["value"] == "三天" and dur_card["corrected"] is True

        # Step 1 confirm -> saves unshared draft & asks patient for doctor handoff consent
        st_ask = rt.handle_patient_action("confirm")
        assert st_ask["awaiting_handoff"] is True
        sid = st_ask["authorized_summary_id"]
        assert rt.handoff_store.read_handoff(sid)["status"] == "not_shared"

        # Step 2 confirm -> real C+E patient consent authorization -> shared on /doctor
        st_done = rt.handle_patient_action("confirm")
        assert st_done["gate_state"] == "CONFIRMED_SHARED"
        shared = rt.handoff_store.read_handoff(sid)
        assert shared["status"] == "shared"
        assert shared["fields"]["duration"]["value"] == "三天"
    finally:
        rt.close()


def test_multimodal_threading_confirm_and_reset(tmp_path: Path):
    import json
    import threading
    import urllib.request
    from e_module.multimodal_app import MultimodalRuntime, create_multimodal_server

    rt = MultimodalRuntime(db_path=tmp_path / "thread_mm.sqlite3", monitor_trace_path=tmp_path / "thread_trace.jsonl", lazy_models=True)
    server = None
    try:
        # Seed live session on the main thread (matches --demo-seed startup pattern)
        rt.start_live_session(
            session_id="sess-thread-check",
            seed_turns=["头疼", "两天", "没有吃药", "不对，不是两天，是三天"],
        )
        server = create_multimodal_server(rt, host="127.0.0.1", port=0)
        port = server.server_address[1]
        th = threading.Thread(target=server.serve_forever, daemon=True)
        th.start()

        def _post(path: str, body: dict) -> dict:
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}{path}",
                data=json.dumps(body).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as resp:
                assert resp.status == 200
                return json.loads(resp.read().decode("utf-8"))

        # Step 1 & Step 2 confirm executed inside HTTP worker threads
        st1 = _post("/api/patient/action", {"action": "confirm", "text": ""})
        assert st1["awaiting_handoff"] is True
        st2 = _post("/api/patient/action", {"action": "confirm", "text": ""})
        assert st2["gate_state"] == "CONFIRMED_SHARED"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/handoffs", timeout=10) as resp:
            handoffs = json.loads(resp.read().decode("utf-8"))["handoffs"]
        assert any(h["summary_id"] == st2["authorized_summary_id"] and h["status"] == "shared" for h in handoffs)

        # Reset session across threads must not hit SQLite thread-affinity failure
        st3 = _post("/api/patient/action", {"action": "reset_session", "text": ""})
        assert st3["session_id"] != "sess-thread-check" and st3["gate_state"] == "COLLECTING"
    finally:
        if server is not None:
            server.shutdown()
            server.server_close()
        rt.close()
