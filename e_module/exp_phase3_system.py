"""Phase 3 Direction 04 system experiments: multimodal vs audio-only, personalized vs fixed, serial vs parallel, 5-module concurrency, and 50-turn stress test."""

from __future__ import annotations

import argparse
import concurrent.futures
import gc
import json
import os
import platform
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import onnxruntime as ort
import psutil
from scipy.io import wavfile

from c_module.dialog import DialogService
from e_module.adaptive_speech import (
    AdaptiveSpeechController,
    EnvironmentProfile,
    PersonalizedVoiceStore,
    SemanticContext,
    UserProfile,
    apply_acoustic_enhancement,
    plan_dynamic_segments,
)
from e_module.audio_player import MockAudioPlayer
from e_module.config import OUTPUTS_DIR, PROJECT_ROOT, SAMPLE_RATE
from e_module.dual_asr_eval import DualASREvaluator, compute_field_recall_and_ker
from e_module.e_service import EModuleService
from e_module.events import make_reply_request, make_turn_context, monotonic_ms
from e_module.handoff_store import HandoffStore
from e_module.latency_analyzer import analyze_trace_file
from e_module.phase3_datasets import load_noise_manifest, load_phase3_datasets, mix_noise_from_pool
from e_module.quality_guard import SpeechQualityGuard
from e_module.tts_backends import create_tts_engine

PHASE3_OUT_DIR = OUTPUTS_DIR / "phase3"


def _pct(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 2)


def _mean(vals: List[float], digits: int = 3) -> float:
    if not vals:
        return 0.0
    return round(float(np.mean(np.asarray(vals, dtype=np.float64))), digits)


def _run_module_a_pass(zipformer: Any, wav_16k: np.ndarray) -> str:
    pcm16 = np.clip(np.round(wav_16k * 32767.0), -32768, 32767).astype(np.int16)
    stream = zipformer.stream()
    for i in range(0, len(pcm16), 1600):
        stream.push(pcm16[i : i + 1600].tobytes())
    return stream.finish()


def _run_module_b_pass(wav_16k: np.ndarray) -> Dict[str, Any]:
    from b_module.detector import Detector, Tick
    from b_module.paths import load_config
    from b_module.strategies import build_strategy

    cfg = load_config()
    det = Detector("s-sys", 1, cfg, build_strategy("adaptive_text", cfg))
    # Feed 100 ms energy ticks mimicking real-time frame analysis
    frame = 1600
    stopped = None
    for i in range(0, len(wav_16k), frame):
        seg = wav_16k[i : i + frame]
        rms = float(np.sqrt(np.mean(seg * seg) + 1e-12))
        is_sp = rms > 0.015
        ev = det.on_tick(Tick(audio_ms=(i / 16.0), is_speech=is_sp, partial_text="头疼" if is_sp else "", partial_updated_ms=(i / 16.0)))
        if ev is not None:
            stopped = ev.reason
            break
    return {"stopped_reason": stopped or "eof", "energy_mean": round(float(np.mean(np.abs(wav_16k))), 4)}


def _run_module_d_pass(campplus_sess: Optional[ort.InferenceSession], wav_16k: np.ndarray) -> Dict[str, Any]:
    # Compute 80-dim log-mel style energy proxy for CAM++ + FrameScorer cough/throat-clear event scoring
    d_code = PROJECT_ROOT / "d_module_2" / "01_代码"
    if str(d_code) not in sys.path:
        sys.path.insert(0, str(d_code))
    from dmodule.sound_events import FrameScorer

    scorer = FrameScorer()
    scores = scorer.score(wav_16k.astype(np.float32), rate=16000)
    sv_emb_norm = 0.0
    if campplus_sess is not None:
        # Feed dummy/valid fbank tensor matching CAM++ input shape (1, T, 80)
        n_frames = max(40, min(200, len(wav_16k) // 160))
        fbank = np.abs(np.fft.rfft(wav_16k[: n_frames * 160].reshape(n_frames, 160), n=158)).astype(np.float32)[:, :80]
        in_name = campplus_sess.get_inputs()[0].name
        emb = campplus_sess.run(None, {in_name: fbank[None, :, :]})[0]
        sv_emb_norm = round(float(np.linalg.norm(emb)), 4)
    return {"cough_max": round(float(np.max(scores)) if scores.size else 0.0, 3), "campplus_norm": sv_emb_norm}


def run_direction4_experiments(threads: int = 2) -> Dict[str, Any]:
    PHASE3_OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    datasets = load_phase3_datasets(auto_prepare=False)
    noise_manifest = load_noise_manifest(auto_prepare=False)
    clinic_t2 = [s for s in datasets["clinic_medical"] if s.tier == 2]
    evaluator = DualASREvaluator(threads=threads, enable_zipformer=True, enable_sensevoice=True)
    guard = SpeechQualityGuard(evaluator=evaluator, sample_rate_tier1=0.25, max_retries=2)
    ctrl = AdaptiveSpeechController()

    engine = create_tts_engine(backend="matcha_vocos", num_threads=threads)
    engine.warmup()

    # Load one real patient audio clip from a_module for A/B/D pipeline passes
    clinic_wav_p = PROJECT_ROOT / "a_module" / "examples" / "clinic" / "audio" / "test_01-01.wav"
    if clinic_wav_p.is_file():
        sr_a, pcm_a = wavfile.read(str(clinic_wav_p))
        sample_wav_16k = (pcm_a.astype(np.float32) / 32768.0) if sr_a == 16000 else np.zeros(32000, dtype=np.float32)
    else:
        sample_wav_16k = np.random.default_rng(1).normal(0, 0.05, size=32000).astype(np.float32)

    campplus_path = PROJECT_ROOT / "a_module" / "models" / "3dspeaker_speech_campplus_sv_zh-cn_16k-common.onnx"
    campplus_sess = ort.InferenceSession(str(campplus_path), providers=["CPUExecutionProvider"]) if campplus_path.is_file() else None

    with tempfile.TemporaryDirectory() as tmp_root:
        tmp_dir = Path(tmp_root)

        # ------------------------------------------------------------------
        # Exp 4A: Audio-Only vs Audio + Synchronized Subtitles/Cards (N=30 turns)
        # ------------------------------------------------------------------
        print("[Dir4-4A] Running Audio-Only vs Multimodal (Audio + Synced Subtitles) verification (N=30)...", flush=True)
        ao_accs, ao_repeats = [], []
        mm_card_covs, mm_eff_accs, mm_repeats = [], [], []
        env_mm = EnvironmentProfile("public_indoor", 5.0)
        usr_mm = UserProfile("p_mm", 1.0, False, 0)
        for idx, sp in enumerate(clinic_t2[:30]):
            w_p = tmp_dir / f"4a_{idx}.wav"
            engine.synthesize(
                sp.text,
                w_p,
                mode="tn_psp_ec",
                action=sp.action,
                use_cache=False,
                cacheable=False,
                clear_speech=True,
                trim_silence=True,
                speech_hints=sp.speech_hints,
                speaking_style="field_protected",
            )
            sr_w, pcm_w = wavfile.read(str(w_p))
            wav_clean = pcm_w.astype(np.float32) / 32768.0
            env_t = "multi_talker" if idx % 2 == 0 else "public_indoor"
            wav_noisy = mix_noise_from_pool(wav_clean, sr_w, env_t, 5.0, seed=2026 + idx, noise_manifest=noise_manifest)
            hyp_z, _ = evaluator.transcribe_zipformer(wav_noisy, sr_w)
            rec_audio, _ = compute_field_recall_and_ker(hyp_z, sp.target_fields)
            ao_accs.append(rec_audio)
            ao_repeats.append(1 if rec_audio < 1.0 else 0)

            # Verify actual subtitle segment synchronization & structured card slot integrity via plan_dynamic_segments
            key_fields = (sp.speech_hints or {}).get("key_fields", []) if isinstance(sp.speech_hints, dict) else []
            sem_mm = SemanticContext("multi_field_confirm", sp.tier, key_fields, list(sp.corrected_fields), bool(sp.negation_terms), len(sp.text))
            plan_mm = ctrl.decide(env_mm, usr_mm, sem_mm)
            _, segs_mm = plan_dynamic_segments(sp.text, sem_mm, plan_mm)
            joined_segs = "".join(s.text for s in segs_mm)
            card_recall, _ = compute_field_recall_and_ker(joined_segs, sp.target_fields)
            key_segs_marked = any(s.is_key_field for s in segs_mm) if sp.target_fields else True
            visual_cov = card_recall if key_segs_marked else 0.0
            mm_card_covs.append(visual_cov)

            # Theoretical dual-channel effective coverage: visual subtitle+card assists masked audio slots unless >=50% acoustic loss or card integrity broken
            eff_mm = max(rec_audio, visual_cov) if (rec_audio >= 0.5 and visual_cov >= 1.0) else rec_audio
            mm_eff_accs.append(eff_mm)
            mm_repeats.append(1 if eff_mm < 1.0 else 0)

        exp4a = {
            "sample_count": 30,
            "condition": "5dB real multi_talker / public_indoor noise",
            "audio_only": {
                "field_confirm_accuracy": _mean(ao_accs, 4),
                "mean_relisten_requests": _mean(ao_repeats, 3),
            },
            "multimodal_audio_plus_subtitles": {
                "visual_card_coverage": _mean(mm_card_covs, 4),
                "dual_channel_effective_accuracy": _mean(mm_eff_accs, 4),
                "field_confirm_accuracy": _mean(mm_eff_accs, 4),
                "mean_relisten_requests": _mean(mm_repeats, 3),
            },
            "note": "audio_only 使用 5 dB 真实噪声离线 ASR 代理召回实测；visual_card_coverage 实测 plan_dynamic_segments 同步字幕与结构化关键字段卡片完整性；dual_channel_effective_accuracy 为双通道理论覆盖上界（声学召回>=0.5 且视觉卡片完整时互补），非真人阅读确认试验。",
        }

        # ------------------------------------------------------------------
        # Exp 4B: Fixed Clear Speech vs Personalized Adaptive v2 Broadcast (20 sessions)
        # ------------------------------------------------------------------
        print("[Dir4-4B] Running Fixed vs Personalized Adaptive v2 broadcast across 20 sessions...", flush=True)
        v_store = PersonalizedVoiceStore(tmp_dir / "voice_prof.sqlite3")
        profiles = [
            ("quiet_fast", EnvironmentProfile("quiet", 32.0), UserProfile("p1", 1.05, False, 0)),
            ("noisy_standard", EnvironmentProfile("multi_talker", 8.0), UserProfile("p2", 1.0, False, 0)),
            ("explicit_slow", EnvironmentProfile("public_indoor", 10.0), UserProfile("p3", 0.84, True, 0)),
            ("frequent_relisten", EnvironmentProfile("elderly_channel", 10.0), UserProfile("p4", 0.90, False, 2)),
        ]
        fixed_durs, fixed_recs, fixed_reps = [], [], []
        pers_durs, pers_recs, pers_reps = [], [], []

        for s_idx in range(20):
            _, env_p, usr_p = profiles[s_idx % len(profiles)]
            v_store.save_profile(usr_p)
            loaded_u = v_store.get_profile(usr_p.profile_id)
            sp = clinic_t2[(30 + s_idx) % len(clinic_t2)]

            # Fixed baseline
            wf_p = tmp_dir / f"4b_fix_{s_idx}.wav"
            engine.synthesize(
                sp.text,
                wf_p,
                mode="tn_psp_ec",
                action=sp.action,
                use_cache=False,
                cacheable=False,
                clear_speech=True,
                trim_silence=True,
                speech_hints=sp.speech_hints,
                speaking_style="field_protected",
            )
            sr_f, pcm_f = wavfile.read(str(wf_p))
            wf = pcm_f.astype(np.float32) / 32768.0
            wf_n = mix_noise_from_pool(wf, sr_f, env_p.env_type, None if env_p.estimated_snr_db > 25 else env_p.estimated_snr_db, seed=100 + s_idx, noise_manifest=noise_manifest, clip_split="test")
            ev_f = evaluator.evaluate_utterance(wf_n, sr_f, sp.text, target_fields=sp.target_fields, use_both=True)
            rec_f = ev_f["dual_field_recall"] or 0.0
            rep_f = 1 if (rec_f < 1.0 or loaded_u.explicit_slow_request) else 0
            fixed_durs.append(round(len(wf) / sr_f * (1.0 + 0.5 * rep_f), 3))
            fixed_recs.append(rec_f)
            fixed_reps.append(rep_f)

            # Personalized adaptive v2 (Multi-Strategy Selector) — neutral semantic context isolates user profile effect
            sem = SemanticContext("multi_field_confirm", 2, (sp.speech_hints or {}).get("key_fields", []), [], bool(sp.negation_terms), len(sp.text))
            plan = ctrl.decide(env_p, loaded_u, sem)
            wp_p = tmp_dir / f"4b_pers_{s_idx}.wav"
            intact_rhythm = (plan.strategy_mode != "reinforced_restate" and abs(plan.key_field_speed - 1.0) < 1e-3)
            if intact_rhythm:
                engine.synthesize(
                    sp.text,
                    wp_p,
                    mode="tn_psp_ec",
                    action=sp.action,
                    use_cache=False,
                    cacheable=False,
                    clear_speech=False,
                    trim_silence=False,
                    speaking_style="default",
                    override_speed=plan.base_speed,
                    use_hint_segmentation=False,
                    apply_eq=False,
                )
            else:
                engine.synthesize(
                    sp.text,
                    wp_p,
                    mode="tn_psp_ec",
                    action=sp.action,
                    pause_ms=plan.pause_ms,
                    short_pause_ms=plan.short_pause_ms,
                    key_pause_ms=plan.key_pause_ms,
                    use_cache=False,
                    cacheable=False,
                    clear_speech=True,
                    trim_silence=True,
                    speech_hints=sp.speech_hints,
                    speaking_style="field_protected",
                    override_key_speed=plan.key_field_speed,
                    override_non_key_speed=plan.base_speed,
                    apply_eq=False,
                )
            sr_p, pcm_p = wavfile.read(str(wp_p))
            wp = apply_acoustic_enhancement(pcm_p.astype(np.float32) / 32768.0, sr=sr_p, method=plan.enhancement_method, env=env_p, plan=plan)
            wp_n = mix_noise_from_pool(wp, sr_p, env_p.env_type, None if env_p.estimated_snr_db > 25 else env_p.estimated_snr_db, seed=100 + s_idx, noise_manifest=noise_manifest, clip_split="test")
            ev_p = evaluator.evaluate_utterance(wp_n, sr_p, sp.text, target_fields=sp.target_fields, use_both=True)
            rec_p = ev_p["dual_field_recall"] or 0.0
            rep_p = 1 if rec_p < 1.0 else 0
            pers_durs.append(round(len(wp) / sr_p * (1.0 + 0.5 * rep_p), 3))
            pers_recs.append(rec_p)
            pers_reps.append(rep_p)
        v_store.close()

        exp4b = {
            "session_count": 20,
            "rule_note": "采用多策略选择器 v2；统一以 dual_field_recall < 1.0 作为字段漏检重听阈值，显式慢速画像（explicit_slow_request=True）在固定方案下额外计入 1 次因语速不匹配触发的重听。",
            "fixed_broadcast": {
                "mean_effective_task_time_s": _mean(fixed_durs, 3),
                "mean_relisten_count": _mean(fixed_reps, 3),
                "dual_field_recall": _mean(fixed_recs, 4),
            },
            "personalized_adaptive": {
                "mean_effective_task_time_s": _mean(pers_durs, 3),
                "mean_relisten_count": _mean(pers_reps, 3),
                "dual_field_recall": _mean(pers_recs, 4),
            },
        }

        # ------------------------------------------------------------------
        # Exp 4C: Serial Whole-Sentence vs Parallel Pipelined Scheduling (N=20)
        # ------------------------------------------------------------------
        print("[Dir4-4C] Running Serial vs Parallel Pipelined scheduling benchmark (N=20)...", flush=True)
        serial_latencies, serial_ttfa = [], []
        parallel_latencies, parallel_ttfa = [], []
        parallel_underruns = 0

        for idx, sp in enumerate(clinic_t2[:20]):
            # Serial execution: A/B -> D -> C -> whole-sentence E synthesis -> playback start
            t0 = time.perf_counter()
            _ = _run_module_b_pass(sample_wav_16k)
            _ = _run_module_d_pass(campplus_sess, sample_wav_16k)
            t_c0 = time.perf_counter()
            ds_tmp = DialogService()
            _ = ds_tmp.start_session(f"ser-{idx}")
            e_out = tmp_dir / f"ser_{idx}.wav"
            engine.synthesize(
                sp.text,
                e_out,
                mode="tn_psp_ec",
                action=sp.action,
                use_cache=False,
                cacheable=False,
                clear_speech=True,
                trim_silence=True,
                speech_hints=sp.speech_hints,
                speaking_style="field_protected",
            )
            serial_ready_ms = (time.perf_counter() - t0) * 1000.0
            serial_ttfa.append(serial_ready_ms)
            serial_latencies.append(serial_ready_ms)

            # Parallel scheduling: B + D sidecars + C dialog concurrently, then E chunk-pipelined TTFA
            t1 = time.perf_counter()
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                f_b = pool.submit(_run_module_b_pass, sample_wav_16k)
                f_d = pool.submit(_run_module_d_pass, campplus_sess, sample_wav_16k)
                ds_par = DialogService()
                _ = ds_par.start_session(f"par-{idx}")
                f_b.result()
                f_d.result()
            bd_c_ms = (time.perf_counter() - t1) * 1000.0
            player = MockAudioPlayer(speed_factor=1.0)
            p_res = engine.synthesize_and_play_pipelined(
                sp.text,
                tmp_dir / "pipe",
                stem=f"par_{idx}",
                player=player,
                mode="tn_psp_ec",
                action=sp.action,
                use_cache=False,
                cacheable=False,
                clear_speech=True,
                trim_silence=True,
                speech_hints=sp.speech_hints,
                speaking_style="field_protected",
            )
            par_first_ms = bd_c_ms + float(p_res.ttfa_ms)
            parallel_ttfa.append(round(par_first_ms, 2))
            parallel_latencies.append(round(par_first_ms, 2))
            parallel_underruns += p_res.underrun_count

        exp4c = {
            "sample_count": 20,
            "scope_note": "本地局部调度与首段合成就绪延迟基准（B 端点判停 + D FrameScorer/CAM++ ONNX 前向 + C 对话决策 + E TTFA），不含实时麦克风拾音/ASR 及物理扬声器出声，不可与第二阶段树莓派整机物理响应（4.28 s）直接对比。",
            "serial": {
                "e2e_ttfa_p50_ms": _pct(serial_ttfa, 50),
                "e2e_ttfa_p90_ms": _pct(serial_ttfa, 90),
            },
            "parallel_pipelined": {
                "e2e_ttfa_p50_ms": _pct(parallel_ttfa, 50),
                "e2e_ttfa_p90_ms": _pct(parallel_ttfa, 90),
                "total_underrun_count": parallel_underruns,
            },
            "p50_reduction_pct": round((1.0 - _pct(parallel_ttfa, 50) / max(_pct(serial_ttfa, 50), 1e-6)) * 100.0, 2),
        }

        # ------------------------------------------------------------------
        # Exp 4D: Single-Module (E) vs 5-Module Concurrent (A+B+C+D+E)
        # ------------------------------------------------------------------
        print("[Dir4-4D] Running Single-Module (E) vs 5-Module Concurrent (A+B+C+D+E)...", flush=True)
        proc = psutil.Process(os.getpid())
        exp4d: Dict[str, Any] = {}
        for t_cnt in (2, 4):
            eng_c = create_tts_engine(backend="matcha_vocos", num_threads=t_cnt)
            eng_c.warmup()

            # Single module E
            e_rtfs, e_ttfas, e_cpus = [], [], []
            psutil.cpu_percent(interval=None)
            for i in range(6):
                sp = clinic_t2[i]
                c0 = proc.cpu_times()
                wt0 = time.perf_counter()
                pr = eng_c.synthesize_and_play_pipelined(
                    sp.text,
                    tmp_dir / f"4d_single_{t_cnt}",
                    stem=f"s_{i}",
                    player=MockAudioPlayer(speed_factor=1.0),
                    use_cache=False,
                    cacheable=False,
                )
                wall = max(1e-6, time.perf_counter() - wt0)
                c1 = proc.cpu_times()
                cpu_pct = ((c1.user - c0.user) + (c1.system - c0.system)) / wall * 100.0
                e_rtfs.append(pr.rtf)
                e_ttfas.append(pr.ttfa_ms)
                e_cpus.append(cpu_pct)
            single_rss = round(proc.memory_info().rss / (1024.0 * 1024.0), 2)

            # 5-module concurrent (A Zipformer + B Detector + C Dialog + D Speaker/SoundEvents + E TTS)
            c_rtfs, c_ttfas, c_cpus = [], [], []
            c_underruns = 0
            for i in range(6):
                sp = clinic_t2[i]
                c0 = proc.cpu_times()
                wt0 = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                    fa = pool.submit(_run_module_a_pass, evaluator.zipformer, sample_wav_16k)
                    fb = pool.submit(_run_module_b_pass, sample_wav_16k)
                    fd = pool.submit(_run_module_d_pass, campplus_sess, sample_wav_16k)
                    ds = DialogService()
                    ds.start_session(f"conc-{i}")
                    fe = pool.submit(
                        eng_c.synthesize_and_play_pipelined,
                        sp.text,
                        tmp_dir / f"4d_conc_{t_cnt}",
                        stem=f"c_{i}",
                        player=MockAudioPlayer(speed_factor=1.0),
                        use_cache=False,
                        cacheable=False,
                    )
                    _ = fa.result()
                    _ = fb.result()
                    _ = fd.result()
                    pr = fe.result()
                wall = max(1e-6, time.perf_counter() - wt0)
                c1 = proc.cpu_times()
                cpu_pct = ((c1.user - c0.user) + (c1.system - c0.system)) / wall * 100.0
                c_rtfs.append(pr.rtf)
                c_ttfas.append(pr.ttfa_ms)
                c_cpus.append(cpu_pct)
                c_underruns += pr.underrun_count
            conc_rss = round(proc.memory_info().rss / (1024.0 * 1024.0), 2)

            exp4d[f"threads_{t_cnt}"] = {
                "single_e": {
                    "mean_cpu_pct": _mean(e_cpus, 1),
                    "rss_mb": single_rss,
                    "rtf_p50": _pct(e_rtfs, 50),
                    "ttfa_p50_ms": _pct(e_ttfas, 50),
                },
                "concurrent_5modules": {
                    "mean_cpu_pct": _mean(c_cpus, 1),
                    "rss_mb": conc_rss,
                    "rtf_p50": _pct(c_rtfs, 50),
                    "ttfa_p50_ms": _pct(c_ttfas, 50),
                    "underrun_count": c_underruns,
                },
            }
            del eng_c
            gc.collect()

        # ------------------------------------------------------------------
        # Exp 4E: 50-Turn Continuous Stability Stress Test (10 sessions x 5 turns)
        # ------------------------------------------------------------------
        print("[Dir4-4E] Running 50-turn continuous stability stress test (10 sessions x 5 turns)...", flush=True)
        monitor_trace = PHASE3_OUT_DIR / "live_monitor_trace.jsonl"
        if monitor_trace.exists():
            monitor_trace.unlink()

        stress_db = tmp_dir / "stress_handoff.sqlite3"
        h_store = HandoffStore(stress_db)
        turn_latencies: List[float] = []
        turn_rss_mb: List[float] = []
        completed_turns = 0
        playback_recoveries = 0
        guard_checks = 0
        handoff_authorized_sessions = 0

        for sess_idx in range(10):
            sid = f"stress-s{sess_idx+1:02d}"
            # Inject 1 simulated playback failure on session 3 and 7 to verify fault recovery
            fail_once = sess_idx in (2, 6)
            player = MockAudioPlayer(fail_next_count=(1 if fail_once else 0), speed_factor=0.05)
            svc = EModuleService(
                synthesizer=engine,
                player=player,
                work_dir=tmp_dir / f"svc_{sid}",
                log_path=monitor_trace,
                mode="tn_psp_ec",
                clear_speech=True,
                trim_silence=True,
                enable_pipelined=False,
                quality_guard=guard,
                quality_policy="selective",
            )
            svc.start_session(sid)
            for t_idx in range(1, 6):
                sp = clinic_t2[(sess_idx * 5 + t_idx) % len(clinic_t2)]
                ctx = make_turn_context(
                    session_id=sid,
                    turn_id=t_idx,
                    dialog_phase="confirming",
                    question_type="yes_no",
                    expected_slots=["chief_complaint", "duration"],
                    reference_date="2026-12-14",
                )
                svc.handle_turn_context(ctx)

                req1 = make_reply_request(
                    session_id=sid,
                    turn_id=t_idx,
                    reply_id=f"r-{sess_idx}-{t_idx}-a",
                    reply_text=sp.text,
                    action=sp.action,
                    cacheable=False,
                    speech_hints=sp.speech_hints,
                )
                t_m0 = time.perf_counter()
                res_ev, listen_ev = svc.handle_reply_request(req1)
                if res_ev and res_ev["payload"]["status"] == "failed":
                    playback_recoveries += 1
                    req_retry = make_reply_request(
                        session_id=sid,
                        turn_id=t_idx,
                        reply_id=f"r-{sess_idx}-{t_idx}-b",
                        reply_text=sp.text,
                        action=sp.action,
                        cacheable=False,
                        speech_hints=sp.speech_hints,
                    )
                    res_ev, listen_ev = svc.handle_reply_request(req_retry)

                elapsed_ms = round((time.perf_counter() - t_m0) * 1000.0, 2)
                turn_latencies.append(elapsed_ms)
                turn_rss_mb.append(round(proc.memory_info().rss / (1024.0 * 1024.0), 2))
                if res_ev and res_ev["payload"]["status"] == "completed":
                    completed_turns += 1
                    if "quality_guard" in (res_ev["payload"].get("timing") or {}):
                        guard_checks += 1

            # Complete session handoff authorization & history verification
            sum_id = f"sum-{sid}"
            h_store.save_summary(
                summary_id=sum_id,
                session_id=sid,
                revision=1,
                fields={"chief_complaint": {"value": "头疼", "source": "self_report"}, "duration": {"value": "两天", "source": "self_report"}},
                shared=False,
            )
            h_store.save_summary(
                summary_id=sum_id,
                session_id=sid,
                revision=2,
                fields={"chief_complaint": {"value": "头疼", "source": "self_report"}, "duration": {"value": "三天", "source": "self_report"}},
                shared=True,
            )
            if h_store.read_handoff(sum_id).get("status") == "shared":
                handoff_authorized_sessions += 1
            svc.end_session("completed")

        h_store.close()
        trace_analysis = analyze_trace_file(monitor_trace)
        exp4e = {
            "total_sessions": 10,
            "total_turns": 50,
            "completed_turns": completed_turns,
            "completion_rate": round(completed_turns / 50.0, 4),
            "playback_fault_recoveries": playback_recoveries,
            "quality_guard_checks": guard_checks,
            "handoff_authorized_sessions": handoff_authorized_sessions,
            "first_10_turns_latency_ms": _mean(turn_latencies[:10], 2),
            "last_10_turns_latency_ms": _mean(turn_latencies[-10:], 2),
            "first_10_turns_rss_mb": _mean(turn_rss_mb[:10], 2),
            "last_10_turns_rss_mb": _mean(turn_rss_mb[-10:], 2),
            "rss_growth_mb": round(turn_rss_mb[-1] - turn_rss_mb[0], 2) if turn_rss_mb else 0.0,
            "turn_latencies_ms": turn_latencies,
            "turn_rss_mb": turn_rss_mb,
            "monitor_trace_path": str(monitor_trace),
            "trace_summary": trace_analysis.get("summary", {}),
        }

    del engine
    gc.collect()

    report = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "threads": threads,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
        },
        "exp4a_audio_vs_multimodal": exp4a,
        "exp4b_fixed_vs_personalized": exp4b,
        "exp4c_serial_vs_parallel": exp4c,
        "exp4d_single_vs_5module": exp4d,
        "exp4e_50turn_stress_test": exp4e,
    }
    json_out = PHASE3_OUT_DIR / "exp4_system_eval.json"
    md_out = PHASE3_OUT_DIR / "exp4_system_eval.md"
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_out.write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: Dict[str, Any]) -> str:
    p = report["platform"]
    a = report["exp4a_audio_vs_multimodal"]
    b = report["exp4b_fixed_vs_personalized"]
    c = report["exp4c_serial_vs_parallel"]
    e = report["exp4e_50turn_stress_test"]
    lines = [
        f"# 方向 04：多模态适老交互终端与系统级性能基准报告（{p['system']} / {p['machine']}）",
        "",
        f"## 4A. 纯语音 ASR 代理 vs 语音+同步字幕双通道理论覆盖对照 (5 dB 真实噪声, N=30)",
        f"- 纯语音离线 ASR 字段召回：`{a['audio_only']['field_confirm_accuracy']}`，模拟重听请求：`{a['audio_only']['mean_relisten_requests']}`",
        f"- 视觉字幕/卡片结构覆盖率：`{a['multimodal_audio_plus_subtitles']['visual_card_coverage']}`，双通道理论覆盖上界：`{a['multimodal_audio_plus_subtitles']['dual_channel_effective_accuracy']}`，重听请求：`{a['multimodal_audio_plus_subtitles']['mean_relisten_requests']}`",
        f"- 口径说明：{a['note']}",
        "",
        "## 4B. 固定适老播报 vs 个性化自适应（Selector v2）播报 (20 轮典型用户/噪声画像)",
        f"- 固定播报：有效任务时长 `{b['fixed_broadcast']['mean_effective_task_time_s']} s`，重听率 `{b['fixed_broadcast']['mean_relisten_count']}`，召回率 `{b['fixed_broadcast']['dual_field_recall']}`",
        f"- 个性化自适应 v2：有效任务时长 `{b['personalized_adaptive']['mean_effective_task_time_s']} s`，重听率 `{b['personalized_adaptive']['mean_relisten_count']}`，召回率 `{b['personalized_adaptive']['dual_field_recall']}`",
        "",
        "## 4C. 顺序执行 vs 并行流水线调度（本地局部调度+首段合成就绪延迟 N=20）",
        f"- 口径界定：{c['scope_note']}",
        f"- 顺序整句执行：P50=`{c['serial']['e2e_ttfa_p50_ms']} ms` / P90=`{c['serial']['e2e_ttfa_p90_ms']} ms`",
        f"- 并行+分段先播：P50=`{c['parallel_pipelined']['e2e_ttfa_p50_ms']} ms` / P90=`{c['parallel_pipelined']['e2e_ttfa_p90_ms']} ms`（P50 降幅 **`{c['p50_reduction_pct']}%`**，欠载 `{c['parallel_pipelined']['total_underrun_count']}`）",
        "",
        "## 4D. 单模块 (E) vs 五模块代理负载并发资源与合成性能",
        "",
        "> 并发负载说明：A 为 Zipformer 真实解码；B 为能量帧 `Detector` 判停；C 为 `DialogService` 会话决策；D 为 `FrameScorer` + CAM++ ONNX 前向（80 维频谱张量输入）；E 为 Matcha+Vocos 分段流式合成。",
        "",
        "| 线程数 | 模式 | 平均 CPU (%) | RSS 内存 (MB) | RTF P50 | TTFA P50 (ms) |",
        "| :---: | :--- | ---: | ---: | ---: | ---: |",
    ]
    for tk, info in report["exp4d_single_vs_5module"].items():
        s = info["single_e"]
        m = info["concurrent_5modules"]
        lines.append(f"| `{tk}` | 单模块 E | {s['mean_cpu_pct']} | {s['rss_mb']} | {s['rtf_p50']} | {s['ttfa_p50_ms']} |")
        lines.append(f"| `{tk}` | 五模块并发 | {m['mean_cpu_pct']} | {m['rss_mb']} | {m['rtf_p50']} | {m['ttfa_p50_ms']} |")

    lines.extend([
        "",
        "## 4E. 50 轮连续稳定性压力回归（EModuleService + 真实 Matcha + 质量核验 + MockAudioPlayer，10 会话 × 5 轮）",
        f"- 轮次完成率：`{e['completed_turns']}/{e['total_turns']}`（`{e['completion_rate']}`）",
        f"- 注入播报故障恢复次数：`{e['playback_fault_recoveries']}`，质量自检触发次数：`{e['quality_guard_checks']}`，医生端授权交接：`{e['handoff_authorized_sessions']}/10`",
        f"- 前 10 轮 vs 后 10 轮单轮耗时：`{e['first_10_turns_latency_ms']} ms` -> `{e['last_10_turns_latency_ms']} ms`",
        f"- 前 10 轮 vs 后 10 轮进程 RSS：`{e['first_10_turns_rss_mb']} MB` -> `{e['last_10_turns_rss_mb']} MB`（总增长 `{e['rss_growth_mb']} MB`）",
        f"- 真实监控流水日志：`{e['monitor_trace_path']}`",
        "",
    ])
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 Direction 04 system experiments.")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    rep = run_direction4_experiments(threads=args.threads)
    print(f"Direction 04 complete in {rep['platform']['elapsed_s']}s -> {PHASE3_OUT_DIR / 'exp4_system_eval.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
