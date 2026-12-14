"""Phase 3 Direction 02 experiments: Adaptive clear speech, 6 enhancement methods, 5x5 noise/SNR matrix, and 6-corpus evaluation."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy import signal
from scipy.io import wavfile

from e_module.adaptive_speech import (
    AdaptiveSpeechController,
    BAND_CENTERS_HZ,
    ENHANCEMENT_METHODS,
    EnvironmentProfile,
    SemanticContext,
    SpeechPlan,
    UserProfile,
    analyze_environment,
    apply_acoustic_enhancement,
    compute_eq_frequency_response,
    plan_dynamic_segments,
)
from e_module.config import OUTPUTS_DIR, SAMPLE_RATE
from e_module.dual_asr_eval import DualASREvaluator, compute_audio_signal_stats
from e_module.phase3_datasets import load_noise_manifest, load_phase3_datasets, mix_noise_from_pool
from e_module.tts_backends import create_tts_engine
from e_module.tts_common import _normalize_segment, _save_normalized_int16_wav

PHASE3_OUT_DIR = OUTPUTS_DIR / "phase3"

NOISE_ENVS = ("white_noise", "device_lowfreq", "multi_talker", "public_indoor", "elderly_channel")
SNR_LEVELS: List[Tuple[str, Optional[float]]] = [
    ("clean", None),
    ("20dB", 20.0),
    ("10dB", 10.0),
    ("5dB", 5.0),
    ("0dB", 0.0),
]


def _mean(vals: List[Optional[float]], digits: int = 4) -> Optional[float]:
    clean = [float(v) for v in vals if v is not None]
    if not clean:
        return None
    return round(float(np.mean(np.asarray(clean, dtype=np.float64))), digits)


def _normalize_active(wav: np.ndarray, target_rms: float = 0.15) -> np.ndarray:
    x = wav.astype(np.float64, copy=True)
    if x.size == 0:
        return wav.astype(np.float32)
    peak = float(np.max(np.abs(x)))
    if peak > 1e-6:
        active = x[np.abs(x) > 0.01 * peak]
        if active.size == 0:
            active = x
        rms = float(np.sqrt(np.mean(active * active) + 1e-12))
        if rms > 1e-6:
            x *= target_rms / rms
        new_peak = float(np.max(np.abs(x)))
        if new_peak > 0.92:
            x = 0.92 * np.tanh(x / 0.92)
    return x.astype(np.float32)


def _synth_from_plan(
    engine: Any,
    sample: Any,
    semantic: SemanticContext,
    plan: SpeechPlan,
    env: EnvironmentProfile,
    tmp_dir: Path,
    plan_cache: Optional[Dict[Any, np.ndarray]] = None,
) -> np.ndarray:
    """Synthesize speech using adaptive segment speeds, semantic dynamic chunking, and EQ/DRC."""
    cache_key = (
        sample.sample_id,
        plan.strategy_mode,
        plan.base_speed,
        plan.key_field_speed,
        plan.corrected_field_speed,
        plan.pause_ms,
        plan.key_pause_ms,
        tuple(plan.band_gains_db),
        plan.drc_strength,
    )
    if plan_cache is not None and cache_key in plan_cache:
        return plan_cache[cache_key]

    _, segments = plan_dynamic_segments(sample.text, semantic, plan)
    sr = int(getattr(engine, "sample_rate", SAMPLE_RATE))
    chunks: List[np.ndarray] = []
    corrected_set = set(semantic.corrected_fields)

    for idx, seg in enumerate(segments):
        if any(lbl in corrected_set or lbl == "corrected" for lbl in seg.field_labels):
            spd = plan.corrected_field_speed
        elif seg.is_key_field:
            spd = plan.key_field_speed
        else:
            spd = plan.base_speed

        out_w = tmp_dir / f"_seg_{idx}.wav"
        engine.synthesize(
            seg.text,
            out_w,
            mode="tn_psp_ec",
            action=sample.action,
            pause_ms=0,
            short_pause_ms=0,
            use_cache=False,
            cacheable=False,
            clear_speech=False,
            trim_silence=True,
            speaking_style="default",
            override_speed=spd,
            use_hint_segmentation=False,
            apply_eq=False,
        )
        _, pcm = wavfile.read(str(out_w))
        w_seg = _normalize_segment(pcm.astype(np.float32) / 32768.0)
        chunks.append(w_seg)
        if seg.pause_after_ms > 0 and idx < len(segments) - 1:
            sil_n = int(round(seg.pause_after_ms * sr / 1000.0))
            if sil_n > 0:
                chunks.append(np.zeros(sil_n, dtype=np.float32))

    full_wav = np.concatenate(chunks) if chunks else np.zeros(int(0.1 * sr), dtype=np.float32)
    enhanced = apply_acoustic_enhancement(full_wav, sr=sr, method="adaptive_clear_speech", env=env, plan=plan)
    if plan_cache is not None:
        plan_cache[cache_key] = enhanced
    return enhanced


def _semantic_from_sample(sp: Any) -> SemanticContext:
    key_fields = (sp.speech_hints or {}).get("key_fields", []) if isinstance(sp.speech_hints, dict) else []
    rtype = "correction_restate" if sp.has_correction else ("short_confirm" if len(sp.text) <= 14 else sp.action)
    return SemanticContext(
        reply_type=rtype,
        tier=sp.tier,
        key_fields=key_fields,
        corrected_fields=list(sp.corrected_fields),
        has_negation=bool(sp.negation_terms),
        char_count=len(sp.text),
    )


def _sample_env_noise_clip(
    env_type: str,
    snr_db: Optional[float],
    noise_manifest: Dict[str, Any],
    seed: int = 2026,
) -> EnvironmentProfile:
    """Inspect a representative noise clip from the pool to simulate real-time environment sensing."""
    if snr_db is None and env_type != "elderly_channel":
        return EnvironmentProfile(env_type="quiet", estimated_snr_db=35.0)
    if env_type == "elderly_channel":
        eff_snr = 28.0 if snr_db is None else float(snr_db)
        probe = (0.05 * np.random.default_rng(seed).standard_normal(16000)).astype(np.float32)
        dummy = mix_noise_from_pool(probe, 16000, "white_noise", 15.0, seed=seed)
        prof = analyze_environment(dummy, sr=16000, known_snr_db=eff_snr, env_hint="elderly_channel")
        return prof

    probe_sig = np.sin(2.0 * np.pi * 440.0 * np.arange(16000) / 16000.0).astype(np.float32) * 0.15
    mixed = mix_noise_from_pool(probe_sig, 16000, env_type, snr_db, seed=seed, noise_manifest=noise_manifest)
    noise_only = mixed - probe_sig
    return analyze_environment(noise_only, sr=16000, known_snr_db=snr_db, env_hint=env_type)


def run_direction2_experiments(threads: int = 2) -> Dict[str, Any]:
    PHASE3_OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    datasets = load_phase3_datasets(auto_prepare=False)
    noise_manifest = load_noise_manifest(auto_prepare=False)
    evaluator = DualASREvaluator(threads=threads, enable_zipformer=True, enable_sensevoice=True)
    ctrl = AdaptiveSpeechController()

    clinic_t2_40 = [s for s in datasets["clinic_medical"] if s.tier == 2][:40]

    with tempfile.TemporaryDirectory() as tmp_root:
        tmp_dir = Path(tmp_root)
        engine = create_tts_engine(backend="matcha_vocos", num_threads=threads, cache_dir=tmp_dir / "_cache")
        engine.warmup()

        # Pre-generate base default & fixed_clear_speech waveforms for N=40 medical confirmation samples
        print(f"[Dir2] Synthesizing base & fixed_clear_speech waveforms for N={len(clinic_t2_40)}...", flush=True)
        base_wavs: Dict[str, np.ndarray] = {}
        fixed_wavs: Dict[str, np.ndarray] = {}
        for sp in clinic_t2_40:
            p_def = tmp_dir / f"def_{sp.sample_id}.wav"
            engine.synthesize(
                sp.text,
                p_def,
                mode="tn_psp_ec",
                action=sp.action,
                use_cache=False,
                cacheable=False,
                clear_speech=False,
                trim_silence=False,
                speaking_style="default",
                use_hint_segmentation=False,
                apply_eq=False,
            )
            _, pcm_d = wavfile.read(str(p_def))
            base_wavs[sp.sample_id] = _normalize_active(pcm_d.astype(np.float32) / 32768.0)

            p_fix = tmp_dir / f"fix_{sp.sample_id}.wav"
            engine.synthesize(
                sp.text,
                p_fix,
                mode="tn_psp_ec",
                action=sp.action,
                use_cache=False,
                cacheable=False,
                clear_speech=True,
                trim_silence=True,
                speech_hints=sp.speech_hints,
                speaking_style="field_protected",
            )
            _, pcm_f = wavfile.read(str(p_fix))
            fixed_wavs[sp.sample_id] = _normalize_active(pcm_f.astype(np.float32) / 32768.0)

        # ------------------------------------------------------------------
        # Exp 2A: 6 Acoustic Enhancement Methods Controlled Comparison
        # ------------------------------------------------------------------
        print("[Dir2-2A] Evaluating 6 acoustic enhancement methods...", flush=True)
        exp2a_conditions = [
            ("clean", "white_noise", None),
            ("multi_talker_10dB", "multi_talker", 10.0),
            ("public_indoor_5dB", "public_indoor", 5.0),
            ("elderly_channel_0dB", "elderly_channel", 0.0),
        ]
        exp2a_results: Dict[str, Any] = {}
        user_default = UserProfile(profile_id="eval_std")
        plan_cache: Dict[Any, np.ndarray] = {}

        for method in ENHANCEMENT_METHODS:
            cond_scores: Dict[str, Any] = {}
            for cond_name, env_type, snr_db in exp2a_conditions:
                recalls, kers, cers, negs, nums, durs, clips, clarities = [], [], [], [], [], [], [], []
                env_prof = _sample_env_noise_clip(env_type, snr_db, noise_manifest, seed=2026)
                eval_items: List[Tuple[Any, ...]] = []

                for idx, sp in enumerate(clinic_t2_40):
                    if method == "adaptive_clear_speech":
                        sem = _semantic_from_sample(sp)
                        plan = ctrl.decide(env_prof, user_default, sem)
                        clean_proc = _synth_from_plan(engine, sp, sem, plan, env_prof, tmp_dir, plan_cache=plan_cache)
                    else:
                        clean_proc = apply_acoustic_enhancement(
                            base_wavs[sp.sample_id],
                            sr=SAMPLE_RATE,
                            method=method,
                            env=env_prof,
                        )
                    sig_stats = compute_audio_signal_stats(clean_proc, SAMPLE_RATE)
                    durs.append(sig_stats["duration_s"])
                    clips.append(sig_stats["clipping_rate"])
                    clarities.append(sig_stats["clarity_band_db"])

                    noisy = mix_noise_from_pool(
                        clean_proc,
                        SAMPLE_RATE,
                        env_type,
                        snr_db,
                        seed=2026 + idx,
                        noise_manifest=noise_manifest,
                    )
                    eval_items.append((noisy, SAMPLE_RATE, sp.text, sp.target_fields, sp.negation_terms, sp.numeric_terms, sp.drug_terms))

                for ev in evaluator.evaluate_batch(eval_items, use_both=True, workers=4):
                    recalls.append(ev["dual_field_recall"])
                    kers.append(ev["dual_ker"])
                    cers.append(ev["dual_cer"])
                    negs.append(ev["dual_negation_acc"])
                    nums.append(ev["dual_numeric_acc"])

                cond_scores[cond_name] = {
                    "dual_field_recall": _mean(recalls, 4),
                    "dual_ker": _mean(kers, 4),
                    "dual_cer": _mean(cers, 4),
                    "dual_negation_acc": _mean(negs, 4),
                    "dual_numeric_acc": _mean(nums, 4),
                    "mean_duration_s": _mean(durs, 3),
                    "mean_clarity_band_db": _mean(clarities, 3),
                    "mean_clipping_rate": _mean(clips, 6),
                }
            exp2a_results[method] = cond_scores
            print(
                f"  [2A] {method:22s} clean_rec={cond_scores['clean']['dual_field_recall']} "
                f"talker10={cond_scores['multi_talker_10dB']['dual_field_recall']} "
                f"indoor5={cond_scores['public_indoor_5dB']['dual_field_recall']} "
                f"elderly0={cond_scores['elderly_channel_0dB']['dual_field_recall']}",
                flush=True,
            )

        # Save spectrogram, waveform, and frequency response curve data for representative sample
        rep_sp = clinic_t2_40[0]
        rep_env = _sample_env_noise_clip("multi_talker", 5.0, noise_manifest, seed=2026)
        rep_sem = _semantic_from_sample(rep_sp)
        rep_plan = ctrl.decide(rep_env, user_default, rep_sem)
        rep_raw = base_wavs[rep_sp.sample_id]
        rep_fix = apply_acoustic_enhancement(rep_raw, SAMPLE_RATE, "fixed_hf_eq", env=rep_env)
        rep_na = apply_acoustic_enhancement(rep_raw, SAMPLE_RATE, "noise_aware_eq", env=rep_env)
        rep_adp = _synth_from_plan(engine, rep_sp, rep_sem, rep_plan, rep_env, tmp_dir, plan_cache=plan_cache)

        acoustic_viz_dir = PHASE3_OUT_DIR / "acoustic_viz"
        acoustic_viz_dir.mkdir(parents=True, exist_ok=True)
        _save_normalized_int16_wav(rep_raw, acoustic_viz_dir / "rep_raw.wav", SAMPLE_RATE, preserve_level=True)
        _save_normalized_int16_wav(rep_fix, acoustic_viz_dir / "rep_fixed_hf_eq.wav", SAMPLE_RATE, preserve_level=True)
        _save_normalized_int16_wav(rep_na, acoustic_viz_dir / "rep_noise_aware_eq.wav", SAMPLE_RATE, preserve_level=True)
        _save_normalized_int16_wav(rep_adp, acoustic_viz_dir / "rep_adaptive_clear.wav", SAMPLE_RATE, preserve_level=True)

        freqs_hz, resp_fixed_db = compute_eq_frequency_response([0.0, 0.0, 0.4, 2.6, 2.2, 0.4], SAMPLE_RATE)
        _, resp_talker_db = compute_eq_frequency_response(rep_plan.band_gains_db, SAMPLE_RATE)
        low_env = _sample_env_noise_clip("device_lowfreq", 5.0, noise_manifest, seed=2026)
        _, resp_lowfreq_db = compute_eq_frequency_response(ctrl._compute_noise_aware_gains(low_env), SAMPLE_RATE)
        freq_response_data = {
            "freqs_hz": [round(float(x), 1) for x in freqs_hz[::4]],
            "fixed_hf_eq_db": [round(float(x), 3) for x in resp_fixed_db[::4]],
            "noise_aware_talker_db": [round(float(x), 3) for x in resp_talker_db[::4]],
            "noise_aware_lowfreq_db": [round(float(x), 3) for x in resp_lowfreq_db[::4]],
            "rep_wav_files": {
                "raw": str(acoustic_viz_dir / "rep_raw.wav"),
                "fixed_hf_eq": str(acoustic_viz_dir / "rep_fixed_hf_eq.wav"),
                "noise_aware_eq": str(acoustic_viz_dir / "rep_noise_aware_eq.wav"),
                "adaptive_clear_speech": str(acoustic_viz_dir / "rep_adaptive_clear.wav"),
            },
            "rep_text": rep_sp.text,
        }

        # ------------------------------------------------------------------
        # Exp 2B: 5 Noise Environments x 5 SNR Levels (25-cell Robustness Matrix)
        # ------------------------------------------------------------------
        print("[Dir2-2B] Running 5 environments x 5 SNR levels matrix (Default / Fixed / Adaptive)...", flush=True)
        matrix_methods = ("default", "fixed_clear_speech", "adaptive_clear_speech")
        matrix_results: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in matrix_methods}
        shared_clean_eval: Dict[str, Dict[str, Any]] = {}

        for env_type in NOISE_ENVS:
            for m in matrix_methods:
                matrix_results[m][env_type] = {}
            for snr_label, snr_db in SNR_LEVELS:
                if snr_db is None and env_type != "elderly_channel" and len(shared_clean_eval) == len(matrix_methods):
                    for m in matrix_methods:
                        matrix_results[m][env_type][snr_label] = dict(shared_clean_eval[m])
                    print(
                        f"  [2B] {env_type:16s} @ {snr_label:5s} -> (reused clean baseline) "
                        f"def={matrix_results['default'][env_type][snr_label]['dual_field_recall']} | "
                        f"fix={matrix_results['fixed_clear_speech'][env_type][snr_label]['dual_field_recall']} | "
                        f"adp={matrix_results['adaptive_clear_speech'][env_type][snr_label]['dual_field_recall']}",
                        flush=True,
                    )
                    continue

                env_prof = _sample_env_noise_clip(env_type, snr_db, noise_manifest, seed=2026)

                for m in matrix_methods:
                    recalls, kers, cers, negs, nums = [], [], [], [], []
                    eval_items = []
                    for idx, sp in enumerate(clinic_t2_40):
                        if m == "default":
                            clean_w = base_wavs[sp.sample_id]
                        elif m == "fixed_clear_speech":
                            clean_w = fixed_wavs[sp.sample_id]
                        else:
                            sem = _semantic_from_sample(sp)
                            plan = ctrl.decide(env_prof, user_default, sem)
                            clean_w = _synth_from_plan(engine, sp, sem, plan, env_prof, tmp_dir, plan_cache=plan_cache)

                        if snr_db is None and env_type != "elderly_channel":
                            test_w = clean_w
                        elif snr_db is None and env_type == "elderly_channel":
                            # Clean elderly presbycusis LPF without added ambient noise (32 dB floor)
                            test_w = mix_noise_from_pool(clean_w, SAMPLE_RATE, "elderly_channel", 32.0, seed=2026 + idx)
                        else:
                            test_w = mix_noise_from_pool(
                                clean_w,
                                SAMPLE_RATE,
                                env_type,
                                snr_db,
                                seed=2026 + idx,
                                noise_manifest=noise_manifest,
                            )

                        eval_items.append((test_w, SAMPLE_RATE, sp.text, sp.target_fields, sp.negation_terms, sp.numeric_terms, sp.drug_terms))

                    for ev in evaluator.evaluate_batch(eval_items, use_both=True, workers=4):
                        recalls.append(ev["dual_field_recall"])
                        kers.append(ev["dual_ker"])
                        cers.append(ev["dual_cer"])
                        negs.append(ev["dual_negation_acc"])
                        nums.append(ev["dual_numeric_acc"])

                    cell_out = {
                        "dual_field_recall": _mean(recalls, 4),
                        "dual_ker": _mean(kers, 4),
                        "dual_cer": _mean(cers, 4),
                        "dual_negation_acc": _mean(negs, 4),
                        "dual_numeric_acc": _mean(nums, 4),
                    }
                    matrix_results[m][env_type][snr_label] = cell_out
                    if snr_db is None and env_type != "elderly_channel":
                        shared_clean_eval[m] = dict(cell_out)
                print(
                    f"  [2B] {env_type:16s} @ {snr_label:5s} -> "
                    f"def={matrix_results['default'][env_type][snr_label]['dual_field_recall']} | "
                    f"fix={matrix_results['fixed_clear_speech'][env_type][snr_label]['dual_field_recall']} | "
                    f"adp={matrix_results['adaptive_clear_speech'][env_type][snr_label]['dual_field_recall']}",
                    flush=True,
                )

        # Compute delta gain matrices (Adaptive - Default, Adaptive - Fixed)
        delta_vs_default: Dict[str, Dict[str, Optional[float]]] = {}
        delta_vs_fixed: Dict[str, Dict[str, Optional[float]]] = {}
        for env_type in NOISE_ENVS:
            delta_vs_default[env_type] = {}
            delta_vs_fixed[env_type] = {}
            for snr_label, _ in SNR_LEVELS:
                r_def = matrix_results["default"][env_type][snr_label]["dual_field_recall"]
                r_fix = matrix_results["fixed_clear_speech"][env_type][snr_label]["dual_field_recall"]
                r_adp = matrix_results["adaptive_clear_speech"][env_type][snr_label]["dual_field_recall"]
                delta_vs_default[env_type][snr_label] = round(r_adp - r_def, 4) if (r_adp is not None and r_def is not None) else None
                delta_vs_fixed[env_type][snr_label] = round(r_adp - r_fix, 4) if (r_adp is not None and r_fix is not None) else None

        # ------------------------------------------------------------------
        # Exp 2D: 7 Adaptive Scenarios End-to-End Verification
        # ------------------------------------------------------------------
        print("[Dir2-2D] Verifying 7 adaptive scenarios...", flush=True)
        scenarios_spec = [
            (
                "S1_quiet",
                "安静环境常规提示",
                EnvironmentProfile("quiet", 35.0),
                UserProfile("u1", 1.0, False, 0),
                SemanticContext("prompt", 0, [], [], False, 15),
                datasets["clinic_medical"][0],
            ),
            (
                "S2_multi_talker",
                "多人交谈背景",
                _sample_env_noise_clip("multi_talker", 8.0, noise_manifest, seed=2026),
                UserProfile("u2", 1.0, False, 0),
                _semantic_from_sample(clinic_t2_40[0]),
                clinic_t2_40[0],
            ),
            (
                "S3_explicit_slow",
                "用户主动要求慢一点",
                EnvironmentProfile("quiet", 30.0),
                UserProfile("u3", 0.86, True, 0),
                _semantic_from_sample(clinic_t2_40[0]),
                clinic_t2_40[0],
            ),
            (
                "S4_repeated_relisten",
                "用户反复要求重听",
                EnvironmentProfile("public_indoor", 12.0),
                UserProfile("u4", 0.94, False, 2),
                _semantic_from_sample(clinic_t2_40[1]),
                clinic_t2_40[1],
            ),
            (
                "S5_patient_correction",
                "患者更正病程突出字段",
                EnvironmentProfile("quiet", 28.0),
                UserProfile("u5", 1.0, False, 0),
                _semantic_from_sample(clinic_t2_40[2]),
                clinic_t2_40[2],
            ),
            (
                "S6_short_confirm",
                "简短确认减少冗余停顿",
                EnvironmentProfile("quiet", 32.0),
                UserProfile("u6", 1.0, False, 0),
                SemanticContext("short_confirm", 1, [], [], False, 11),
                datasets["clinic_medical"][5],
            ),
            (
                "S7_multi_info_long",
                "多信息长回复语义分块",
                _sample_env_noise_clip("public_indoor", 10.0, noise_manifest, seed=2026),
                UserProfile("u7", 1.0, False, 0),
                _semantic_from_sample(clinic_t2_40[3]),
                clinic_t2_40[3],
            ),
        ]
        exp2d_scenarios: List[Dict[str, Any]] = []
        for sc_id, sc_name, env_p, usr_p, sem_c, sp in scenarios_spec:
            plan = ctrl.decide(env_p, usr_p, sem_c)
            _, segs = plan_dynamic_segments(sp.text, sem_c, plan)
            w_adp = _synth_from_plan(engine, sp, sem_c, plan, env_p, tmp_dir, plan_cache=plan_cache)
            sig = compute_audio_signal_stats(w_adp, SAMPLE_RATE)
            exp2d_scenarios.append({
                "scenario_id": sc_id,
                "name": sc_name,
                "text": sp.text,
                "strategy_mode": plan.strategy_mode,
                "base_speed": plan.base_speed,
                "key_field_speed": plan.key_field_speed,
                "corrected_field_speed": plan.corrected_field_speed,
                "pause_ms": plan.pause_ms,
                "key_pause_ms": plan.key_pause_ms,
                "segment_count": len(segs),
                "band_gains_db": plan.band_gains_db,
                "drc_strength": plan.drc_strength,
                "duration_s": sig["duration_s"],
                "clarity_band_db": sig["clarity_band_db"],
                "clipping_rate": sig["clipping_rate"],
                "reasons": plan.decision_reasons,
            })

    # ------------------------------------------------------------------
    # Exp 2C: 5 Corpora + Polyphone Hard Set Generalization Evaluation
    # ------------------------------------------------------------------
    print("[Dir2-2C] Running 6-corpus cross-dataset generalization evaluation...", flush=True)
    quant_dir = PHASE3_OUT_DIR.parent.parent / "models" / "sherpa" / "quantized_phase3"
    # Check if Phase 3 Exp 1 produced an optimal sherpa-loadable Matcha model
    exp1_path = PHASE3_OUT_DIR / "exp1_quantization_and_models.json"
    opt_matcha_kwargs: Dict[str, Any] = {"ode_steps": 2}
    opt_label = "matcha_steps2_fp32"
    if exp1_path.is_file():
        e1 = json.loads(exp1_path.read_text(encoding="utf-8"))
        best_m = e1.get("best_schemes", {}).get("best_matcha_scheme", "fp32")
        cand_ac = quant_dir / f"matcha_steps3_{best_m}.onnx"
        if e1.get("exp1a_matcha_quantization", {}).get(best_m, {}).get("sherpa_runnable") and cand_ac.is_file():
            opt_matcha_kwargs = {"acoustic_model_path": cand_ac, "quantize_mode": best_m}
            opt_label = f"matcha_{best_m}"

    corpus_models = [
        ("matcha_fp32", "matcha_vocos", {"ode_steps": 3}, None),  # Full 690 samples
        (opt_label, "matcha_vocos", opt_matcha_kwargs, 40),       # 40/set (all 30 for polyphone)
        ("piper_xiaoya_fp32", "piper_zh_xiaoya", {}, 40),
        ("vits_aishell3_8k", "vits_aishell3", {}, 40),
    ]
    exp2c_corpora: Dict[str, Dict[str, Any]] = {}
    with tempfile.TemporaryDirectory() as tmp2:
        tmp2_dir = Path(tmp2)
        for m_label, b_name, kw, max_per_ds in corpus_models:
            eng = create_tts_engine(backend=b_name, num_threads=threads, cache_dir=tmp2_dir / f"c_{m_label}", **kw)
            eng.warmup()
            ds_out: Dict[str, Any] = {}
            for ds_name, all_sps in datasets.items():
                subset = all_sps if max_per_ds is None else all_sps[:max_per_ds]
                cers, kers, recalls, negs, nums, drugs, rtfs = [], [], [], [], [], [], []
                ds_eval_items: List[Tuple[Any, ...]] = []
                # Step 1: Strictly sequential TTS synthesis & uncontended RTF timing
                for sp in subset:
                    out_w = tmp2_dir / m_label / ds_name / f"{sp.sample_id}.wav"
                    res = eng.synthesize(
                        sp.text,
                        out_w,
                        mode="tn_psp_ec",
                        action=sp.action,
                        use_cache=False,
                        cacheable=False,
                        clear_speech=(ds_name in ("clinic_medical", "medical_polyphone_hard")),
                        speaking_style="field_protected" if sp.speech_hints else "default",
                        speech_hints=sp.speech_hints,
                    )
                    sr, pcm = wavfile.read(str(out_w))
                    wav_f = pcm.astype(np.float32) / 32768.0
                    rtfs.append(res.rtf)
                    ds_eval_items.append((wav_f, sr, sp.text, sp.target_fields, sp.negation_terms, sp.numeric_terms, sp.drug_terms))

                # Step 2: Parallel offline dual-ASR evaluation after TTS timing completes
                for sp, ev in zip(subset, evaluator.evaluate_batch(ds_eval_items, use_both=True, workers=4)):
                    cers.append(ev["dual_cer"])
                    if sp.target_fields:
                        kers.append(ev["dual_ker"])
                        recalls.append(ev["dual_field_recall"])
                    if sp.negation_terms:
                        negs.append(ev["dual_negation_acc"])
                    if sp.numeric_terms:
                        nums.append(ev["dual_numeric_acc"])
                    if sp.drug_terms:
                        drugs.append(ev["dual_drug_acc"])

                ds_out[ds_name] = {
                    "sample_count": len(subset),
                    "overlap_note": subset[0].training_overlap_note if subset else "",
                    "rtf_mean": _mean(rtfs, 4),
                    "dual_cer": _mean(cers, 4),
                    "dual_ker": _mean(kers, 4),
                    "dual_field_recall": _mean(recalls, 4),
                    "dual_negation_acc": _mean(negs, 4),
                    "dual_numeric_acc": _mean(nums, 4),
                    "dual_drug_acc": _mean(drugs, 4),
                }
                print(
                    f"  [2C] {m_label:20s} {ds_name:22s} N={len(subset):3d} "
                    f"cer={ds_out[ds_name]['dual_cer']} recall={ds_out[ds_name]['dual_field_recall']}",
                    flush=True,
                )
            exp2c_corpora[m_label] = ds_out
            del eng
            gc.collect()

    report = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "threads": threads,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "note": "All acoustic scores use dual offline ASR proxies (Zipformer + SenseVoice INT8) and real DEMAND/MUSAN noise; separate from human blind listening.",
        },
        "exp2a_enhancement_methods": exp2a_results,
        "exp2a_frequency_response": freq_response_data,
        "exp2b_noise_snr_matrix": matrix_results,
        "exp2b_delta_vs_default": delta_vs_default,
        "exp2b_delta_vs_fixed": delta_vs_fixed,
        "exp2c_cross_dataset_generalization": exp2c_corpora,
        "exp2d_adaptive_scenarios": exp2d_scenarios,
    }
    json_out = PHASE3_OUT_DIR / "exp2_adaptive_and_robustness.json"
    md_out = PHASE3_OUT_DIR / "exp2_adaptive_and_robustness.md"
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_out.write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: Dict[str, Any]) -> str:
    p = report["platform"]
    lines = [
        f"# 方向 02：自适应清晰语音、声学增强对照与多噪声/多语料鲁棒性报告（{p['system']} / {p['machine']}）",
        "",
        f"> 注：所有客观指标均使用 **双独立 ASR 代理（Zipformer RNN-T + SenseVoice CTC INT8）** 与 **真实 DEMAND/MUSAN 噪声池** 实测，与真人主观盲听严格区隔。",
        "",
        "## 2A. 6 种声学增强方法受控对比（N=40 医疗确认句，统一响度对齐）",
        "",
        "| 方法 | Clean 召回 | Multi-Talker 10dB | Public Indoor 5dB | Elderly 0dB | Clean CER | 削波率 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m, conds in report["exp2a_enhancement_methods"].items():
        lines.append(
            f"| `{m}` | {conds['clean']['dual_field_recall']} | "
            f"{conds['multi_talker_10dB']['dual_field_recall']} | "
            f"{conds['public_indoor_5dB']['dual_field_recall']} | "
            f"{conds['elderly_channel_0dB']['dual_field_recall']} | "
            f"{conds['clean']['dual_cer']} | {conds['clean']['mean_clipping_rate']} |"
        )

    lines.extend([
        "",
        "## 2B. 5 噪声环境 × 5 信噪比鲁棒性矩阵（关键字段双 ASR 召回率）",
        "",
        "### Adaptive Clear Speech 实测矩阵 (N=40)",
        "",
        "| 环境类型 | Clean | 20 dB | 10 dB | 5 dB | 0 dB |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    adp_mat = report["exp2b_noise_snr_matrix"]["adaptive_clear_speech"]
    for env in NOISE_ENVS:
        vals = [str(adp_mat[env][sl]["dual_field_recall"]) for sl, _ in SNR_LEVELS]
        lines.append(f"| `{env}` | " + " | ".join(vals) + " |")

    lines.extend([
        "",
        "### 相对 Default 基线提升量 Δ（Adaptive − Default）",
        "",
        "| 环境类型 | Clean | 20 dB | 10 dB | 5 dB | 0 dB |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for env in NOISE_ENVS:
        vals = [f"{report['exp2b_delta_vs_default'][env][sl]:+.4f}" for sl, _ in SNR_LEVELS]
        lines.append(f"| `{env}` | " + " | ".join(vals) + " |")

    lines.extend([
        "",
        "## 2C. 5 大语料库与医疗多音字困难集跨数据集泛化评测",
        "",
        "| 模型 | 数据集 (N) | 训练语料关系 | CER | 字段召回 | 否定准确率 | 数字准确率 | 药名准确率 |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for m_lbl, ds_map in report["exp2c_cross_dataset_generalization"].items():
        for ds_name, info in ds_map.items():
            lines.append(
                f"| `{m_lbl}` | `{ds_name}` ({info['sample_count']}) | {info['overlap_note']} | "
                f"{info['dual_cer']} | {info['dual_field_recall']} | {info['dual_negation_acc']} | "
                f"{info['dual_numeric_acc']} | {info['dual_drug_acc']} |"
            )

    lines.extend([
        "",
        "## 2D. 7 类环境/用户/语义自适应场景决策验证",
        "",
        "| 场景 | 策略模式 | 常规/关键/更正语速 | 停顿(主/键 ms) | 6频带增益(dB) | 时长(s) | 削波率 |",
        "| :--- | :--- | :---: | :---: | :--- | ---: | ---: |",
    ])
    for sc in report["exp2d_adaptive_scenarios"]:
        spds = f"{sc['base_speed']} / {sc['key_field_speed']} / {sc['corrected_field_speed']}"
        pauses = f"{sc['pause_ms']} / {sc['key_pause_ms']}"
        lines.append(
            f"| {sc['name']} | `{sc['strategy_mode']}` | {spds} | {pauses} | {sc['band_gains_db']} | {sc['duration_s']} | {sc['clipping_rate']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 Direction 02 experiments.")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    rep = run_direction2_experiments(threads=args.threads)
    print(f"Direction 02 complete in {rep['platform']['elapsed_s']}s -> {PHASE3_OUT_DIR / 'exp2_adaptive_and_robustness.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
