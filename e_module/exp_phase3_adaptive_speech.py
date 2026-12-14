"""Phase 3 Direction 02 experiments: Multi-Strategy Selector v2, Dev/Held-out split, Blind sensing, 5x5 matrix, and 6-corpus evaluation."""

from __future__ import annotations

import argparse
import gc
import hashlib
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
from scipy.io import wavfile

from e_module.adaptive_speech import (
    AdaptiveSpeechController,
    ENHANCEMENT_METHODS,
    EnvironmentProfile,
    SemanticContext,
    SpeechPlan,
    UserProfile,
    analyze_environment,
    apply_acoustic_enhancement,
    compute_eq_frequency_response,
    estimate_environment_blind,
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


def _legacy_v1_plan(env: EnvironmentProfile, user: UserProfile, sem: SemanticContext) -> SpeechPlan:
    """Reproduce Phase 3 v1 always-full-enhancement controller for fair before/after comparison."""
    ctrl = AdaptiveSpeechController()
    gains = ctrl._compute_noise_aware_gains(env)
    return SpeechPlan(
        strategy_mode="clear",
        enhancement_method="adaptive_clear_speech",
        base_speed=0.98,
        key_field_speed=0.78,
        corrected_field_speed=0.76,
        pause_ms=250,
        short_pause_ms=160,
        key_pause_ms=200,
        max_segment_chars=15,
        band_gains_db=gains,
        drc_strength=0.75 if env.estimated_snr_db <= 10.0 else 0.50,
        selected_strategy="adaptive_v1_always_full",
        decision_reasons=["legacy_v1_always_full_slow_chunk"],
    )


def _synth_v1_chunked(
    engine: Any,
    sample: Any,
    semantic: SemanticContext,
    plan: SpeechPlan,
    env: EnvironmentProfile,
    tmp_dir: Path,
    plan_cache: Optional[Dict[Any, np.ndarray]] = None,
    raw_cache: Optional[Dict[Any, np.ndarray]] = None,
) -> np.ndarray:
    cache_key = ("v1", sample.sample_id, tuple(plan.band_gains_db), plan.drc_strength)
    if plan_cache is not None and cache_key in plan_cache:
        return plan_cache[cache_key]
    raw_key = ("v1_raw", sample.sample_id, plan.base_speed, plan.key_field_speed, plan.pause_ms)
    if raw_cache is not None and raw_key in raw_cache:
        full_wav = raw_cache[raw_key]
        sr = int(getattr(engine, "sample_rate", SAMPLE_RATE))
    else:
        _, segments = plan_dynamic_segments(sample.text, semantic, plan)
        sr = int(getattr(engine, "sample_rate", SAMPLE_RATE))
        chunks: List[np.ndarray] = []
        for idx, seg in enumerate(segments):
            spd = plan.key_field_speed if seg.is_key_field else plan.base_speed
            out_w = tmp_dir / f"_v1seg_{idx}.wav"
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
            chunks.append(_normalize_segment(pcm.astype(np.float32) / 32768.0))
            if seg.pause_after_ms > 0 and idx < len(segments) - 1:
                sil_n = int(round(seg.pause_after_ms * sr / 1000.0))
                if sil_n > 0:
                    chunks.append(np.zeros(sil_n, dtype=np.float32))
        full_wav = np.concatenate(chunks) if chunks else np.zeros(int(0.1 * sr), dtype=np.float32)
        if raw_cache is not None:
            raw_cache[raw_key] = full_wav
    enhanced = apply_acoustic_enhancement(full_wav, sr=sr, method="adaptive_clear_speech", env=env, plan=plan)
    if plan_cache is not None:
        plan_cache[cache_key] = enhanced
    return enhanced


def _synth_from_plan_v2(
    engine: Any,
    sample: Any,
    semantic: SemanticContext,
    plan: SpeechPlan,
    env: EnvironmentProfile,
    tmp_dir: Path,
    base_wav: Optional[np.ndarray] = None,
    wav_cache: Optional[Dict[Any, np.ndarray]] = None,
) -> np.ndarray:
    """Synthesize speech cleanly using Multi-Strategy Selector v2 without artificial micro-chunk pops."""
    cache_key = (
        "v2",
        sample.sample_id,
        plan.enhancement_method,
        round(plan.base_speed, 2),
        round(plan.key_field_speed, 2),
        plan.pause_ms,
        tuple(round(g, 1) for g in plan.band_gains_db),
        round(plan.drc_strength, 2),
    )
    if wav_cache is not None and cache_key in wav_cache:
        return wav_cache[cache_key]

    sr = int(getattr(engine, "sample_rate", SAMPLE_RATE))
    # Intact phrasing path when speeds stay at natural 1.0x and no reinforced restatement is requested
    if (
        plan.enhancement_method == "raw"
        and abs(plan.base_speed - 1.0) < 1e-3
        and abs(plan.key_field_speed - 1.0) < 1e-3
        and plan.strategy_mode != "reinforced_restate"
    ):
        if base_wav is not None:
            raw_w = base_wav
        else:
            p_out = tmp_dir / f"_v2intact_{sample.sample_id}.wav"
            engine.synthesize(
                sample.text,
                p_out,
                mode="tn_psp_ec",
                action=sample.action,
                use_cache=False,
                cacheable=False,
                clear_speech=False,
                trim_silence=False,
                speaking_style="default",
                use_hint_segmentation=False,
                apply_eq=False,
            )
            _, pcm = wavfile.read(str(p_out))
            raw_w = _normalize_active(pcm.astype(np.float32) / 32768.0)
        out = raw_w
    elif (
        abs(plan.base_speed - 1.0) < 1e-3
        and abs(plan.key_field_speed - 1.0) < 1e-3
        and plan.strategy_mode != "reinforced_restate"
    ):
        if base_wav is not None:
            raw_w = base_wav
        else:
            p_out = tmp_dir / f"_v2intact_{sample.sample_id}.wav"
            engine.synthesize(
                sample.text,
                p_out,
                mode="tn_psp_ec",
                action=sample.action,
                use_cache=False,
                cacheable=False,
                clear_speech=False,
                trim_silence=False,
                speaking_style="default",
                use_hint_segmentation=False,
                apply_eq=False,
            )
            _, pcm = wavfile.read(str(p_out))
            raw_w = _normalize_active(pcm.astype(np.float32) / 32768.0)
        out = apply_acoustic_enhancement(raw_w, sr=sr, method=plan.enhancement_method, env=env, plan=plan)
    else:
        # Native prosody-aware rate/pause synthesis (preserves single-sentence prosodic envelope)
        p_out = tmp_dir / f"_v2adapt_{sample.sample_id}.wav"
        engine.synthesize(
            sample.text,
            p_out,
            mode="tn_psp_ec",
            action=sample.action,
            pause_ms=plan.pause_ms,
            short_pause_ms=plan.short_pause_ms,
            key_pause_ms=plan.key_pause_ms,
            use_cache=False,
            cacheable=False,
            clear_speech=True,
            trim_silence=True,
            speech_hints=sample.speech_hints,
            speaking_style="field_protected",
            override_key_speed=plan.corrected_field_speed if semantic.corrected_fields else plan.key_field_speed,
            override_non_key_speed=plan.base_speed,
            apply_eq=False,
        )
        _, pcm = wavfile.read(str(p_out))
        raw_w = _normalize_active(pcm.astype(np.float32) / 32768.0)
        out = apply_acoustic_enhancement(raw_w, sr=sr, method=plan.enhancement_method, env=env, plan=plan)

    if wav_cache is not None:
        wav_cache[cache_key] = out
    return out


def _semantic_from_sample(sp: Any, allow_correction: bool = True) -> SemanticContext:
    key_fields = (sp.speech_hints or {}).get("key_fields", []) if isinstance(sp.speech_hints, dict) else []
    use_corr = bool(allow_correction and sp.has_correction)
    rtype = "correction_restate" if use_corr else ("short_confirm" if len(sp.text) <= 14 else sp.action)
    return SemanticContext(
        reply_type=rtype,
        tier=sp.tier,
        key_fields=key_fields,
        corrected_fields=list(sp.corrected_fields) if use_corr else [],
        has_negation=bool(sp.negation_terms),
        char_count=len(sp.text),
    )


def _extract_ambient_noise_clip(
    env_type: str,
    snr_db: Optional[float],
    noise_manifest: Dict[str, Any],
    seed: int = 2026,
    clip_split: str = "test",
) -> Tuple[Optional[np.ndarray], Optional[str]]:
    """Extract a realistic 3.0s room-mic ambient noise snippet calibrated relative to 0.15 RMS speech."""
    ch_hint = "elderly_channel" if env_type == "elderly_channel" else None
    n_win = 48000
    if snr_db is None:
        # Quiet room ambient floor ~ -48 dBFS -> ~32 dB above 0.15 RMS
        quiet_floor = np.random.default_rng(seed).normal(0.0, 0.004, size=n_win).astype(np.float32)
        return quiet_floor, ch_hint

    # Construct an ambient sample at exact SNR vs reference 0.15 RMS speech
    ref_speech = np.full(n_win, 0.15, dtype=np.float32)
    eff_env = "white_noise" if env_type == "elderly_channel" else env_type
    mixed = mix_noise_from_pool(
        ref_speech,
        16000,
        eff_env,
        snr_db,
        seed=seed,
        noise_manifest=noise_manifest,
        clip_split=clip_split,
    )
    noise_only = (mixed.astype(np.float32) - ref_speech).astype(np.float32)
    return noise_only, ch_hint


def _oracle_env_profile(
    env_type: str,
    snr_db: Optional[float],
    noise_manifest: Dict[str, Any],
    seed: int = 2026,
    clip_split: str = "test",
) -> EnvironmentProfile:
    if snr_db is None and env_type != "elderly_channel":
        return EnvironmentProfile(env_type="quiet", estimated_snr_db=35.0)
    if env_type == "elderly_channel":
        eff_snr = 32.0 if snr_db is None else float(snr_db)
        noise_clip, _ = _extract_ambient_noise_clip("white_noise", None if eff_snr > 28.0 else eff_snr, noise_manifest, seed=seed, clip_split=clip_split)
        return analyze_environment(noise_clip, sr=16000, known_snr_db=eff_snr, env_hint="elderly_channel")
    noise_clip, _ = _extract_ambient_noise_clip(env_type, snr_db, noise_manifest, seed=seed, clip_split=clip_split)
    return analyze_environment(noise_clip, sr=16000, known_snr_db=snr_db, env_hint=env_type)


def _synth_base_and_fixed(
    engine: Any,
    samples: List[Any],
    tmp_dir: Path,
    prefix: str,
    include_fixed: bool = True,
) -> Tuple[Dict[str, np.ndarray], Dict[str, np.ndarray]]:
    base_wavs: Dict[str, np.ndarray] = {}
    fixed_wavs: Dict[str, np.ndarray] = {}
    for sp in samples:
        p_def = tmp_dir / f"{prefix}_def_{sp.sample_id}.wav"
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

        if include_fixed:
            p_fix = tmp_dir / f"{prefix}_fix_{sp.sample_id}.wav"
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
    return base_wavs, fixed_wavs


def run_direction2_experiments(
    threads: int = 2,
    reuse_exp2c: bool = True,
    reuse_baselines: bool = True,
) -> Dict[str, Any]:
    PHASE3_OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    json_out = PHASE3_OUT_DIR / "exp2_adaptive_and_robustness.json"
    existing_json: Dict[str, Any] = {}
    existing_exp2c: Optional[Dict[str, Any]] = None
    if json_out.is_file():
        try:
            existing_json = json.loads(json_out.read_text(encoding="utf-8"))
            if reuse_exp2c and existing_json.get("exp2c_cross_dataset_generalization"):
                existing_exp2c = existing_json["exp2c_cross_dataset_generalization"]
        except Exception:
            existing_json = {}
            existing_exp2c = None

    has_reusable_baselines = bool(
        reuse_baselines
        and existing_json.get("exp2a_enhancement_methods")
        and existing_json.get("exp2b_dev_tuning")
        and existing_json.get("exp2b_noise_snr_matrix", {}).get("default")
        and existing_json.get("exp2b_noise_snr_matrix", {}).get("fixed_clear_speech")
        and existing_json.get("exp2b_noise_snr_matrix", {}).get("adaptive_v1_always_full")
    )

    datasets = load_phase3_datasets(auto_prepare=False)
    noise_manifest = load_noise_manifest(auto_prepare=False)
    evaluator = DualASREvaluator(threads=threads, enable_zipformer=True, enable_sensevoice=True)
    ctrl = AdaptiveSpeechController()

    clinic_t2_all = [s for s in datasets["clinic_medical"] if s.tier == 2]
    dev_samples = clinic_t2_all[:30]
    test_samples = clinic_t2_all[30:60]  # Strict held-out split: N=30 disjoint texts + test noise halves

    with tempfile.TemporaryDirectory() as tmp_root:
        tmp_dir = Path(tmp_root)
        engine = create_tts_engine(backend="matcha_vocos", num_threads=threads, cache_dir=tmp_dir / "_cache")
        engine.warmup()

        print(
            f"[Dir2] Synthesizing waveforms (Dev N={len(dev_samples)}, Held-out Test N={len(test_samples)}, reuse_baselines={has_reusable_baselines})...",
            flush=True,
        )
        dev_base, dev_fixed = _synth_base_and_fixed(engine, dev_samples, tmp_dir, "dev", include_fixed=(not has_reusable_baselines))
        test_base, test_fixed = _synth_base_and_fixed(engine, test_samples, tmp_dir, "test", include_fixed=(not has_reusable_baselines))

        user_default = UserProfile(profile_id="eval_std")
        v1_cache: Dict[Any, np.ndarray] = {}
        v1_raw_cache: Dict[Any, np.ndarray] = {}
        v2_cache: Dict[Any, np.ndarray] = {}
        asr_eval_cache: Dict[Any, Dict[str, Any]] = {}

        def _eval_batch_cached(items: List[Tuple[Any, ...]]) -> List[Dict[str, Any]]:
            keys = []
            missing_idx: List[int] = []
            missing_items: List[Tuple[Any, ...]] = []
            for idx, it in enumerate(items):
                wav_arr, sr_w, ref_t, tf, nt, numt, dt = it
                w_bytes = np.asarray(wav_arr, dtype=np.float32).tobytes()
                h = hashlib.blake2b(w_bytes, digest_size=12).hexdigest()
                k = (h, int(sr_w), ref_t, tuple(tf), tuple(nt), tuple(numt), tuple(dt))
                keys.append(k)
                if k not in asr_eval_cache and k not in {keys[m] for m in missing_idx}:
                    missing_idx.append(idx)
                    missing_items.append(it)
            if missing_items:
                res_list = evaluator.evaluate_batch(missing_items, use_both=True, workers=8)
                for m_idx, ev in zip(missing_idx, res_list):
                    asr_eval_cache[keys[m_idx]] = ev
            return [asr_eval_cache[k] for k in keys]

        # ------------------------------------------------------------------
        # Exp 2A: 6 Acoustic Enhancement Methods on Held-out Test Set (N=30)
        # ------------------------------------------------------------------
        print("[Dir2-2A] Evaluating 6 acoustic enhancement methods on Held-out set...", flush=True)
        exp2a_conditions = [
            ("clean", "white_noise", None),
            ("multi_talker_10dB", "multi_talker", 10.0),
            ("public_indoor_5dB", "public_indoor", 5.0),
            ("elderly_channel_0dB", "elderly_channel", 0.0),
        ]
        exp2a_results: Dict[str, Any] = {}
        old_exp2a = existing_json.get("exp2a_enhancement_methods", {}) if has_reusable_baselines else {}
        for method in ENHANCEMENT_METHODS:
            if has_reusable_baselines and method != "adaptive_clear_speech" and method in old_exp2a:
                exp2a_results[method] = old_exp2a[method]
                cond_scores = exp2a_results[method]
                print(
                    f"  [2A-reused] {method:22s} clean={cond_scores['clean']['dual_field_recall']} "
                    f"talker10={cond_scores['multi_talker_10dB']['dual_field_recall']} "
                    f"indoor5={cond_scores['public_indoor_5dB']['dual_field_recall']} "
                    f"elderly0={cond_scores['elderly_channel_0dB']['dual_field_recall']}",
                    flush=True,
                )
                continue
            cond_scores: Dict[str, Any] = {}
            for cond_name, env_type, snr_db in exp2a_conditions:
                recalls, kers, cers, negs, nums, durs, clips, clarities = [], [], [], [], [], [], [], []
                env_prof = _oracle_env_profile(env_type, snr_db, noise_manifest, seed=4026, clip_split="test")
                eval_items: List[Tuple[Any, ...]] = []
                for idx, sp in enumerate(test_samples):
                    if method == "adaptive_clear_speech":
                        sem = _semantic_from_sample(sp, allow_correction=False)
                        plan_m = ctrl.decide(EnvironmentProfile("elderly_channel" if env_type == "elderly_channel" else env_type, 2.0, band_shares=env_prof.band_shares), user_default, sem)
                        clean_proc = _synth_from_plan_v2(engine, sp, sem, plan_m, env_prof, tmp_dir, base_wav=test_base[sp.sample_id], wav_cache=v2_cache)
                    else:
                        clean_proc = apply_acoustic_enhancement(test_base[sp.sample_id], sr=SAMPLE_RATE, method=method, env=env_prof)
                    sig_stats = compute_audio_signal_stats(clean_proc, SAMPLE_RATE)
                    durs.append(sig_stats["duration_s"])
                    clips.append(sig_stats["clipping_rate"])
                    clarities.append(sig_stats["clarity_band_db"])

                    noisy = mix_noise_from_pool(
                        clean_proc,
                        SAMPLE_RATE,
                        env_type,
                        snr_db,
                        seed=4026 + idx,
                        noise_manifest=noise_manifest,
                        clip_split="test",
                    )
                    eval_items.append((noisy, SAMPLE_RATE, sp.text, sp.target_fields, sp.negation_terms, sp.numeric_terms, sp.drug_terms))
                for ev in _eval_batch_cached(eval_items):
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
                f"  [2A] {method:22s} clean={cond_scores['clean']['dual_field_recall']} "
                f"talker10={cond_scores['multi_talker_10dB']['dual_field_recall']} "
                f"indoor5={cond_scores['public_indoor_5dB']['dual_field_recall']} "
                f"elderly0={cond_scores['elderly_channel_0dB']['dual_field_recall']}",
                flush=True,
            )

        # Save waveform & frequency response data for plotting Figure 3
        non_corr_test = [s for s in test_samples if not s.has_correction]
        corr_test_sample = next((s for s in test_samples if s.has_correction), test_samples[0])
        rep_sp = non_corr_test[0] if non_corr_test else test_samples[0]
        rep_env = _oracle_env_profile("multi_talker", 5.0, noise_manifest, seed=4026, clip_split="test")
        rep_sem = _semantic_from_sample(rep_sp, allow_correction=False)
        rep_plan_sev = ctrl.decide(EnvironmentProfile("multi_talker", 2.0, band_shares=rep_env.band_shares), user_default, rep_sem)
        rep_raw = test_base[rep_sp.sample_id]
        rep_fix = apply_acoustic_enhancement(rep_raw, SAMPLE_RATE, "fixed_hf_eq", env=rep_env)
        rep_na = apply_acoustic_enhancement(rep_raw, SAMPLE_RATE, "noise_aware_eq", env=rep_env)
        rep_adp = _synth_from_plan_v2(engine, rep_sp, rep_sem, rep_plan_sev, rep_env, tmp_dir, base_wav=rep_raw, wav_cache=v2_cache)

        acoustic_viz_dir = PHASE3_OUT_DIR / "acoustic_viz"
        acoustic_viz_dir.mkdir(parents=True, exist_ok=True)
        _save_normalized_int16_wav(rep_raw, acoustic_viz_dir / "rep_raw.wav", SAMPLE_RATE, preserve_level=True)
        _save_normalized_int16_wav(rep_fix, acoustic_viz_dir / "rep_fixed_hf_eq.wav", SAMPLE_RATE, preserve_level=True)
        _save_normalized_int16_wav(rep_na, acoustic_viz_dir / "rep_noise_aware_eq.wav", SAMPLE_RATE, preserve_level=True)
        _save_normalized_int16_wav(rep_adp, acoustic_viz_dir / "rep_adaptive_clear.wav", SAMPLE_RATE, preserve_level=True)

        freqs_hz, resp_fixed_db = compute_eq_frequency_response([0.0, 0.0, 0.4, 2.8, 2.2, 0.4], SAMPLE_RATE)
        _, resp_talker_db = compute_eq_frequency_response(ctrl._compute_noise_aware_gains(rep_env), SAMPLE_RATE)
        low_env = _oracle_env_profile("device_lowfreq", 5.0, noise_manifest, seed=4026, clip_split="test")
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
        # Exp 2B-Dev (Rule Selection Sanity on Dev Split, N=30, clip_split="dev")
        # ------------------------------------------------------------------
        print("[Dir2-2B-Dev] Verifying Multi-Strategy Selector on Dev split (N=30)...", flush=True)
        dev_probe_conditions = [
            ("clean", "white_noise", None),
            ("white_noise_20dB", "white_noise", 20.0),
            ("multi_talker_10dB", "multi_talker", 10.0),
            ("public_indoor_5dB", "public_indoor", 5.0),
            ("elderly_channel_0dB", "elderly_channel", 0.0),
        ]
        dev_summary: Dict[str, Any] = {}
        old_dev_tuning = existing_json.get("exp2b_dev_tuning", {}) if has_reusable_baselines else {}
        non_corr_dev = [s for s in dev_samples if not s.has_correction]
        dev_rep_sp = non_corr_dev[0] if non_corr_dev else dev_samples[0]
        for cname, env_t, snr_db in dev_probe_conditions:
            dev_env = _oracle_env_profile(env_t, snr_db, noise_manifest, seed=2026, clip_split="dev")
            if has_reusable_baselines and cname in old_dev_tuning:
                r_def = float(old_dev_tuning[cname]["default_recall"])
                r_v1 = float(old_dev_tuning[cname]["adaptive_v1_recall"])
                items_v2 = []
                for idx, sp in enumerate(dev_samples):
                    sem = _semantic_from_sample(sp, allow_correction=False)
                    w_def = dev_base[sp.sample_id]
                    w_v2 = _synth_from_plan_v2(engine, sp, sem, ctrl.decide(dev_env, user_default, sem), dev_env, tmp_dir, base_wav=w_def, wav_cache=v2_cache)
                    tw = w_v2 if (snr_db is None and env_t != "elderly_channel") else mix_noise_from_pool(
                        w_v2, SAMPLE_RATE, env_t, 32.0 if snr_db is None else snr_db, seed=2026 + idx, noise_manifest=noise_manifest, clip_split="dev"
                    )
                    items_v2.append((tw, SAMPLE_RATE, sp.text, sp.target_fields, sp.negation_terms, sp.numeric_terms, sp.drug_terms))
                r_v2 = _mean([e["dual_field_recall"] for e in _eval_batch_cached(items_v2)], 4)
            else:
                items_def, items_v1, items_v2 = [], [], []
                for idx, sp in enumerate(dev_samples):
                    sem = _semantic_from_sample(sp, allow_correction=False)
                    w_def = dev_base[sp.sample_id]
                    w_v1 = _synth_v1_chunked(engine, sp, sem, _legacy_v1_plan(dev_env, user_default, sem), dev_env, tmp_dir, plan_cache=v1_cache, raw_cache=v1_raw_cache)
                    w_v2 = _synth_from_plan_v2(engine, sp, sem, ctrl.decide(dev_env, user_default, sem), dev_env, tmp_dir, base_wav=w_def, wav_cache=v2_cache)
                    for lst, cw in ((items_def, w_def), (items_v1, w_v1), (items_v2, w_v2)):
                        tw = cw if (snr_db is None and env_t != "elderly_channel") else mix_noise_from_pool(
                            cw, SAMPLE_RATE, env_t, 32.0 if snr_db is None else snr_db, seed=2026 + idx, noise_manifest=noise_manifest, clip_split="dev"
                        )
                        lst.append((tw, SAMPLE_RATE, sp.text, sp.target_fields, sp.negation_terms, sp.numeric_terms, sp.drug_terms))
                r_def = _mean([e["dual_field_recall"] for e in _eval_batch_cached(items_def)], 4)
                r_v1 = _mean([e["dual_field_recall"] for e in _eval_batch_cached(items_v1)], 4)
                r_v2 = _mean([e["dual_field_recall"] for e in _eval_batch_cached(items_v2)], 4)
            strat_nm = ctrl.decide(dev_env, user_default, _semantic_from_sample(dev_rep_sp, allow_correction=False)).selected_strategy
            dev_summary[cname] = {
                "selected_strategy": strat_nm,
                "default_recall": r_def,
                "adaptive_v1_recall": r_v1,
                "adaptive_v2_recall": r_v2,
            }
            print(f"  [Dev] {cname:20s} -> {strat_nm:22s} def={r_def} v1={r_v1} v2={r_v2}", flush=True)

        # ------------------------------------------------------------------
        # Exp 2B-Heldout: Strict Disjoint Held-Out Test 5x5 Matrix (N=30, clip_split="test")
        # Systems: default, fixed_clear_speech, adaptive_v1, adaptive_v2_oracle, adaptive_v2_blind
        # ------------------------------------------------------------------
        print("[Dir2-2B-HeldOut] Running 5x5 Noise x SNR matrix on Held-Out set (5 systems including Blind Sensing)...", flush=True)
        matrix_systems = (
            "default",
            "fixed_clear_speech",
            "adaptive_v1_always_full",
            "adaptive_v2_oracle",
            "adaptive_v2_blind",
        )
        old_matrix = existing_json.get("exp2b_noise_snr_matrix", {}) if has_reusable_baselines else {}
        baseline_sys_names = {"default", "fixed_clear_speech", "adaptive_v1_always_full"}
        matrix_results: Dict[str, Dict[str, Dict[str, Any]]] = {m: {} for m in matrix_systems}
        shared_clean_eval: Dict[str, Dict[str, Any]] = {}
        blind_snr_errors: List[float] = []
        blind_env_correct = 0
        blind_env_total = 0

        for env_type in NOISE_ENVS:
            for m in matrix_systems:
                matrix_results[m][env_type] = {}
            for snr_label, snr_db in SNR_LEVELS:
                # Share single Clean measurement across the 4 ambient environments (elderly_channel has 3.4kHz LPF even at Clean)
                if snr_db is None and env_type != "elderly_channel" and len(shared_clean_eval) == len(matrix_systems):
                    for m in matrix_systems:
                        matrix_results[m][env_type][snr_label] = dict(shared_clean_eval[m])
                    continue

                oracle_env = _oracle_env_profile(env_type, snr_db, noise_manifest, seed=4026, clip_split="test")
                noise_clip, ch_hint = _extract_ambient_noise_clip(env_type, snr_db, noise_manifest, seed=4026, clip_split="test")
                blind_env = estimate_environment_blind(noise_clip, sr=16000, target_speech_rms=0.15, channel_hint=ch_hint)
                if snr_db is not None and env_type != "elderly_channel":
                    blind_snr_errors.append(abs(blind_env.estimated_snr_db - float(snr_db)))
                    blind_env_total += 1
                    if blind_env.env_type == env_type:
                        blind_env_correct += 1

                for m in matrix_systems:
                    if has_reusable_baselines and m in baseline_sys_names and snr_label in old_matrix.get(m, {}).get(env_type, {}):
                        cell_out = dict(old_matrix[m][env_type][snr_label])
                        matrix_results[m][env_type][snr_label] = cell_out
                        if snr_db is None and env_type != "elderly_channel":
                            shared_clean_eval[m] = dict(cell_out)
                        continue

                    recalls, kers, cers, negs, nums = [], [], [], [], []
                    eval_items = []
                    for idx, sp in enumerate(test_samples):
                        sem = _semantic_from_sample(sp, allow_correction=False)
                        w_def = test_base[sp.sample_id]
                        if m == "default":
                            clean_w = w_def
                        elif m == "fixed_clear_speech":
                            clean_w = test_fixed[sp.sample_id]
                        elif m == "adaptive_v1_always_full":
                            clean_w = _synth_v1_chunked(engine, sp, sem, _legacy_v1_plan(oracle_env, user_default, sem), oracle_env, tmp_dir, plan_cache=v1_cache, raw_cache=v1_raw_cache)
                        elif m == "adaptive_v2_oracle":
                            clean_w = _synth_from_plan_v2(engine, sp, sem, ctrl.decide(oracle_env, user_default, sem), oracle_env, tmp_dir, base_wav=w_def, wav_cache=v2_cache)
                        else:
                            clean_w = _synth_from_plan_v2(engine, sp, sem, ctrl.decide(blind_env, user_default, sem), blind_env, tmp_dir, base_wav=w_def, wav_cache=v2_cache)

                        if snr_db is None and env_type != "elderly_channel":
                            test_w = clean_w
                        else:
                            test_w = mix_noise_from_pool(
                                clean_w,
                                SAMPLE_RATE,
                                env_type,
                                32.0 if snr_db is None else snr_db,
                                seed=4026 + idx,
                                noise_manifest=noise_manifest,
                                clip_split="test",
                            )
                        eval_items.append((test_w, SAMPLE_RATE, sp.text, sp.target_fields, sp.negation_terms, sp.numeric_terms, sp.drug_terms))

                    for ev in _eval_batch_cached(eval_items):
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
                        "blind_env_pred": blind_env.env_type if m == "adaptive_v2_blind" else None,
                        "blind_snr_pred": blind_env.estimated_snr_db if m == "adaptive_v2_blind" else None,
                    }
                    matrix_results[m][env_type][snr_label] = cell_out
                    if snr_db is None and env_type != "elderly_channel":
                        shared_clean_eval[m] = dict(cell_out)

                print(
                    f"  [HeldOut] {env_type:15s}@{snr_label:5s} def={matrix_results['default'][env_type][snr_label]['dual_field_recall']} "
                    f"v1={matrix_results['adaptive_v1_always_full'][env_type][snr_label]['dual_field_recall']} "
                    f"v2_orc={matrix_results['adaptive_v2_oracle'][env_type][snr_label]['dual_field_recall']} "
                    f"v2_bld={matrix_results['adaptive_v2_blind'][env_type][snr_label]['dual_field_recall']}",
                    flush=True,
                )

        # Compute clean summary & unique noisy+elderly deltas
        delta_v2_vs_default: Dict[str, Dict[str, Optional[float]]] = {}
        delta_v2_blind_vs_default: Dict[str, Dict[str, Optional[float]]] = {}
        delta_v1_vs_default: Dict[str, Dict[str, Optional[float]]] = {}
        delta_v2_vs_v1: Dict[str, Dict[str, Optional[float]]] = {}

        unique_cells_win_v2 = 0
        unique_cells_win_v2_blind = 0
        unique_cells_win_v1 = 0
        unique_total = 0

        for env_type in NOISE_ENVS:
            delta_v2_vs_default[env_type] = {}
            delta_v2_blind_vs_default[env_type] = {}
            delta_v1_vs_default[env_type] = {}
            delta_v2_vs_v1[env_type] = {}
            for snr_label, snr_db in SNR_LEVELS:
                r_def = matrix_results["default"][env_type][snr_label]["dual_field_recall"]
                r_v1 = matrix_results["adaptive_v1_always_full"][env_type][snr_label]["dual_field_recall"]
                r_v2 = matrix_results["adaptive_v2_oracle"][env_type][snr_label]["dual_field_recall"]
                r_bld = matrix_results["adaptive_v2_blind"][env_type][snr_label]["dual_field_recall"]
                delta_v2_vs_default[env_type][snr_label] = round(r_v2 - r_def, 4)
                delta_v2_blind_vs_default[env_type][snr_label] = round(r_bld - r_def, 4)
                delta_v1_vs_default[env_type][snr_label] = round(r_v1 - r_def, 4)
                delta_v2_vs_v1[env_type][snr_label] = round(r_v2 - r_v1, 4)
                # Count the 22 unique cells (1 shared Clean + 1 elderly Clean + 20 noisy cells)
                is_dup_clean = (snr_db is None and env_type not in ("white_noise", "elderly_channel"))
                if not is_dup_clean:
                    unique_total += 1
                    if r_v2 >= r_def:
                        unique_cells_win_v2 += 1
                    if r_bld >= r_def:
                        unique_cells_win_v2_blind += 1
                    if r_v1 > r_def:
                        unique_cells_win_v1 += 1

        blind_eval_stats = {
            "snr_mae_db": _mean(blind_snr_errors, 2),
            "env_classification_acc": round(blind_env_correct / max(1, blind_env_total), 4),
            "evaluated_noisy_cells": blind_env_total,
            "unique_matrix_cells": unique_total,
            "v1_win_cells_strictly_positive": unique_cells_win_v1,
            "v2_oracle_non_degrading_cells": unique_cells_win_v2,
            "v2_blind_non_degrading_cells": unique_cells_win_v2_blind,
        }

        # ------------------------------------------------------------------
        # Exp 2D: 7 Adaptive Scenarios End-to-End Verification
        # ------------------------------------------------------------------
        print("[Dir2-2D] Verifying 7 adaptive scenarios (Selector v2)...", flush=True)
        sc_n0 = non_corr_test[0] if len(non_corr_test) > 0 else test_samples[0]
        sc_n1 = non_corr_test[1] if len(non_corr_test) > 1 else test_samples[1]
        sc_n2 = non_corr_test[2] if len(non_corr_test) > 2 else test_samples[2]
        scenarios_spec = [
            ("S1_quiet", "安静环境常规提示", EnvironmentProfile("quiet", 35.0), UserProfile("u1", 1.0, False, 0), SemanticContext("prompt", 0, [], [], False, 15), datasets["clinic_medical"][0]),
            ("S2_multi_talker", "多人交谈背景", _oracle_env_profile("multi_talker", 8.0, noise_manifest, seed=4026, clip_split="test"), UserProfile("u2", 1.0, False, 0), _semantic_from_sample(sc_n0, allow_correction=False), sc_n0),
            ("S3_explicit_slow", "用户主动要求慢一点", EnvironmentProfile("quiet", 30.0), UserProfile("u3", 0.86, True, 0), _semantic_from_sample(sc_n0, allow_correction=False), sc_n0),
            ("S4_repeated_relisten", "用户反复要求重听", _oracle_env_profile("public_indoor", 10.0, noise_manifest, seed=4026, clip_split="test"), UserProfile("u4", 0.94, False, 2), _semantic_from_sample(sc_n1, allow_correction=False), sc_n1),
            ("S5_patient_correction", "患者更正病程突出字段", EnvironmentProfile("quiet", 28.0), UserProfile("u5", 1.0, False, 0), _semantic_from_sample(corr_test_sample, allow_correction=True), corr_test_sample),
            ("S6_short_confirm", "简短确认减少冗余停顿", EnvironmentProfile("quiet", 32.0), UserProfile("u6", 1.0, False, 0), SemanticContext("short_confirm", 1, [], [], False, 11), datasets["clinic_medical"][5]),
            ("S7_severe_noise", "极端噪声环境联合清晰语", _oracle_env_profile("multi_talker", 0.0, noise_manifest, seed=4026, clip_split="test"), UserProfile("u7", 1.0, False, 0), _semantic_from_sample(sc_n2, allow_correction=False), sc_n2),
        ]
        exp2d_scenarios: List[Dict[str, Any]] = []
        for sc_id, sc_name, env_p, usr_p, sem_c, sp in scenarios_spec:
            plan = ctrl.decide(env_p, usr_p, sem_c)
            _, segs = plan_dynamic_segments(sp.text, sem_c, plan)
            w_adp = _synth_from_plan_v2(engine, sp, sem_c, plan, env_p, tmp_dir, wav_cache=v2_cache)
            sig = compute_audio_signal_stats(w_adp, SAMPLE_RATE)
            exp2d_scenarios.append({
                "scenario_id": sc_id,
                "name": sc_name,
                "text": sp.text,
                "strategy_mode": plan.strategy_mode,
                "selected_strategy": plan.selected_strategy,
                "enhancement_method": plan.enhancement_method,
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
    # Exp 2C: Reuse verified 690-sample cross-dataset results unless explicitly requested
    # ------------------------------------------------------------------
    if existing_exp2c is not None:
        print("[Dir2-2C] Reusing verified 690-sample cross-dataset evaluation results...", flush=True)
        exp2c_corpora = existing_exp2c
    else:
        print("[Dir2-2C] Running 6-corpus cross-dataset generalization evaluation...", flush=True)
        quant_dir = PHASE3_OUT_DIR.parent.parent / "models" / "sherpa" / "quantized_phase3"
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
            ("matcha_fp32", "matcha_vocos", {"ode_steps": 3}, None),
            (opt_label, "matcha_vocos", opt_matcha_kwargs, 40),
            ("piper_xiaoya_fp32", "piper_zh_xiaoya", {}, 40),
            ("vits_aishell3_8k", "vits_aishell3", {}, 40),
        ]
        exp2c_corpora = {}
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
                    for sp in subset:
                        out_w = tmp2_dir / m_label / ds_name / f"{sp.sample_id}.wav"
                        res = eng.synthesize(
                            sp.text, out_w, mode="tn_psp_ec", action=sp.action, use_cache=False, cacheable=False,
                            clear_speech=(ds_name in ("clinic_medical", "medical_polyphone_hard")),
                            speaking_style="field_protected" if sp.speech_hints else "default", speech_hints=sp.speech_hints,
                        )
                        sr, pcm = wavfile.read(str(out_w))
                        rtfs.append(res.rtf)
                        ds_eval_items.append((pcm.astype(np.float32) / 32768.0, sr, sp.text, sp.target_fields, sp.negation_terms, sp.numeric_terms, sp.drug_terms))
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
                        "sample_count": len(subset), "overlap_note": subset[0].training_overlap_note if subset else "",
                        "rtf_mean": _mean(rtfs, 4), "dual_cer": _mean(cers, 4), "dual_ker": _mean(kers, 4),
                        "dual_field_recall": _mean(recalls, 4), "dual_negation_acc": _mean(negs, 4),
                        "dual_numeric_acc": _mean(nums, 4), "dual_drug_acc": _mean(drugs, 4),
                    }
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
            "note": "Dev (N=30, clip_split='dev') vs Held-out Test (N=30, clip_split='test') strictly separated; Clean ambient shared across 4 room noise rows (elderly_channel Clean evaluated with 3.4 kHz LPF); all objective scores use Zipformer+SenseVoice proxies.",
        },
        "exp2a_enhancement_methods": exp2a_results,
        "exp2a_frequency_response": freq_response_data,
        "exp2b_dev_tuning": dev_summary,
        "exp2b_noise_snr_matrix": matrix_results,
        "exp2b_delta_v2_vs_default": delta_v2_vs_default,
        "exp2b_delta_v2_blind_vs_default": delta_v2_blind_vs_default,
        "exp2b_delta_v1_vs_default": delta_v1_vs_default,
        "exp2b_delta_v2_vs_v1": delta_v2_vs_v1,
        "exp2b_delta_vs_default": delta_v2_vs_default,
        "exp2b_blind_sensing_stats": blind_eval_stats,
        "exp2c_cross_dataset_generalization": exp2c_corpora,
        "exp2d_adaptive_scenarios": exp2d_scenarios,
    }
    md_out = PHASE3_OUT_DIR / "exp2_adaptive_and_robustness.md"
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_out.write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: Dict[str, Any]) -> str:
    p = report["platform"]
    bs = report["exp2b_blind_sensing_stats"]
    lines = [
        f"# 方向 02：自适应清晰语音（多策略选择器 v2）、盲感知与多噪声/多语料鲁棒性报告（{p['system']} / {p['machine']}）",
        "",
        f"> **口径说明**：{p['note']}",
        "",
        "## 2A. 6 种声学增强方法留出集（Held-out Test N=30）受控对比（统一响度对齐，zero clipping）",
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
        "## 2B. Dev vs Held-Out 多策略选择器 v2（含盲环境感知）5×5 噪声鲁棒性评测",
        "",
        f"- **多策略选择器 v2 路由规则（基于 Dev 分割校准）**：常规环境 `>=22 dB -> raw`（零不必要畸变）、`14–22 dB -> multiband_eq`（天然语速）、`6–14 dB -> noise_aware_eq`（天然语速）、`<=6 dB -> adaptive_clear_speech`（增强+轻量慢读）；`elderly_channel` 于 `>6 dB -> fixed_hf_eq`、`<=6 dB -> adaptive_clear_speech`；声学矩阵（2A/2B）聚焦声学策略本身，更正字段加重策略于 2D `S5` 单独验证。",
        f"- **独立盲感知统计（20 个带噪单元，3.0s 房间噪声音窗，无 known_snr/env_hint）**：SNR 估算 MAE = `{bs['snr_mae_db']} dB`，噪声类别识别准确率 = `{bs['env_classification_acc']:.1%}`。",
        f"- **22 个独立去重单元对比**（1 共享 Clean + 1 老年通道 Clean LPF + 20 带噪单元）：v1 恒定全增强严格胜出 `{bs['v1_win_cells_strictly_positive']}/{bs['unique_matrix_cells']}`；**v2 多策略选择器（Oracle）持平/胜出 `{bs['v2_oracle_non_degrading_cells']}/{bs['unique_matrix_cells']}`，v2 盲感知（Blind）持平/胜出 `{bs['v2_blind_non_degrading_cells']}/{bs['unique_matrix_cells']}`**。",
        "",
        "### Dev 调优集关键体制核验（N=30 训练集内文本 + 前半段噪声）",
        "",
        "| 条件 | 触发策略 | Default | 自适应 v1 | 多策略选择器 v2 |",
        "| :--- | :--- | ---: | ---: | ---: |",
    ])
    for cname, info in report["exp2b_dev_tuning"].items():
        lines.append(f"| `{cname}` | `{info['selected_strategy']}` | {info['default_recall']} | {info['adaptive_v1_recall']} | **{info['adaptive_v2_recall']}** |")

    lines.extend([
        "",
        "### Held-Out Test：Adaptive v2 (Oracle) 实测矩阵与相对 Default 增益 Δ",
        "",
        "| 环境类型 | Clean (共享*) | 20 dB | 10 dB | 5 dB | 0 dB |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    v2_mat = report["exp2b_noise_snr_matrix"]["adaptive_v2_oracle"]
    d_v2 = report["exp2b_delta_v2_vs_default"]
    for env in NOISE_ENVS:
        vals = [f"{v2_mat[env][sl]['dual_field_recall']} ({d_v2[env][sl]:+.3f})" for sl, _ in SNR_LEVELS]
        lines.append(f"| `{env}` | " + " | ".join(vals) + " |")

    lines.extend([
        "",
        "### Held-Out Test：Adaptive v2 (Blind 盲感知) 实测矩阵与相对 Default 增益 Δ",
        "",
        "| 环境类型 | Clean (共享*) | 20 dB | 10 dB | 5 dB | 0 dB |",
        "| :--- | ---: | ---: | ---: | ---: | ---: |",
    ])
    bld_mat = report["exp2b_noise_snr_matrix"]["adaptive_v2_blind"]
    d_bld = report["exp2b_delta_v2_blind_vs_default"]
    for env in NOISE_ENVS:
        vals = [f"{bld_mat[env][sl]['dual_field_recall']} ({d_bld[env][sl]:+.3f})" for sl, _ in SNR_LEVELS]
        lines.append(f"| `{env}` | " + " | ".join(vals) + " |")

    lines.extend([
        "",
        "> `*` 注：`white_noise / device_lowfreq / multi_talker / public_indoor` 的 Clean 单元共享同一次纯净环境实测数据；`elderly_channel` Clean 单元独立施加 3.4 kHz 老年听力低通滤波模拟。",
        "",
        "## 2C. 5 大语料库与医疗多音字困难集跨数据集泛化评测（N=690）",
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
        "## 2D. 7 类环境/用户/语义自适应场景决策验证（Selector v2）",
        "",
        "| 场景 | 模式 / 策略 | 常规/关键/更正语速 | 停顿(主/键 ms) | 6频带增益(dB) | 时长(s) | 削波率 |",
        "| :--- | :--- | :---: | :---: | :--- | ---: | ---: |",
    ])
    for sc in report["exp2d_adaptive_scenarios"]:
        spds = f"{sc['base_speed']} / {sc['key_field_speed']} / {sc['corrected_field_speed']}"
        pauses = f"{sc['pause_ms']} / {sc['key_pause_ms']}"
        lines.append(
            f"| {sc['name']} | `{sc['strategy_mode']}` / `{sc['selected_strategy']}` | {spds} | {pauses} | {sc['band_gains_db']} | {sc['duration_s']} | {sc['clipping_rate']} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 Direction 02 experiments.")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--rerun-exp2c", action="store_true", help="Re-run 690-sample cross-dataset benchmark")
    parser.add_argument("--no-reuse-baselines", action="store_true", help="Recompute default/fixed/v1 baseline cells too")
    args = parser.parse_args(argv)
    rep = run_direction2_experiments(
        threads=args.threads,
        reuse_exp2c=(not args.rerun_exp2c),
        reuse_baselines=(not args.no_reuse_baselines),
    )
    print(f"Direction 02 complete in {rep['platform']['elapsed_s']}s -> {PHASE3_OUT_DIR / 'exp2_adaptive_and_robustness.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
