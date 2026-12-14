"""Controlled ablation and equal-duration experiments for elderly clear speech (Matcha+Vocos)."""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy import signal
from scipy.io import wavfile

from e_module.benchmark_sets import MULTI_FIELD_CONFIRM_SAMPLES
from e_module.clear_speech import (
    measure_clarity_band_ratio_db,
    measure_inter_segment_pauses_ms,
    simulate_elderly_clinic_channel,
)
from e_module.config import DEFAULT_PAUSE_MS, DEFAULT_SHORT_PAUSE_MS, OUTPUTS_DIR, PROJECT_ROOT
from e_module.tts_backends import create_tts_engine
from e_module.tts_common import _save_normalized_int16_wav
from e_module.tts_frontend import normalize_text

CHANNELS: List[Tuple[str, Optional[float], Optional[float]]] = [
    ("clean", None, None),
    ("noise_18db", 18.0, 3400.0),
    ("noise_14db", 14.0, 3400.0),
    ("noise_10db", 10.0, 3400.0),
]


def _normalize_active_rms(wav: np.ndarray, target_rms: float = 0.15) -> np.ndarray:
    """Equalize active-speech RMS across speaking styles so playback loudness is controlled."""
    x = wav.astype(np.float32, copy=True)
    if x.size == 0:
        return x
    peak = float(np.max(np.abs(x)))
    if peak < 1e-5:
        return x
    active = x[np.abs(x) > 0.01 * peak]
    if active.size == 0:
        active = x
    rms = float(np.sqrt(np.mean(np.square(active.astype(np.float64))) + 1e-12))
    if rms > 1e-5:
        x = x * (target_rms / rms)
    new_peak = float(np.max(np.abs(x)))
    if new_peak > 0.92:
        x = x * (0.92 / new_peak)
    return x.astype(np.float32)


def _load_optional_zipformer(threads: int):
    a_pkg = PROJECT_ROOT / "a_module"
    if str(a_pkg) not in sys.path:
        sys.path.insert(0, str(a_pkg))
    try:
        from module_a.asr import DEFAULT_ASR_MODEL, Zipformer

        if not (DEFAULT_ASR_MODEL / "encoder.int8.onnx").is_file():
            return None
        return Zipformer(DEFAULT_ASR_MODEL, threads=threads)
    except Exception:
        return None


def _asr_transcribe(zipformer: Any, wav: np.ndarray, sr: int) -> str:
    if wav.size == 0:
        return ""
    if sr != 16000:
        from math import gcd

        g = gcd(int(sr), 16000)
        resampled = signal.resample_poly(wav.astype(np.float64), 16000 // g, int(sr) // g)
    else:
        resampled = wav.astype(np.float64)
    pcm16 = np.clip(np.round(resampled * 32767.0), -32768, 32767).astype(np.int16)
    stream = zipformer.stream()
    step = 1600
    for i in range(0, len(pcm16), step):
        stream.push(pcm16[i : i + step].tobytes())
    return stream.finish()


def _field_hit_rate(hyp_text: str, target_fields: List[str]) -> float:
    if not target_fields:
        return 1.0
    hyp_norm = normalize_text(hyp_text)[0] if hyp_text.strip() else ""
    hits = 0
    for tf in target_fields:
        tf_norm = normalize_text(tf)[0].rstrip(",.?! ")
        if tf in hyp_text or (tf_norm and tf_norm in hyp_norm):
            hits += 1
    return hits / len(target_fields)


def _evaluate_wav(
    wav_path: Path,
    target_fields: List[str],
    zipformer: Any,
    seed: int,
) -> Dict[str, Any]:
    sr, pcm = wavfile.read(str(wav_path))
    wav = pcm.astype(np.float32) / 32768.0
    dur_s = round(float(len(wav) / sr), 4)
    clarity_db = measure_clarity_band_ratio_db(wav, sr=sr)
    pauses = measure_inter_segment_pauses_ms(wav, sr=sr, min_pause_ms=120.0)
    channel_recall: Dict[str, Optional[float]] = {}
    for ch_name, snr_db, lpf_hz in CHANNELS:
        if zipformer is None:
            channel_recall[ch_name] = None
            continue
        if snr_db is None:
            test_wav = wav
        else:
            test_wav = simulate_elderly_clinic_channel(wav, sr=sr, snr_db=snr_db, lpf_hz=float(lpf_hz), seed=seed)
        hyp = _asr_transcribe(zipformer, test_wav, sr)
        channel_recall[ch_name] = round(_field_hit_rate(hyp, target_fields), 4)

    return {
        "duration_s": dur_s,
        "clarity_band_db": clarity_db,
        "pause_count": len(pauses),
        "pause_total_ms": round(float(sum(pauses)), 1),
        "channel_recall": channel_recall,
    }


def _aggregate_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    durs = [r["duration_s"] for r in records]
    clarities = [r["clarity_band_db"] for r in records]
    p_cnts = [r["pause_count"] for r in records]
    p_tots = [r["pause_total_ms"] for r in records]
    recalls: Dict[str, Optional[float]] = {}
    for ch_name, _, _ in CHANNELS:
        vals = [r["channel_recall"][ch_name] for r in records if r["channel_recall"][ch_name] is not None]
        recalls[ch_name] = round(float(np.mean(vals)), 4) if vals else None
    return {
        "sample_count": len(records),
        "failure_count": sum(1 for r in records if r.get("error")),
        "mean_duration_s": round(float(np.mean(durs)), 3),
        "mean_clarity_band_db": round(float(np.mean(clarities)), 3),
        "mean_pause_count": round(float(np.mean(p_cnts)), 3),
        "mean_pause_total_ms": round(float(np.mean(p_tots)), 1),
        "zipformer_proxy_recall": recalls,
    }


def _synth_and_align(
    engine: Any,
    sp: Any,
    out_wav: Path,
    kwargs: Dict[str, Any],
) -> Tuple[float, Path]:
    res = engine.synthesize(
        sp.text,
        out_wav,
        mode="tn_psp_ec",
        action=sp.action,
        cacheable=False,
        use_cache=False,
        speech_hints=sp.speech_hints,
        **kwargs,
    )
    sr, pcm = wavfile.read(str(out_wav))
    wav_aligned = _normalize_active_rms(pcm.astype(np.float32) / 32768.0, target_rms=0.15)
    _save_normalized_int16_wav(wav_aligned, out_wav, sr=sr, preserve_level=True)
    return float(len(wav_aligned) / sr), out_wav


def run_ablation_and_equal_duration(threads: int = 2) -> Dict[str, Any]:
    arch = platform.machine().lower()
    wav_root = OUTPUTS_DIR / f"ablation_wavs_{arch}"
    wav_root.mkdir(parents=True, exist_ok=True)

    engine = create_tts_engine(backend="matcha_vocos", num_threads=threads, cache_dir=wav_root / "_cache")
    engine.warmup()
    zipformer = _load_optional_zipformer(threads)

    ablation_specs: List[Tuple[str, str, Dict[str, Any]]] = [
        (
            "default",
            "默认播报",
            {"speaking_style": "default", "use_hint_segmentation": False, "trim_silence": False, "apply_eq": False},
        ),
        (
            "slow_uniform",
            "整句放慢 (0.82)",
            {
                "speaking_style": "slow_uniform",
                "use_hint_segmentation": False,
                "override_speed": 0.82,
                "trim_silence": False,
                "apply_eq": False,
            },
        ),
        (
            "only_local_slow",
            "仅关键字段局部降速",
            {
                "speaking_style": "default",
                "use_hint_segmentation": True,
                "override_key_speed": 0.78,
                "override_non_key_speed": 1.0,
                "pause_ms": 0,
                "short_pause_ms": 0,
                "key_pause_ms": 0,
                "trim_silence": True,
                "apply_eq": False,
            },
        ),
        (
            "only_semantic_pause",
            "仅语义停顿调整",
            {
                "speaking_style": "default",
                "use_hint_segmentation": True,
                "override_speed": 1.0,
                "pause_ms": DEFAULT_PAUSE_MS,
                "short_pause_ms": DEFAULT_SHORT_PAUSE_MS,
                "key_pause_ms": 200,
                "trim_silence": True,
                "apply_eq": False,
            },
        ),
        (
            "only_clarity_eq",
            "仅高频清晰度增强",
            {
                "speaking_style": "default",
                "use_hint_segmentation": False,
                "override_speed": 1.0,
                "trim_silence": False,
                "apply_eq": True,
                "clarity_eq_gain_db": 2.8,
            },
        ),
        (
            "field_protected_full",
            "完整字段保护方案",
            {
                "speaking_style": "field_protected",
                "use_hint_segmentation": True,
                "pause_ms": DEFAULT_PAUSE_MS,
                "short_pause_ms": DEFAULT_SHORT_PAUSE_MS,
                "key_pause_ms": 200,
                "trim_silence": True,
                "apply_eq": True,
                "clarity_eq_gain_db": 2.8,
            },
        ),
        (
            "full_minus_local_slow",
            "完整方案去局部降速",
            {
                "speaking_style": "field_protected",
                "use_hint_segmentation": True,
                "override_speed": 1.0,
                "pause_ms": DEFAULT_PAUSE_MS,
                "short_pause_ms": DEFAULT_SHORT_PAUSE_MS,
                "key_pause_ms": 200,
                "trim_silence": True,
                "apply_eq": True,
                "clarity_eq_gain_db": 2.8,
            },
        ),
        (
            "full_minus_pause",
            "完整方案去停顿调整",
            {
                "speaking_style": "field_protected",
                "use_hint_segmentation": True,
                "pause_ms": 0,
                "short_pause_ms": 0,
                "key_pause_ms": 0,
                "trim_silence": True,
                "apply_eq": True,
                "clarity_eq_gain_db": 2.8,
            },
        ),
        (
            "full_minus_eq",
            "完整方案去高频增强",
            {
                "speaking_style": "field_protected",
                "use_hint_segmentation": True,
                "pause_ms": DEFAULT_PAUSE_MS,
                "short_pause_ms": DEFAULT_SHORT_PAUSE_MS,
                "key_pause_ms": 200,
                "trim_silence": True,
                "apply_eq": False,
            },
        ),
    ]

    t0 = time.perf_counter()
    ablation_results: Dict[str, Any] = {}
    fp_durations: Dict[str, float] = {}

    for variant_id, label, kwargs in ablation_specs:
        records: List[Dict[str, Any]] = []
        v_dir = wav_root / variant_id
        v_dir.mkdir(parents=True, exist_ok=True)
        for idx, sp in enumerate(MULTI_FIELD_CONFIRM_SAMPLES):
            out_wav = v_dir / f"{sp.sample_id}.wav"
            dur_s, _ = _synth_and_align(engine, sp, out_wav, kwargs)
            if variant_id == "field_protected_full":
                fp_durations[sp.sample_id] = dur_s
            ev = _evaluate_wav(out_wav, sp.target_fields, zipformer, seed=1234 + idx)
            ev["sample_id"] = sp.sample_id
            records.append(ev)
        summary = _aggregate_records(records)
        summary["label"] = label
        summary["records"] = records
        ablation_results[variant_id] = summary
        print(
            f"[ablation] {variant_id:24s} dur={summary['mean_duration_s']}s "
            f"clarity={summary['mean_clarity_band_db']}dB "
            f"noise14={summary['zipformer_proxy_recall'].get('noise_14db')}",
            flush=True,
        )

    # Experiment B: Equal-duration binary search calibration for slow_uniform_matched
    matched_dir = wav_root / "slow_uniform_matched"
    matched_dir.mkdir(parents=True, exist_ok=True)
    matched_records: List[Dict[str, Any]] = []
    calibration_log: List[Dict[str, Any]] = []

    for idx, sp in enumerate(MULTI_FIELD_CONFIRM_SAMPLES):
        target_dur = fp_durations[sp.sample_id]
        lo, hi = 0.50, 1.00
        best_speed = 0.82
        best_diff = float("inf")
        best_dur = 0.0
        probe_wav = matched_dir / f"{sp.sample_id}_probe.wav"
        final_wav = matched_dir / f"{sp.sample_id}.wav"

        for _step in range(7):
            mid = round((lo + hi) / 2.0, 4)
            dur_mid, _ = _synth_and_align(
                engine,
                sp,
                probe_wav,
                {
                    "speaking_style": "slow_uniform",
                    "use_hint_segmentation": False,
                    "override_speed": mid,
                    "trim_silence": False,
                    "apply_eq": False,
                },
            )
            diff = abs(dur_mid - target_dur)
            if diff < best_diff:
                best_diff = diff
                best_speed = mid
                best_dur = dur_mid
            if dur_mid > target_dur:
                lo = mid
            else:
                hi = mid

        if probe_wav.exists():
            probe_wav.unlink()
        dur_final, _ = _synth_and_align(
            engine,
            sp,
            final_wav,
            {
                "speaking_style": "slow_uniform",
                "use_hint_segmentation": False,
                "override_speed": best_speed,
                "trim_silence": False,
                "apply_eq": False,
            },
        )
        ev = _evaluate_wav(final_wav, sp.target_fields, zipformer, seed=1234 + idx)
        ev["sample_id"] = sp.sample_id
        ev["calibrated_speed"] = best_speed
        ev["target_duration_s"] = target_dur
        ev["duration_diff_s"] = round(dur_final - target_dur, 4)
        matched_records.append(ev)
        calibration_log.append(
            {
                "sample_id": sp.sample_id,
                "target_fp_duration_s": target_dur,
                "matched_duration_s": dur_final,
                "duration_diff_s": round(dur_final - target_dur, 4),
                "calibrated_speed": best_speed,
            }
        )

    matched_summary = _aggregate_records(matched_records)
    matched_summary["label"] = "等时长整句放慢"
    matched_summary["mean_abs_duration_diff_s"] = round(
        float(np.mean([abs(c["duration_diff_s"]) for c in calibration_log])), 4
    )
    matched_summary["records"] = matched_records

    equal_dur_keys = ("default", "slow_uniform", "slow_uniform_matched", "full_minus_eq", "field_protected_full")
    equal_duration_comparison = {}
    for k in equal_dur_keys:
        src = matched_summary if k == "slow_uniform_matched" else ablation_results[k]
        equal_duration_comparison[k] = {
            "label": src["label"],
            "mean_duration_s": src["mean_duration_s"],
            "mean_clarity_band_db": src["mean_clarity_band_db"],
            "mean_pause_count": src["mean_pause_count"],
            "mean_pause_total_ms": src["mean_pause_total_ms"],
            "zipformer_proxy_recall": src["zipformer_proxy_recall"],
        }

    elapsed_s = round(time.perf_counter() - t0, 2)
    report = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": arch,
            "threads": threads,
            "backend": "matcha_vocos",
            "dataset": "multi_field_confirm",
            "sample_count": len(MULTI_FIELD_CONFIRM_SAMPLES),
            "loudness_normalization": "active_rms_0.15",
            "elapsed_s": elapsed_s,
            "note": "Local Mac controlled experiment using objective acoustics and Zipformer ASR proxy (not human listening).",
        },
        "ablation": ablation_results,
        "equal_duration": {
            "calibration": calibration_log,
            "mean_abs_duration_diff_s": matched_summary["mean_abs_duration_diff_s"],
            "comparison": equal_duration_comparison,
            "slow_uniform_matched_detail": matched_summary,
        },
    }

    json_path = OUTPUTS_DIR / f"exp_ablation_equal_duration_{arch}.json"
    md_path = OUTPUTS_DIR / f"exp_ablation_equal_duration_{arch}.md"
    json_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: Dict[str, Any]) -> str:
    p = report["platform"]
    lines = [
        f"# E 模块适老播报消融与等时长受控实验（{p['system']} / {p['machine']}，threads={p['threads']}）",
        "",
        f"> 实验配置：固定 `{p['backend']}`、关闭缓存、`N={p['sample_count']}` 条多字段确认句、统一语音段 RMS 响度对齐；"
        "字段召回为 Zipformer 客观代理指标，不替代真人盲听。",
        "",
        "## 1. 组件消融实验（6 组递增 + 3 组去一消融）",
        "",
        "| 实验组 | 平均时长 (s) | 清晰频段能量比 (dB) | 停顿数 / 总停顿 (ms) | 安静召回 | 18 dB 噪声 | 14 dB 噪声 | 10 dB 噪声 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for vid, info in report["ablation"].items():
        rec = info["zipformer_proxy_recall"]
        lines.append(
            f"| {info['label']} (`{vid}`) | {info['mean_duration_s']:.3f} | {info['mean_clarity_band_db']:.3f} | "
            f"{info['mean_pause_count']:.2f} / {info['mean_pause_total_ms']:.1f} | "
            f"{rec.get('clean')} | {rec.get('noise_18db')} | {rec.get('noise_14db')} | {rec.get('noise_10db')} |"
        )

    ed = report["equal_duration"]
    lines.extend(
        [
            "",
            f"## 2. 等时长受控对照实验（平均绝对时长差 `|ΔT| = {ed['mean_abs_duration_diff_s']:.4f} s`）",
            "",
            "| 对比组 | 平均时长 (s) | 清晰频段能量比 (dB) | 安静召回 | 18 dB 噪声 | 14 dB 噪声 | 10 dB 噪声 |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for k, info in ed["comparison"].items():
        rec = info["zipformer_proxy_recall"]
        lines.append(
            f"| {info['label']} (`{k}`) | {info['mean_duration_s']:.3f} | {info['mean_clarity_band_db']:.3f} | "
            f"{rec.get('clean')} | {rec.get('noise_18db')} | {rec.get('noise_14db')} | {rec.get('noise_10db')} |"
        )

    lines.extend(["", f"对应原始 JSON 数据：`exp_ablation_equal_duration_{p['machine']}.json`", ""])
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Clear Speech ablation and equal-duration controlled experiments.")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    rep = run_ablation_and_equal_duration(threads=args.threads)
    arch = rep["platform"]["machine"]
    print(f"Done in {rep['platform']['elapsed_s']}s -> {OUTPUTS_DIR / f'exp_ablation_equal_duration_{arch}.md'}")
    print(f"Equal-duration |ΔT| mean = {rep['equal_duration']['mean_abs_duration_diff_s']} s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
