"""Phase 3 controlled multi-backend, pipelined TTFA, and speaking-style benchmark suite."""

from __future__ import annotations

import argparse
import gc
import json
import os
import platform
import resource
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy import signal
from scipy.io import wavfile

from e_module.audio_player import MockAudioPlayer
from e_module.benchmark_sets import ALL_DATASETS, LONG_FAQ_SAMPLES, MULTI_FIELD_CONFIRM_SAMPLES
from e_module.clear_speech import (
    measure_clarity_band_ratio_db,
    measure_inter_segment_pauses_ms,
    simulate_elderly_clinic_channel,
)
from e_module.config import OUTPUTS_DIR, PROJECT_ROOT
from e_module.tts_backends import create_tts_engine
from e_module.tts_frontend import normalize_text

PHASE1_REPORT_PATH = OUTPUTS_DIR / "exp2_4_objective_report.json"


def _read_current_rss_mb() -> float:
    try:
        proc_status = Path("/proc/self/status")
        if proc_status.is_file():
            for line in proc_status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmRSS:"):
                    kb = float(line.split()[1])
                    return round(kb / 1024.0, 2)
    except Exception:
        pass
    try:
        import psutil  # type: ignore

        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    if platform.system().lower() == "darwin":
        try:
            out = subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())], text=True).strip()
            return round(float(out) / 1024.0, 2)
        except Exception:
            pass
    return _peak_rss_mb()


def _current_rss_mb() -> float:
    return _read_current_rss_mb()


def _peak_rss_mb() -> float:
    try:
        proc_status = Path("/proc/self/status")
        if proc_status.is_file():
            for line in proc_status.read_text(encoding="utf-8").splitlines():
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return round(kb / 1024.0, 2)
    except Exception:
        pass
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    if platform.system().lower() == "darwin":
        return round(rss / (1024.0 * 1024.0), 2)
    return round(rss / 1024.0, 2)


def _measure_standalone_memory(backend_name: str, threads: int) -> Dict[str, Any]:
    """Measure isolated single-backend RSS stages in a fresh subprocess without torch contamination."""
    code = r"""
import json, os, platform, resource, subprocess, sys, tempfile
from pathlib import Path

def cur_rss():
    ps = Path('/proc/self/status')
    if ps.is_file():
        for ln in ps.read_text(encoding='utf-8').splitlines():
            if ln.startswith('VmRSS:'):
                return round(float(ln.split()[1]) / 1024.0, 2)
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    if platform.system().lower() == 'darwin':
        out = subprocess.check_output(['ps', '-o', 'rss=', '-p', str(os.getpid())], text=True).strip()
        return round(float(out) / 1024.0, 2)
    return peak_rss()

def peak_rss():
    ps = Path('/proc/self/status')
    if ps.is_file():
        for ln in ps.read_text(encoding='utf-8').splitlines():
            if ln.startswith('VmHWM:'):
                return round(float(ln.split()[1]) / 1024.0, 2)
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024.0 * 1024.0), 2) if platform.system().lower() == 'darwin' else round(r / 1024.0, 2)

backend = sys.argv[1]
threads = int(sys.argv[2])
idle_rss = cur_rss()

if backend == 'tacotron2':
    import torch
    torch.set_num_threads(threads)

from e_module.benchmark_sets import MULTI_FIELD_CONFIRM_SAMPLES
from e_module.tts_backends import create_tts_engine

with tempfile.TemporaryDirectory() as tmp:
    tmp_dir = Path(tmp)
    eng = create_tts_engine(backend=backend, num_threads=threads, cache_dir=tmp_dir / 'cache')
    loaded_rss = cur_rss()
    eng.warmup()
    warmup_rss = cur_rss()
    sp = MULTI_FIELD_CONFIRM_SAMPLES[0]
    eng.synthesize(
        sp.text,
        tmp_dir / 'mem_probe.wav',
        mode='tn_psp_ec',
        action=sp.action,
        use_cache=False,
        cacheable=False,
        clear_speech=True,
        trim_silence=True,
        speech_hints=sp.speech_hints,
        speaking_style='field_protected',
    )
    after_synth_rss = cur_rss()
    peak = peak_rss()

print(json.dumps({
    'backend': backend,
    'threads': threads,
    'idle_rss_mb': idle_rss,
    'loaded_rss_mb': loaded_rss,
    'warmup_rss_mb': warmup_rss,
    'after_synth_rss_mb': after_synth_rss,
    'peak_rss_mb': peak,
    'torch_imported': ('torch' in sys.modules),
}))
"""
    try:
        res = subprocess.run(
            [sys.executable, "-c", code, backend_name, str(threads)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=180,
            check=True,
        )
        last_line = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()][-1]
        return json.loads(last_line)
    except Exception as exc:
        return {
            "backend": backend_name,
            "threads": threads,
            "idle_rss_mb": None,
            "loaded_rss_mb": None,
            "warmup_rss_mb": None,
            "after_synth_rss_mb": None,
            "peak_rss_mb": None,
            "torch_imported": None,
            "error": str(exc),
        }


def _pct(vals: List[float], q: float) -> Optional[float]:
    if not vals:
        return None
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 2)


def _mean(vals: List[float]) -> Optional[float]:
    if not vals:
        return None
    return round(float(np.mean(np.asarray(vals, dtype=np.float64))), 3)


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


def _asr_transcribe_wav(zipformer: Any, wav: np.ndarray, sr: int) -> str:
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
    step = 1600  # 100 ms chunks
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


def benchmark_backends(
    backends: List[str],
    threads: int = 2,
    include_pipelined: bool = True,
    include_asr_proxy: bool = True,
) -> Dict[str, Any]:
    arch = platform.machine().lower()
    bench_dir = OUTPUTS_DIR / "benchmark_wavs" / f"phase3_{arch}"
    bench_dir.mkdir(parents=True, exist_ok=True)

    zipformer = _load_optional_zipformer(threads) if include_asr_proxy else None
    backend_reports: Dict[str, Any] = {}

    for b_name in backends:
        print(f"[benchmark_phase3] Starting backend={b_name} threads={threads}", flush=True)
        if b_name == "tacotron2":
            import torch

            torch.set_num_threads(threads)
        standalone_memory = _measure_standalone_memory(b_name, threads)
        standalone_peak_rss_mb = standalone_memory.get("peak_rss_mb")
        rss_before = _current_rss_mb()
        engine = create_tts_engine(backend=b_name, num_threads=threads, cache_dir=bench_dir / f"cache_{b_name}")
        warmup_ms = engine.warmup()
        rss_after = _current_rss_mb()
        print(
            f"[benchmark_phase3] Loaded {b_name}: cold={getattr(engine, 'cold_load_ms', None)}ms "
            f"warm={warmup_ms}ms peak_rss={standalone_peak_rss_mb}MB",
            flush=True,
        )

        ds_results: Dict[str, Any] = {}
        cached_fp_samples: Dict[str, Dict[str, Any]] = {}
        for ds_name, samples in ALL_DATASETS.items():
            total_times: List[float] = []
            rtfs: List[float] = []
            durs: List[float] = []
            clarity_dbs: List[float] = []
            failures = 0
            per_sample: List[Dict[str, Any]] = []

            for sp in samples:
                wav_path = bench_dir / b_name / ds_name / f"{sp.sample_id}.wav"
                try:
                    res = engine.synthesize(
                        sp.text,
                        wav_path,
                        mode="tn_psp_ec",
                        action=sp.action,
                        use_cache=False,
                        cacheable=False,
                        clear_speech=True,
                        trim_silence=True,
                        speech_hints=sp.speech_hints,
                        speaking_style="field_protected",
                    )
                    total_times.append(res.total_ms)
                    rtfs.append(res.rtf)
                    durs.append(res.audio_duration_s)
                    clarity_dbs.append(res.clarity_band_db)
                    per_sample.append(
                        {
                            "sample_id": sp.sample_id,
                            "total_ms": res.total_ms,
                            "audio_duration_s": res.audio_duration_s,
                            "rtf": res.rtf,
                            "clarity_band_db": res.clarity_band_db,
                            "hit_max_steps": res.hit_max_steps,
                        }
                    )
                    cached_fp_samples[sp.sample_id] = {
                        "wav_path": wav_path,
                        "total_ms": res.total_ms,
                        "audio_duration_s": res.audio_duration_s,
                        "clarity_band_db": res.clarity_band_db,
                    }
                except Exception as exc:
                    failures += 1
                    per_sample.append({"sample_id": sp.sample_id, "error": str(exc)})

            ds_results[ds_name] = {
                "sample_count": len(samples),
                "failure_count": failures,
                "total_ms_p50": _pct(total_times, 50),
                "total_ms_p90": _pct(total_times, 90),
                "rtf_p50": _pct(rtfs, 50),
                "rtf_p90": _pct(rtfs, 90),
                "mean_duration_s": _mean(durs),
                "mean_clarity_band_db": _mean(clarity_dbs),
                "records": per_sample,
            }
            print(
                f"[benchmark_phase3]   {b_name} dataset={ds_name}: N={len(samples)} fail={failures} "
                f"P50={ds_results[ds_name]['total_ms_p50']}ms RTF={ds_results[ds_name]['rtf_p50']}",
                flush=True,
            )

        # Cache hit test (cold vs warm cache on fixed prompt)
        cache_prompt = "请问您想约哪天？"
        cache_cold = engine.synthesize(
            cache_prompt,
            bench_dir / b_name / "cache_cold.wav",
            mode="tn_psp_ec",
            action="ask_slot",
            cacheable=True,
            use_cache=True,
            speaking_style="field_protected",
        )
        cache_warm = engine.synthesize(
            cache_prompt,
            bench_dir / b_name / "cache_warm.wav",
            mode="tn_psp_ec",
            action="ask_slot",
            cacheable=True,
            use_cache=True,
            speaking_style="field_protected",
        )

        # Whole-sentence vs Chunk-pipelined on multi_field_confirm + long_faq
        pipelined_cmp: Dict[str, Any] = {}
        if include_pipelined:
            pipe_samples = MULTI_FIELD_CONFIRM_SAMPLES + LONG_FAQ_SAMPLES
            whole_first_ready: List[float] = []
            pipe_first_ready: List[float] = []
            pipe_planned_pauses: List[float] = []
            pipe_extra_waits: List[float] = []
            pipe_underruns = 0
            pipe_records: List[Dict[str, Any]] = []

            for sp in pipe_samples:
                cached_fp = cached_fp_samples.get(sp.sample_id)
                if cached_fp is not None:
                    whole_ready_ms = float(cached_fp["total_ms"])
                else:
                    w_res = engine.synthesize(
                        sp.text,
                        bench_dir / b_name / "whole_vs_pipe" / f"{sp.sample_id}_whole.wav",
                        mode="tn_psp_ec",
                        action=sp.action,
                        cacheable=False,
                        use_cache=False,
                        clear_speech=True,
                        trim_silence=True,
                        speech_hints=sp.speech_hints,
                        speaking_style="field_protected",
                    )
                    whole_ready_ms = w_res.total_ms
                whole_first_ready.append(whole_ready_ms)

                player = MockAudioPlayer(speed_factor=1.0)
                p_res = engine.synthesize_and_play_pipelined(
                    sp.text,
                    bench_dir / b_name / "whole_vs_pipe",
                    stem=f"{sp.sample_id}_pipe",
                    player=player,
                    mode="tn_psp_ec",
                    action=sp.action,
                    cacheable=False,
                    use_cache=False,
                    clear_speech=True,
                    trim_silence=True,
                    speech_hints=sp.speech_hints,
                    speaking_style="field_protected",
                )
                pipe_first_ready.append(p_res.ttfa_ms)
                pipe_planned_pauses.append(p_res.planned_pause_total_ms)
                pipe_extra_waits.append(p_res.extra_wait_gap_ms)
                pipe_underruns += p_res.underrun_count
                pipe_records.append(
                    {
                        "sample_id": sp.sample_id,
                        "dataset": sp.dataset,
                        "whole_ready_ms": whole_ready_ms,
                        "pipelined_first_ready_ms": p_res.ttfa_ms,
                        "segment_count": p_res.segment_count,
                        "planned_pause_total_ms": p_res.planned_pause_total_ms,
                        "extra_wait_gap_ms": p_res.extra_wait_gap_ms,
                        "underrun_count": p_res.underrun_count,
                    }
                )
            print(
                f"[benchmark_phase3]   {b_name} pipelined N={len(pipe_samples)}: "
                f"whole_p50={_pct(whole_first_ready, 50)}ms pipe_p50={_pct(pipe_first_ready, 50)}ms underrun={pipe_underruns}",
                flush=True,
            )

            pipelined_cmp = {
                "sample_count": len(pipe_samples),
                "whole_first_ready_ms_p50": _pct(whole_first_ready, 50),
                "whole_first_ready_ms_p90": _pct(whole_first_ready, 90),
                "pipelined_first_ready_ms_p50": _pct(pipe_first_ready, 50),
                "pipelined_first_ready_ms_p90": _pct(pipe_first_ready, 90),
                "mean_planned_pause_ms": _mean(pipe_planned_pauses),
                "mean_extra_wait_gap_ms": _mean(pipe_extra_waits),
                "total_underrun_count": pipe_underruns,
                "records": pipe_records,
            }

        # Three speaking styles comparison on multi_field_confirm
        style_cmp: Dict[str, Any] = {}
        for style in ("default", "slow_uniform", "field_protected"):
            durs_s: List[float] = []
            clarity_s: List[float] = []
            pause_counts: List[float] = []
            clean_hits: List[float] = []
            noisy_hits: List[float] = []
            for sp in MULTI_FIELD_CONFIRM_SAMPLES:
                cached_fp = cached_fp_samples.get(sp.sample_id) if style == "field_protected" else None
                if cached_fp is not None and Path(cached_fp["wav_path"]).is_file():
                    out_w = Path(cached_fp["wav_path"])
                    durs_s.append(float(cached_fp["audio_duration_s"]))
                    clarity_s.append(float(cached_fp["clarity_band_db"]))
                else:
                    out_w = bench_dir / b_name / "styles" / style / f"{sp.sample_id}.wav"
                    s_res = engine.synthesize(
                        sp.text,
                        out_w,
                        mode="tn_psp_ec",
                        action=sp.action,
                        cacheable=False,
                        use_cache=False,
                        clear_speech=(style == "field_protected"),
                        trim_silence=(style == "field_protected"),
                        speech_hints=sp.speech_hints,
                        speaking_style=style,
                    )
                    durs_s.append(s_res.audio_duration_s)
                    clarity_s.append(s_res.clarity_band_db)
                sr_w, pcm_w = wavfile.read(str(out_w))
                w_float = pcm_w.astype(np.float32) / 32768.0
                pauses = measure_inter_segment_pauses_ms(w_float, sr=sr_w, min_pause_ms=120.0)
                pause_counts.append(float(len(pauses)))
                if zipformer is not None:
                    hyp_clean = _asr_transcribe_wav(zipformer, w_float, sr_w)
                    clean_hits.append(_field_hit_rate(hyp_clean, sp.target_fields))
                    w_noisy = simulate_elderly_clinic_channel(w_float, sr=sr_w, snr_db=14.0, lpf_hz=3400.0)
                    hyp_noisy = _asr_transcribe_wav(zipformer, w_noisy, sr_w)
                    noisy_hits.append(_field_hit_rate(hyp_noisy, sp.target_fields))

            style_cmp[style] = {
                "sample_count": len(MULTI_FIELD_CONFIRM_SAMPLES),
                "mean_duration_s": _mean(durs_s),
                "mean_clarity_band_db": _mean(clarity_s),
                "mean_internal_pause_count": _mean(pause_counts),
                "zipformer_proxy_clean_field_recall": _mean(clean_hits) if clean_hits else None,
                "zipformer_proxy_elderly_noise_field_recall": _mean(noisy_hits) if noisy_hits else None,
                "proxy_note": "Objective Zipformer ASR proxy under clean and 14dB SNR + 3.4kHz LPF; separate from human listening tests",
            }
            print(
                f"[benchmark_phase3]   {b_name} style={style}: dur={style_cmp[style]['mean_duration_s']}s "
                f"clarity={style_cmp[style]['mean_clarity_band_db']}dB",
                flush=True,
            )

        backend_reports[b_name] = {
            "backend": b_name,
            "sample_rate": int(getattr(engine, "sample_rate", 22050)),
            "model_size_mb": float(getattr(engine, "model_size_mb", 0.0)),
            "quantize_mode": getattr(engine, "quantize_mode", "unknown"),
            "vocoder_mode": getattr(engine, "vocoder_mode", "unknown"),
            "sid": getattr(engine, "sid", 0),
            "training_source": getattr(
                engine,
                "training_source",
                "DataBaker zh-CN (Tacotron2 course checkpoint)",
            ),
            "threads": threads,
            "cold_load_ms": getattr(engine, "cold_load_ms", None),
            "warmup_ms": warmup_ms,
            "standalone_memory": standalone_memory,
            "standalone_peak_rss_mb": standalone_peak_rss_mb,
            "rss_before_mb": rss_before,
            "rss_after_mb": rss_after,
            "rss_delta_mb": round(max(0.0, rss_after - rss_before), 2),
            "cache_cold_ms": cache_cold.total_ms,
            "cache_warm_ms": cache_warm.total_ms,
            "datasets": ds_results,
            "whole_vs_pipelined": pipelined_cmp,
            "speaking_styles": style_cmp,
        }

        del engine
        gc.collect()

    phase1_biaobei = None
    if PHASE1_REPORT_PATH.is_file():
        p1 = json.loads(PHASE1_REPORT_PATH.read_text(encoding="utf-8"))
        phase1_biaobei = p1.get("exp2a_biaobei_mcd")

    full_report = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "threads": threads,
            "peak_process_rss_mb": _peak_rss_mb(),
        },
        "phase1_biaobei_reference": phase1_biaobei,
        "backends": backend_reports,
    }

    json_out = OUTPUTS_DIR / f"phase3_backend_benchmark_{arch}.json"
    md_out = OUTPUTS_DIR / f"phase3_matrix_{arch}.md"
    json_out.write_text(json.dumps(full_report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_out.write_text(_render_matrix_markdown(full_report), encoding="utf-8")
    return full_report


def _fmt_ds_cell(ds_info: Dict[str, Any]) -> str:
    if not ds_info:
        return "待跑"
    return (
        f"N={ds_info['sample_count']} (fail={ds_info['failure_count']}), "
        f"P50={ds_info['total_ms_p50']} ms / P90={ds_info['total_ms_p90']} ms, "
        f"RTF={ds_info['rtf_p50']}"
    )


def _render_matrix_markdown(report: Dict[str, Any]) -> str:
    plat = report["platform"]
    arch = plat["machine"]
    lines = [
        f"# E 模块第三阶段数据集 × 方法实测矩阵（{plat['system']} / {arch}，threads={plat['threads']}）",
        "",
        f"> 注：所有组内新测样本均为固定文本、关闭缓存（`use_cache=False`）、同线程数（`threads={plat['threads']}`）下的实测数据；标贝（Biaobei）栏沿用第一阶段 99 句真值 DTW-MCD 口径。",
        "",
        "## 1. 数据集 × 合成后端主矩阵",
        "",
        "| 方法 / 后端 | 标贝已有样本 (99 句) | 本组短补问 (N=6) | 本组多字段确认 (N=8) | 本组长 FAQ (N=5) | AISHELL-3 公开句 (N=10) |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
    ]

    p1 = report.get("phase1_biaobei_reference") or {}
    cfg_map = p1.get("configs") or {}
    taco_biaobei = cfg_map.get("int8_lstm_converted_fastgl25") or {}
    taco_b_str = (
        f"MCD={taco_biaobei.get('mcd_mean_db')} dB, "
        f"P50={taco_biaobei.get('synth_ms_median')} ms, "
        f"Size={taco_biaobei.get('model_size_mb')} MB"
        if taco_biaobei
        else "见第一阶段报告"
    )

    for b_name, info in report["backends"].items():
        dss = info["datasets"]
        if b_name == "tacotron2":
            b_cell = taco_b_str
            a_note = _fmt_ds_cell(dss.get("aishell3_public", {}))
        elif b_name == "matcha_vocos":
            b_cell = "同 Baker 训练集来源（可做同文本对照，不跨源报真值 MCD）"
            a_note = _fmt_ds_cell(dss.get("aishell3_public", {}))
        else:
            b_cell = "跨训练集（AISHELL-3 训练）"
            a_note = _fmt_ds_cell(dss.get("aishell3_public", {})) + "（注：模型训练源自 AISHELL-3）"

        rss_str = (
            f"PeakRSS={info['standalone_peak_rss_mb']} MB"
            if info.get("standalone_peak_rss_mb") is not None
            else f"ΔRSS={info['rss_delta_mb']} MB"
        )
        label = f"{b_name} ({info['sample_rate']} Hz, {info['model_size_mb']} MB, {rss_str})"
        lines.append(
            f"| {label} | {b_cell} | {_fmt_ds_cell(dss.get('short_followup', {}))} | "
            f"{_fmt_ds_cell(dss.get('multi_field_confirm', {}))} | {_fmt_ds_cell(dss.get('long_faq', {}))} | {a_note} |"
        )

    lines.extend(
        [
            "",
            "## 2. 整句合成 vs 分段流水线首段先播对照（多字段确认 + 长 FAQ，N=13）",
            "",
            "| 后端 | 整句首播就绪 P50/P90 (ms) | 分段首播就绪 P50/P90 (ms) | 计划内语义停顿均值 (ms) | 额外等待空档均值 (ms) | 欠载次数 |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for b_name, info in report["backends"].items():
        wp = info.get("whole_vs_pipelined") or {}
        if wp:
            lines.append(
                f"| {b_name} | {wp['whole_first_ready_ms_p50']} / {wp['whole_first_ready_ms_p90']} | "
                f"{wp['pipelined_first_ready_ms_p50']} / {wp['pipelined_first_ready_ms_p90']} | "
                f"{wp['mean_planned_pause_ms']} | {wp['mean_extra_wait_gap_ms']} | {wp['total_underrun_count']} |"
            )

    lines.extend(
        [
            "",
            "## 3. 三种适老播报风格对照（多字段确认 N=8，客观声学 + Zipformer ASR 代理，非真人试听）",
            "",
            "| 后端 | 播报风格 | 均值时长 (s) | 清晰频段能量比 (dB) | Zipformer 干净字段召回代理 | Zipformer 老人噪声信道代理 |",
            "| :--- | :--- | :--- | :--- | :--- | :--- |",
        ]
    )
    for b_name, info in report["backends"].items():
        for style, st in (info.get("speaking_styles") or {}).items():
            lines.append(
                f"| {b_name} | {style} | {st['mean_duration_s']} | {st['mean_clarity_band_db']} | "
                f"{st['zipformer_proxy_clean_field_recall']} | {st['zipformer_proxy_elderly_noise_field_recall']} |"
            )

    lines.extend(["", f"对应原始 JSON 数据：`phase3_backend_benchmark_{arch}.json`", ""])
    return "\n".join(lines)


def profile_memory(backends: List[str], threads: int = 2) -> Dict[str, Any]:
    """Run clean isolated subprocess memory profiling without cross-backend contamination."""
    arch = platform.machine().lower()
    results = {b_name: _measure_standalone_memory(b_name, threads) for b_name in backends}
    report = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": arch,
            "threads": threads,
        },
        "backends": results,
    }
    out_path = OUTPUTS_DIR / f"memory_profile_{arch}.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 multi-backend TTS benchmark.")
    parser.add_argument(
        "--backends",
        nargs="+",
        default=["tacotron2", "matcha_vocos", "vits_aishell3"],
        choices=("tacotron2", "matcha_vocos", "vits_aishell3"),
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--no-pipelined", action="store_true")
    parser.add_argument("--no-asr-proxy", action="store_true")
    parser.add_argument("--memory-only", action="store_true")
    args = parser.parse_args(argv)

    if args.memory_only:
        rep = profile_memory(backends=list(args.backends), threads=args.threads)
        arch = rep["platform"]["machine"]
        print(f"Memory profile complete -> {OUTPUTS_DIR / f'memory_profile_{arch}.json'}")
        for b_name, info in rep["backends"].items():
            print(
                f"  [{b_name}] idle={info.get('idle_rss_mb')}MB loaded={info.get('loaded_rss_mb')}MB "
                f"warmup={info.get('warmup_rss_mb')}MB peak={info.get('peak_rss_mb')}MB "
                f"torch_imported={info.get('torch_imported')}"
            )
        return 0

    rep = benchmark_backends(
        backends=list(args.backends),
        threads=args.threads,
        include_pipelined=(not args.no_pipelined),
        include_asr_proxy=(not args.no_asr_proxy),
    )
    arch = rep["platform"]["machine"]
    print(f"Benchmark complete -> {OUTPUTS_DIR / f'phase3_matrix_{arch}.md'}")
    for b_name, info in rep["backends"].items():
        mfc = info["datasets"]["multi_field_confirm"]
        print(
            f"  [{b_name}] load={info['cold_load_ms']}ms warm={info['warmup_ms']}ms "
            f"MFC P50={mfc['total_ms_p50']}ms RTF={mfc['rtf_p50']} cache_hit={info['cache_warm_ms']}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
