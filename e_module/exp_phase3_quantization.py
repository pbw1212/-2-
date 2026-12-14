"""Phase 3 Direction 01 experiments: ONNX quantization, ODE steps, vocoders, and multi-model Pareto frontier."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.io import wavfile

from e_module.config import OUTPUTS_DIR, PROJECT_ROOT, SAMPLE_RATE
from e_module.dual_asr_eval import DualASREvaluator
from e_module.fetch_models import SHERPA_MODELS_DIR
from e_module.onnx_quantizer import (
    QUANT_SCHEMES,
    MatchaVocosSplitProfiler,
    build_matcha_calibration_feeds,
    build_vocos_calibration_feeds,
    compute_dtw_mcd_fast,
    compute_log_spectral_distance_db,
    quantize_onnx_model,
)
from e_module.phase3_datasets import load_phase3_datasets
from e_module.tts_backends import create_tts_engine

PHASE3_OUT_DIR = OUTPUTS_DIR / "phase3"
QUANT_MODELS_DIR = SHERPA_MODELS_DIR / "quantized_phase3"


def _pct(vals: List[float], q: float) -> Optional[float]:
    if not vals:
        return None
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 2)


def _mean(vals: List[float], digits: int = 4) -> Optional[float]:
    if not vals:
        return None
    return round(float(np.mean(np.asarray(vals, dtype=np.float64))), digits)


def _test_sherpa_loadable(acoustic_path: Path, vocoder_path: Path, threads: int = 2) -> Tuple[bool, str]:
    """Verify whether sherpa-onnx C++ runtime can load and run an ONNX acoustic/vocoder pair."""
    import sherpa_onnx

    m_dir = SHERPA_MODELS_DIR / "matcha-icefall-zh-baker"
    fsts = ",".join(str(m_dir / f) for f in ("phone.fst", "date.fst", "number.fst") if (m_dir / f).is_file())
    try:
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(
                    acoustic_model=str(acoustic_path),
                    vocoder=str(vocoder_path),
                    lexicon=str(m_dir / "lexicon.txt"),
                    tokens=str(m_dir / "tokens.txt"),
                    dict_dir=str(m_dir / "dict"),
                ),
                num_threads=threads,
                provider="cpu",
            ),
            rule_fsts=fsts,
            max_num_sentences=1,
        )
        tts = sherpa_onnx.OfflineTts(cfg)
        a = tts.generate("您好。", sid=0, speed=1.0)
        if len(a.samples) == 0:
            return False, "empty_audio"
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _measure_split_peak_rss(acoustic_path: Path, vocoder_path: Path, threads: int = 2) -> Dict[str, Any]:
    """Measure clean isolated subprocess Peak RSS for an ONNX acoustic+vocoder pair without torch."""
    code = r"""
import json, os, platform, resource, subprocess, sys
from pathlib import Path
import numpy as np

def cur_rss():
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0

def peak_rss():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024.0 * 1024.0), 2) if platform.system().lower() == 'darwin' else round(r / 1024.0, 2)

from e_module.fetch_models import SHERPA_MODELS_DIR
from e_module.onnx_quantizer import MatchaVocosSplitProfiler

ac_p = Path(sys.argv[1])
voc_p = Path(sys.argv[2])
threads = int(sys.argv[3])
idle_rss = cur_rss()
prof = MatchaVocosSplitProfiler(ac_p, voc_p, SHERPA_MODELS_DIR / 'matcha-icefall-zh-baker', num_threads=threads)
loaded_rss = cur_rss()
prof.warmup()
_ = prof.synthesize("康复科张医生，12月5日14:30，目前没有吃药，对吗？")
after_rss = cur_rss()
print(json.dumps({
    "idle_rss_mb": idle_rss,
    "loaded_rss_mb": loaded_rss,
    "after_synth_rss_mb": after_rss,
    "peak_rss_mb": peak_rss(),
    "torch_imported": ("torch" in sys.modules),
}))
"""
    try:
        res = subprocess.run(
            [sys.executable, "-c", code, str(acoustic_path), str(vocoder_path), str(threads)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        return json.loads([ln for ln in res.stdout.splitlines() if ln.strip()][-1])
    except Exception as exc:
        return {"peak_rss_mb": None, "torch_imported": None, "error": str(exc)}


def _measure_backend_peak_rss(backend_name: str, threads: int = 2) -> Dict[str, Any]:
    """Measure clean isolated subprocess Peak RSS for any named backend."""
    code = r"""
import json, os, platform, resource, sys, tempfile
from pathlib import Path

def cur_rss():
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0

def peak_rss():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(r / (1024.0 * 1024.0), 2) if platform.system().lower() == 'darwin' else round(r / 1024.0, 2)

backend = sys.argv[1]
threads = int(sys.argv[2])
if backend == 'tacotron2':
    import torch
    torch.set_num_threads(threads)
from e_module.tts_backends import create_tts_engine
with tempfile.TemporaryDirectory() as tmp:
    tmp_p = Path(tmp)
    eng = create_tts_engine(backend=backend, num_threads=threads, cache_dir=tmp_p / 'cache')
    loaded_rss = cur_rss()
    eng.warmup()
    eng.synthesize("康复科张医生，12月5日14:30，目前没有吃药，对吗？", tmp_p / "p.wav", use_cache=False, cacheable=False)
    print(json.dumps({
        "loaded_rss_mb": loaded_rss,
        "after_synth_rss_mb": cur_rss(),
        "peak_rss_mb": peak_rss(),
        "torch_imported": ("torch" in sys.modules),
    }))
"""
    try:
        res = subprocess.run(
            [sys.executable, "-c", code, backend_name, str(threads)],
            cwd=str(PROJECT_ROOT),
            capture_output=True,
            text=True,
            timeout=120,
            check=True,
        )
        return json.loads([ln for ln in res.stdout.splitlines() if ln.strip()][-1])
    except Exception as exc:
        return {"peak_rss_mb": None, "torch_imported": None, "error": str(exc)}


def _eval_split_pair(
    label: str,
    acoustic_path: Path,
    vocoder_path: Path,
    eval_samples: List[Any],
    ref_wavs: Dict[str, np.ndarray],
    evaluator: DualASREvaluator,
    threads: int = 2,
    compute_mcd: bool = True,
) -> Dict[str, Any]:
    matcha_dir = SHERPA_MODELS_DIR / "matcha-icefall-zh-baker"
    sherpa_ok, sherpa_err = _test_sherpa_loadable(acoustic_path, vocoder_path, threads=threads)
    mem_info = _measure_split_peak_rss(acoustic_path, vocoder_path, threads=threads)

    try:
        prof = MatchaVocosSplitProfiler(acoustic_path, vocoder_path, matcha_dir, num_threads=threads)
        prof.warmup()
    except Exception as exc:
        return {
            "label": label,
            "acoustic_path": str(acoustic_path),
            "vocoder_path": str(vocoder_path),
            "ort_runnable": False,
            "ort_error": f"{type(exc).__name__}: {exc}",
            "sherpa_runnable": sherpa_ok,
            "sherpa_error": sherpa_err,
            "size_mb": round((acoustic_path.stat().st_size + vocoder_path.stat().st_size) / (1024 * 1024), 2),
        }

    fe_ms, ac_ms, voc_ms, istft_ms, tot_ms, rtfs, durs = [], [], [], [], [], [], []
    cers, kers, recalls, mcds, lsds = [], [], [], [], []
    failures = 0
    asr_items: List[Tuple[Any, ...]] = []

    # Step 1: Strictly sequential TTS synthesis & timing + spectral distortion
    for idx, sp in enumerate(eval_samples):
        try:
            out = prof.synthesize(sp.text, speed=1.0)
            wav = out["wav"]
            fe_ms.append(out["frontend_ms"])
            ac_ms.append(out["acoustic_ms"])
            voc_ms.append(out["vocoder_ms"])
            istft_ms.append(out["istft_ms"])
            tot_ms.append(out["total_ms"])
            rtfs.append(out["rtf"])
            durs.append(out["audio_duration_s"])
            asr_items.append((wav, SAMPLE_RATE, sp.text, sp.target_fields, sp.negation_terms, sp.numeric_terms, sp.drug_terms))
            if compute_mcd and sp.sample_id in ref_wavs:
                lsds.append(compute_log_spectral_distance_db(ref_wavs[sp.sample_id], wav, sr=SAMPLE_RATE))
                if idx < 12:
                    mcds.append(compute_dtw_mcd_fast(ref_wavs[sp.sample_id], wav, sr=SAMPLE_RATE))
        except Exception:
            failures += 1

    # Step 2: Parallel offline dual-ASR scoring after TTS timing finishes
    for ev in evaluator.evaluate_batch(asr_items, use_both=True, workers=4):
        if ev["dual_cer"] is not None:
            cers.append(ev["dual_cer"])
        if ev["dual_ker"] is not None:
            kers.append(ev["dual_ker"])
        if ev["dual_field_recall"] is not None:
            recalls.append(ev["dual_field_recall"])

    ac_mb = round(acoustic_path.stat().st_size / (1024 * 1024), 3)
    voc_mb = round(vocoder_path.stat().st_size / (1024 * 1024), 3)
    mean_ac = _mean(ac_ms, 2) or 0.0
    mean_voc = (_mean(voc_ms, 2) or 0.0) + (_mean(istft_ms, 2) or 0.0)
    mean_tot = _mean(tot_ms, 2) or 1.0

    return {
        "label": label,
        "acoustic_mb": ac_mb,
        "vocoder_mb": voc_mb,
        "total_size_mb": round(ac_mb + voc_mb, 3),
        "ort_runnable": True,
        "ort_error": "",
        "sherpa_runnable": sherpa_ok,
        "sherpa_error": sherpa_err,
        "peak_rss_mb": mem_info.get("peak_rss_mb"),
        "torch_imported": mem_info.get("torch_imported"),
        "sample_count": len(eval_samples),
        "failure_count": failures,
        "frontend_ms_mean": _mean(fe_ms, 2),
        "acoustic_ms_mean": mean_ac,
        "vocoder_plus_istft_ms_mean": round(mean_voc, 2),
        "acoustic_share_pct": round(mean_ac / max(mean_tot, 1e-6) * 100.0, 1),
        "vocoder_share_pct": round(mean_voc / max(mean_tot, 1e-6) * 100.0, 1),
        "total_ms_p50": _pct(tot_ms, 50),
        "total_ms_p90": _pct(tot_ms, 90),
        "rtf_p50": _pct(rtfs, 50),
        "rtf_p90": _pct(rtfs, 90),
        "mean_duration_s": _mean(durs, 3),
        "dual_cer": _mean(cers, 4),
        "dual_ker": _mean(kers, 4),
        "dual_field_recall": _mean(recalls, 4),
        "mcd_vs_fp32_steps8_db": _mean(mcds, 3),
        "lsd_vs_fp32_steps8_db": _mean(lsds, 3),
    }


def _compute_pareto_frontier(items: List[Dict[str, Any]]) -> List[str]:
    """Identify Pareto-optimal models minimizing both rtf_p50 and dual_cer (and dual_ker)."""
    valid = [x for x in items if x.get("rtf_p50") is not None and x.get("dual_cer") is not None]
    frontier: List[str] = []
    for cand in valid:
        dominated = False
        for other in valid:
            if other["model_id"] == cand["model_id"]:
                continue
            if (
                other["rtf_p50"] <= cand["rtf_p50"]
                and other["dual_cer"] <= cand["dual_cer"]
                and (other["rtf_p50"] < cand["rtf_p50"] or other["dual_cer"] < cand["dual_cer"])
            ):
                dominated = True
                break
        if not dominated:
            frontier.append(cand["model_id"])
    return frontier


def run_direction1_experiments(threads: int = 2) -> Dict[str, Any]:
    PHASE3_OUT_DIR.mkdir(parents=True, exist_ok=True)
    QUANT_MODELS_DIR.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    datasets = load_phase3_datasets(auto_prepare=False)
    clinic_t2 = [s for s in datasets["clinic_medical"] if s.tier == 2]
    # Strictly split calibration (first 24) and evaluation (last 30)
    calib_texts = [s.text for s in clinic_t2[:24]]
    eval_medical = clinic_t2[30:60]
    eval_general = datasets["aishell1"][:30]

    evaluator = DualASREvaluator(threads=threads, enable_zipformer=True, enable_sensevoice=True)

    matcha_dir = SHERPA_MODELS_DIR / "matcha-icefall-zh-baker"
    matcha_steps3 = matcha_dir / "model-steps-3.onnx"
    matcha_steps8 = matcha_dir / "model-steps-8.onnx"
    vocos_fp32 = SHERPA_MODELS_DIR / "vocos-22khz-univ.onnx"

    # Build reference audio from FP32 steps=8 for spectral distortion reference
    print("[Dir1] Generating FP32 steps=8 reference waveforms...", flush=True)
    ref_prof = MatchaVocosSplitProfiler(matcha_steps8, vocos_fp32, matcha_dir, num_threads=threads)
    ref_prof.warmup()
    ref_wavs: Dict[str, np.ndarray] = {}
    for sp in eval_medical:
        ref_wavs[sp.sample_id] = ref_prof.synthesize(sp.text, speed=1.0)["wav"]
    del ref_prof
    gc.collect()

    # 1. Quantize Matcha (steps=3) and Vocos independently across all 7 schemes
    print("[Dir1] Running 7 quantization schemes on Matcha and Vocos...", flush=True)
    m_feeds = build_matcha_calibration_feeds(matcha_dir, calib_texts)
    v_feeds = build_vocos_calibration_feeds(matcha_steps3, m_feeds)

    matcha_quant_meta: Dict[str, Any] = {}
    vocos_quant_meta: Dict[str, Any] = {}
    matcha_quant_paths: Dict[str, Path] = {}
    vocos_quant_paths: Dict[str, Path] = {}

    for scheme in QUANT_SCHEMES:
        m_dst = QUANT_MODELS_DIR / f"matcha_steps3_{scheme}.onnx"
        m_info = quantize_onnx_model(matcha_steps3, m_dst, scheme=scheme, calibration_feeds=m_feeds)
        matcha_quant_meta[scheme] = m_info
        matcha_quant_paths[scheme] = m_dst
        print(
            f"  [Quant Matcha] {scheme:24s} size={m_info['size_mb']:6.2f}MB "
            f"ratio={m_info['compression_ratio']:4.2f}x ort={m_info['ort_runnable']}",
            flush=True,
        )

        v_dst = QUANT_MODELS_DIR / f"vocos_22khz_{scheme}.onnx"
        v_info = quantize_onnx_model(vocos_fp32, v_dst, scheme=scheme, calibration_feeds=v_feeds)
        vocos_quant_meta[scheme] = v_info
        vocos_quant_paths[scheme] = v_dst
        print(
            f"  [Quant Vocos ] {scheme:24s} size={v_info['size_mb']:6.2f}MB "
            f"ratio={v_info['compression_ratio']:4.2f}x ort={v_info['ort_runnable']}",
            flush=True,
        )

    # Evaluate Experiment 1A:
    # (1) Matcha 7 schemes + Vocos FP32
    print("[Dir1-1A] Evaluating 7 Matcha quantization schemes (Vocos FP32)...", flush=True)
    exp1a_matcha: Dict[str, Any] = {}
    fp32_ac_mb = round(matcha_steps3.stat().st_size / (1024 * 1024), 3)
    for scheme in QUANT_SCHEMES:
        info = matcha_quant_meta[scheme]
        if not info["ort_runnable"]:
            exp1a_matcha[scheme] = {
                "label": f"matcha_{scheme}+vocos_fp32",
                "acoustic_mb": info["size_mb"],
                "acoustic_compression_ratio": info["compression_ratio"],
                "ort_runnable": False,
                "ort_error": info["ort_error"],
                "sherpa_runnable": False,
            }
            continue
        res = _eval_split_pair(
            f"matcha_{scheme}+vocos_fp32",
            matcha_quant_paths[scheme],
            vocos_fp32,
            eval_medical,
            ref_wavs,
            evaluator,
            threads=threads,
            compute_mcd=True,
        )
        res["acoustic_compression_ratio"] = round(fp32_ac_mb / max(res["acoustic_mb"], 1e-6), 3)
        res["acoustic_size_reduction_pct"] = round((1.0 - res["acoustic_mb"] / max(fp32_ac_mb, 1e-6)) * 100.0, 2)
        exp1a_matcha[scheme] = res
        print(
            f"  [Eval Matcha] {scheme:24s} rtf_p50={res.get('rtf_p50')} cer={res.get('dual_cer')} "
            f"ker={res.get('dual_ker')} mcd={res.get('mcd_vs_fp32_steps8_db')} sherpa={res.get('sherpa_runnable')}",
            flush=True,
        )

    # (2) Independent Vocos quantization (Matcha FP32)
    print("[Dir1-1A] Evaluating independent Vocos quantization schemes (Matcha FP32)...", flush=True)
    exp1a_vocos: Dict[str, Any] = {}
    fp32_voc_mb = round(vocos_fp32.stat().st_size / (1024 * 1024), 3)
    for scheme in QUANT_SCHEMES:
        info = vocos_quant_meta[scheme]
        if not info["ort_runnable"]:
            exp1a_vocos[scheme] = {
                "label": f"matcha_fp32+vocos_{scheme}",
                "vocoder_mb": info["size_mb"],
                "vocoder_compression_ratio": info["compression_ratio"],
                "ort_runnable": False,
                "ort_error": info["ort_error"],
                "sherpa_runnable": False,
            }
            continue
        res = _eval_split_pair(
            f"matcha_fp32+vocos_{scheme}",
            matcha_steps3,
            vocos_quant_paths[scheme],
            eval_medical,
            ref_wavs,
            evaluator,
            threads=threads,
            compute_mcd=True,
        )
        res["vocoder_compression_ratio"] = round(fp32_voc_mb / max(res["vocoder_mb"], 1e-6), 3)
        exp1a_vocos[scheme] = res
        print(
            f"  [Eval Vocos ] {scheme:24s} rtf_p50={res.get('rtf_p50')} voc_ms={res.get('vocoder_plus_istft_ms_mean')} "
            f"cer={res.get('dual_cer')} ker={res.get('dual_ker')}",
            flush=True,
        )

    # Select best Matcha scheme and best Vocos scheme based on runnable RTF & CER preservation
    def _best_scheme(res_map: Dict[str, Any], exclude: Tuple[str, ...] = ("fp32",)) -> str:
        cands = [
            (k, v)
            for k, v in res_map.items()
            if k not in exclude
            and v.get("ort_runnable")
            and v.get("rtf_p50") is not None
            and v.get("dual_cer") is not None
            and v.get("dual_ker") is not None
            and v["dual_ker"] <= (res_map["fp32"].get("dual_ker", 0.15) + 0.04)
            and v["dual_cer"] <= (res_map["fp32"].get("dual_cer", 0.15) + 0.03)
        ]
        if not cands:
            cands = [(k, v) for k, v in res_map.items() if k not in exclude and v.get("ort_runnable") and v.get("rtf_p50")]
        if not cands:
            return "fp32"
        cands.sort(key=lambda kv: (0 if kv[1].get("sherpa_runnable") else 1, kv[1]["dual_ker"], kv[1]["rtf_p50"]))
        return cands[0][0]

    best_matcha_scheme = _best_scheme(exp1a_matcha)
    best_vocos_scheme = _best_scheme(exp1a_vocos)
    print(f"[Dir1] Best Matcha scheme={best_matcha_scheme}, Best Vocos scheme={best_vocos_scheme}", flush=True)

    # Joint optimal quantized combination
    exp1a_joint = _eval_split_pair(
        f"matcha_{best_matcha_scheme}+vocos_{best_vocos_scheme}",
        matcha_quant_paths[best_matcha_scheme],
        vocos_quant_paths[best_vocos_scheme],
        eval_medical,
        ref_wavs,
        evaluator,
        threads=threads,
        compute_mcd=True,
    )

    # Experiment 1B: Flow-matching ODE steps (2, 3, 4, 6, 8) + Vocoder swap (Vocos vs HiFiGAN v1/v2/v3)
    print("[Dir1-1B] Running ODE steps (2,3,4,6,8) and Vocoder substitution experiments...", flush=True)
    ode_steps_eval: Dict[str, Any] = {}
    for steps in (2, 3, 4, 6, 8):
        ac_fp32 = matcha_dir / f"model-steps-{steps}.onnx"
        res_fp32 = _eval_split_pair(
            f"matcha_steps{steps}_fp32",
            ac_fp32,
            vocos_fp32,
            eval_medical,
            ref_wavs,
            evaluator,
            threads=threads,
            compute_mcd=True,
        )
        ode_steps_eval[f"steps_{steps}_fp32"] = res_fp32

        # Also quantize each ODE step variant with best_matcha_scheme
        if best_matcha_scheme != "fp32":
            q_step_path = QUANT_MODELS_DIR / f"matcha_steps{steps}_{best_matcha_scheme}.onnx"
            q_meta = quantize_onnx_model(ac_fp32, q_step_path, scheme=best_matcha_scheme, calibration_feeds=m_feeds)
            if q_meta["ort_runnable"]:
                res_q = _eval_split_pair(
                    f"matcha_steps{steps}_{best_matcha_scheme}",
                    q_step_path,
                    vocos_fp32,
                    eval_medical,
                    ref_wavs,
                    evaluator,
                    threads=threads,
                    compute_mcd=True,
                )
                ode_steps_eval[f"steps_{steps}_{best_matcha_scheme}"] = res_q

    vocoder_swap_eval: Dict[str, Any] = {}
    vocoder_candidates = [
        ("vocos_22khz", vocos_fp32),
        (f"vocos_22khz_{best_vocos_scheme}", vocos_quant_paths[best_vocos_scheme]),
        ("hifigan_v1", SHERPA_MODELS_DIR / "hifigan_v1.onnx"),
        ("hifigan_v2", SHERPA_MODELS_DIR / "hifigan_v2.onnx"),
        ("hifigan_v3", SHERPA_MODELS_DIR / "hifigan_v3.onnx"),
    ]
    for v_name, v_path in vocoder_candidates:
        if not v_path.is_file():
            continue
        vocoder_swap_eval[v_name] = _eval_split_pair(
            f"matcha_steps3+{v_name}",
            matcha_steps3,
            v_path,
            eval_medical,
            ref_wavs,
            evaluator,
            threads=threads,
            compute_mcd=True,
        )

    # Experiment 1C: 6-architecture multi-model comparison on Medical (N=30) + General (N=30)
    print("[Dir1-1C] Running 6-architecture multi-model comparison...", flush=True)
    model_specs: List[Dict[str, Any]] = [
        {"model_id": "tacotron2_int8", "arch": "Tacotron2+FastGL", "backend": "tacotron2", "kwargs": {}},
        {"model_id": "matcha_steps3_fp32", "arch": "Matcha+Vocos", "backend": "matcha_vocos", "kwargs": {"ode_steps": 3}},
        {
            "model_id": f"matcha_steps3_{best_matcha_scheme}",
            "arch": "Matcha+Vocos (Quant)",
            "backend": "matcha_vocos",
            "kwargs": {
                "acoustic_model_path": matcha_quant_paths[best_matcha_scheme] if exp1a_matcha[best_matcha_scheme].get("sherpa_runnable") else matcha_steps3,
                "vocoder_path": vocos_quant_paths[best_vocos_scheme] if exp1a_vocos[best_vocos_scheme].get("sherpa_runnable") else vocos_fp32,
                "quantize_mode": f"ac:{best_matcha_scheme}+voc:{best_vocos_scheme}",
            },
        },
        {"model_id": "matcha_steps2_fp32", "arch": "Matcha-2step+Vocos", "backend": "matcha_vocos", "kwargs": {"ode_steps": 2}},
        {"model_id": "vits_aishell3_8k", "arch": "VITS-AISHELL3 (8k)", "backend": "vits_aishell3", "kwargs": {}},
        {"model_id": "piper_xiaoya_fp32", "arch": "Piper-ZH (22k FP32)", "backend": "piper_zh_xiaoya", "kwargs": {}},
        {"model_id": "piper_xiaoya_int8", "arch": "Piper-ZH (22k INT8)", "backend": "piper_zh_xiaoya_int8", "kwargs": {}},
        {"model_id": "vits_fanchen_16k", "arch": "VITS-ZH-Fanchen (16k)", "backend": "vits_zh_fanchen", "kwargs": {}},
        {"model_id": "melotts_zh_fp32", "arch": "MeloTTS (44.1k FP32)", "backend": "melotts_zh_en", "kwargs": {}},
        {"model_id": "melotts_zh_int8", "arch": "MeloTTS (44.1k INT8)", "backend": "melotts_zh_en_int8", "kwargs": {}},
    ]

    multi_model_results: List[Dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_root:
        tmp_dir = Path(tmp_root)
        for spec in model_specs:
            mid = spec["model_id"]
            bname = spec["backend"]
            if mid == "tacotron2_int8":
                import torch

                torch.set_num_threads(threads)
            try:
                mem = _measure_backend_peak_rss(bname, threads=threads)
                eng = create_tts_engine(backend=bname, num_threads=threads, cache_dir=tmp_dir / f"cache_{mid}", **spec["kwargs"])
                warm_ms = eng.warmup()
            except Exception as exc:
                row = {
                    "model_id": mid,
                    "arch": spec["arch"],
                    "backend": bname,
                    "runnable": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "rtf_p50": None,
                    "dual_cer": None,
                    "dual_ker": None,
                }
                multi_model_results.append(row)
                print(f"  [Model] {mid:24s} FAILED: {row['error'][:120]}", flush=True)
                continue

            med_rtfs, med_ms, med_cers, med_kers, med_recalls = [], [], [], [], []
            gen_rtfs, gen_ms, gen_cers = [], [], []
            med_asr_items: List[Tuple[Any, ...]] = []
            gen_asr_items: List[Tuple[Any, ...]] = []
            failures = 0

            # Step 1: Strictly sequential TTS synthesis & timing
            for sp in eval_medical:
                out_w = tmp_dir / f"{mid}_{sp.sample_id}.wav"
                try:
                    res = eng.synthesize(
                        sp.text,
                        out_w,
                        mode="tn_psp_ec",
                        action=sp.action,
                        use_cache=False,
                        cacheable=False,
                        clear_speech=False,
                        speaking_style="default",
                    )
                    sr, pcm = wavfile.read(str(out_w))
                    wav_f = pcm.astype(np.float32) / 32768.0
                    med_rtfs.append(res.rtf)
                    med_ms.append(res.total_ms)
                    med_asr_items.append((wav_f, sr, sp.text, sp.target_fields, sp.negation_terms, sp.numeric_terms, sp.drug_terms))
                except Exception:
                    failures += 1

            for sp in eval_general:
                out_w = tmp_dir / f"{mid}_{sp.sample_id}.wav"
                try:
                    res = eng.synthesize(
                        sp.text,
                        out_w,
                        mode="tn_psp_ec",
                        action=sp.action,
                        use_cache=False,
                        cacheable=False,
                        clear_speech=False,
                        speaking_style="default",
                    )
                    sr, pcm = wavfile.read(str(out_w))
                    wav_f = pcm.astype(np.float32) / 32768.0
                    gen_rtfs.append(res.rtf)
                    gen_ms.append(res.total_ms)
                    gen_asr_items.append((wav_f, sr, sp.text))
                except Exception:
                    failures += 1

            # Step 2: Parallel offline dual-ASR evaluation after TTS timing completes
            for ev in evaluator.evaluate_batch(med_asr_items, use_both=True, workers=4):
                if ev["dual_cer"] is not None:
                    med_cers.append(ev["dual_cer"])
                if ev["dual_ker"] is not None:
                    med_kers.append(ev["dual_ker"])
                if ev["dual_field_recall"] is not None:
                    med_recalls.append(ev["dual_field_recall"])
            for ev in evaluator.evaluate_batch(gen_asr_items, use_both=True, workers=4):
                if ev["dual_cer"] is not None:
                    gen_cers.append(ev["dual_cer"])

            row = {
                "model_id": mid,
                "arch": spec["arch"],
                "backend": bname,
                "runnable": True,
                "sample_rate": int(getattr(eng, "sample_rate", 22050)),
                "model_size_mb": float(getattr(eng, "model_size_mb", 0.0)),
                "peak_rss_mb": mem.get("peak_rss_mb"),
                "cold_load_ms": getattr(eng, "cold_load_ms", None),
                "warmup_ms": warm_ms,
                "failure_count": failures,
                "med_total_ms_p50": _pct(med_ms, 50),
                "med_total_ms_p90": _pct(med_ms, 90),
                "med_rtf_p50": _pct(med_rtfs, 50),
                "med_cer": _mean(med_cers, 4),
                "med_ker": _mean(med_kers, 4),
                "med_field_recall": _mean(med_recalls, 4),
                "gen_rtf_p50": _pct(gen_rtfs, 50),
                "gen_cer": _mean(gen_cers, 4),
                # Unified Pareto axes (medical set)
                "rtf_p50": _pct(med_rtfs, 50),
                "dual_cer": _mean(med_cers, 4),
                "dual_ker": _mean(med_kers, 4),
            }
            multi_model_results.append(row)
            print(
                f"  [Model] {mid:24s} sr={row['sample_rate']:5d} size={row['model_size_mb']:6.1f}MB "
                f"rtf={row['med_rtf_p50']} cer={row['med_cer']} recall={row['med_field_recall']} gen_cer={row['gen_cer']}",
                flush=True,
            )
            del eng
            gc.collect()

    pareto_ids = _compute_pareto_frontier(multi_model_results)

    # Also evaluate quantization Pareto frontier across all runnable Matcha+Vocos configurations
    quant_pareto_candidates: List[Dict[str, Any]] = []
    for scheme, val in exp1a_matcha.items():
        if val.get("ort_runnable"):
            quant_pareto_candidates.append({"model_id": f"matcha_{scheme}+vocos_fp32", **val})
    for k, val in ode_steps_eval.items():
        if val.get("ort_runnable"):
            quant_pareto_candidates.append({"model_id": f"ode_{k}", **val})
    quant_pareto_candidates.append({"model_id": f"joint_{best_matcha_scheme}+{best_vocos_scheme}", **exp1a_joint})
    quant_pareto_ids = _compute_pareto_frontier(quant_pareto_candidates)

    report = {
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "threads": threads,
            "elapsed_s": round(time.perf_counter() - t_start, 2),
            "eval_medical_count": len(eval_medical),
            "eval_general_count": len(eval_general),
            "calibration_count": len(calib_texts),
            "compatibility_findings": [
                "vits-piper-zh_CN-xiao_ya-medium-fp16 official release fails in sherpa-onnx due to /enc_p/Cast_1 fp16/fp32 mismatch.",
                "vits-piper-zh_CN-huayan-medium omits lexicon.txt and requires external espeak phoneme codepoints in sherpa-onnx 2.0.3; xiao_ya (22.05 kHz) works with lexicon+FSTs.",
                "MatMulNBits weight-only INT4 runs on onnxruntime 1.23.2; sherpa_runnable field records whether sherpa-onnx C++ ORT supports MatMulNBits.",
            ],
        },
        "best_schemes": {
            "best_matcha_scheme": best_matcha_scheme,
            "best_vocos_scheme": best_vocos_scheme,
        },
        "exp1a_matcha_quantization": exp1a_matcha,
        "exp1a_vocos_quantization": exp1a_vocos,
        "exp1a_joint_optimal": exp1a_joint,
        "exp1b_ode_steps": ode_steps_eval,
        "exp1b_vocoder_swap": vocoder_swap_eval,
        "exp1c_multi_model": multi_model_results,
        "pareto_frontier_models": pareto_ids,
        "pareto_frontier_quant_configs": quant_pareto_ids,
    }

    json_out = PHASE3_OUT_DIR / "exp1_quantization_and_models.json"
    md_out = PHASE3_OUT_DIR / "exp1_quantization_and_models.md"
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_out.write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: Dict[str, Any]) -> str:
    p = report["platform"]
    lines = [
        f"# 方向 01：端侧 TTS 模型压缩、量化与多架构 Pareto 实测报告（{p['system']} / {p['machine']}，threads={p['threads']}）",
        "",
        f"> 评测样本：医疗确认句 `N={p['eval_medical_count']}`（与 `N={p['calibration_count']}` 校准集严格不重合）+ 通用中文句 `N={p['eval_general_count']}`；双 ASR 代理为 Zipformer + SenseVoice INT8。",
        "",
        "## 1A. Matcha 声学模型 7 种量化方案受控对比（Vocos 固定 FP32）",
        "",
        "| 量化方案 | 声学体积 (MB) | 压缩率 | ORT / Sherpa 兼容 | 峰值内存 (MB) | RTF P50 | 声学 / 声码器占比 | 双 ASR CER | 双 ASR KER | MCD / LSD (dB) |",
        "| :--- | ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | :---: |",
    ]
    for scheme, v in report["exp1a_matcha_quantization"].items():
        if not v.get("ort_runnable"):
            lines.append(f"| `{scheme}` | {v.get('acoustic_mb')} | {v.get('acoustic_compression_ratio')}x | ✗ / ✗ | - | - | - | - | - | 兼容失败: {v.get('ort_error', '')[:45]} |")
            continue
        compat = f"{'✓' if v['ort_runnable'] else '✗'} / {'✓' if v.get('sherpa_runnable') else '✗'}"
        share = f"{v['acoustic_share_pct']}% / {v['vocoder_share_pct']}%"
        dist = f"{v['mcd_vs_fp32_steps8_db']} / {v['lsd_vs_fp32_steps8_db']}"
        lines.append(
            f"| `{scheme}` | {v['acoustic_mb']} | {v.get('acoustic_compression_ratio')}x | {compat} | "
            f"{v.get('peak_rss_mb')} | {v['rtf_p50']} | {share} | {v['dual_cer']} | {v['dual_ker']} | {dist} |"
        )

    lines.extend([
        "",
        "### Vocos 独立量化与联合优化对比",
        "",
        "| 配置 | 体积 (MB) | ORT / Sherpa | RTF P50 | 声码器+ISTFT (ms) | 双 ASR CER | 双 ASR KER |",
        "| :--- | ---: | :---: | ---: | ---: | ---: | ---: |",
    ])
    for scheme, v in report["exp1a_vocos_quantization"].items():
        if not v.get("ort_runnable"):
            lines.append(f"| `vocos_{scheme}` | {v.get('vocoder_mb')} | ✗ / ✗ | - | - | - | - |")
            continue
        compat = f"{'✓' if v['ort_runnable'] else '✗'} / {'✓' if v.get('sherpa_runnable') else '✗'}"
        lines.append(
            f"| `matcha_fp32+vocos_{scheme}` | {v['total_size_mb']} | {compat} | {v['rtf_p50']} | {v['vocoder_plus_istft_ms_mean']} | {v['dual_cer']} | {v['dual_ker']} |"
        )
    j = report["exp1a_joint_optimal"]
    if j.get("ort_runnable"):
        lines.append(
            f"| **联合最优 (`{j['label']}`)** | **{j['total_size_mb']}** | {'✓' if j['ort_runnable'] else '✗'} / {'✓' if j.get('sherpa_runnable') else '✗'} | "
            f"**{j['rtf_p50']}** | **{j['vocoder_plus_istft_ms_mean']}** | **{j['dual_cer']}** | **{j['dual_ker']}** |"
        )

    lines.extend([
        "",
        "## 1B. 流匹配 ODE 采样步数（2/3/4/6/8）与声码器替换对照",
        "",
        "| 配置 | 声学耗时 (ms) | 声码器+ISTFT (ms) | RTF P50 | 双 ASR CER | 双 ASR KER | MCD vs steps=8 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for k, v in report["exp1b_ode_steps"].items():
        if v.get("ort_runnable"):
            lines.append(
                f"| `{k}` | {v['acoustic_ms_mean']} | {v['vocoder_plus_istft_ms_mean']} | {v['rtf_p50']} | {v['dual_cer']} | {v['dual_ker']} | {v['mcd_vs_fp32_steps8_db']} |"
            )
    for k, v in report["exp1b_vocoder_swap"].items():
        if v.get("ort_runnable"):
            lines.append(
                f"| `vocoder:{k}` | {v['acoustic_ms_mean']} | {v['vocoder_plus_istft_ms_mean']} | {v['rtf_p50']} | {v['dual_cer']} | {v['dual_ker']} | {v['mcd_vs_fp32_steps8_db']} |"
            )

    lines.extend([
        "",
        "## 1C. 6 大架构多模型对照组与 Pareto 最优前沿",
        f"> Pareto 最优模型：`{', '.join(report['pareto_frontier_models'])}`",
        "",
        "| 模型 | 采样率 | 体积 (MB) | 峰值 RSS (MB) | 医疗 RTF P50 | 医疗 CER | 医疗字段召回 | 通用中文 CER | Pareto |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ])
    p_set = set(report["pareto_frontier_models"])
    for row in report["exp1c_multi_model"]:
        if row.get("runnable") is False:
            lines.append(f"| `{row['model_id']}` | - | - | - | - | - | - | - | ✗ ({row.get('error', '')[:45]}) |")
            continue
        mark = "★" if row["model_id"] in p_set else ""
        lines.append(
            f"| `{row['model_id']}` | {row['sample_rate']} Hz | {row['model_size_mb']} | {row['peak_rss_mb']} | "
            f"{row['med_rtf_p50']} | {row['med_cer']} | {row['med_field_recall']} | {row['gen_cer']} | {mark} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 Direction 01 quantization and multi-model experiments.")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    rep = run_direction1_experiments(threads=args.threads)
    print(f"Direction 01 complete in {rep['platform']['elapsed_s']}s -> {PHASE3_OUT_DIR / 'exp1_quantization_and_models.md'}")
    print("Pareto optimal models:", rep["pareto_frontier_models"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
