"""Phase 3 Direction 03 experiments: 250-sample injected error suite + 150-sample real TTS audit."""

from __future__ import annotations

import argparse
import copy
import csv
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

from e_module.config import OUTPUTS_DIR, SAMPLE_RATE
from e_module.dual_asr_eval import DualASREvaluator, compute_field_recall_and_ker
from e_module.phase3_datasets import Phase3Sample, load_phase3_datasets
from e_module.quality_guard import SpeechQualityGuard, VerificationTier
from e_module.tts_backends import create_tts_engine

PHASE3_OUT_DIR = OUTPUTS_DIR / "phase3"


def _pct(vals: List[float], q: float) -> float:
    if not vals:
        return 0.0
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), q)), 2)


def _corrupt_numeric_text(text: str) -> str:
    replacements = [
        ("十二天", "十天"),
        ("三天", "两天"),
        ("五天", "四天"),
        ("七天", "十天"),
        ("两周", "一周"),
        ("一个半月", "一个月"),
        ("14:30", "14:00"),
        ("09:30", "09:00"),
        ("08:15", "08:00"),
        ("10:30", "10:00"),
        ("两点半", "两点"),
        ("两点", "三点"),
        ("3号诊室", "5号诊室"),
        ("2号诊室", "4号诊室"),
        ("5号诊室", "1号诊室"),
        ("12月5日", "12月8日"),
        ("12月8日", "12月5日"),
        ("12月10日", "12月1日"),
        ("12月12日", "12月2日"),
        ("12月15日", "12月5日"),
        ("12月18日", "12月8日"),
        ("八小时", "六小时"),
        ("十五分钟", "五分钟"),
    ]
    for src, dst in replacements:
        if src in text:
            return text.replace(src, dst, 1)
    return text + "零"


def _corrupt_negation_text(text: str) -> str:
    for neg in ("目前没有吃药", "近期未服用抗生素", "没有药物过敏", "暂未做过检查", "目前没有发热", "没有停用降压药"):
        if neg in text:
            pos = (
                neg.replace("目前没有吃药", "目前在吃药")
                .replace("近期未服用", "近期已服用")
                .replace("没有药物过敏", "有药物过敏")
                .replace("暂未做过", "已经做过")
                .replace("目前没有发热", "目前有发热")
                .replace("没有停用", "已经停用")
            )
            return text.replace(neg, pos, 1)
    for tok in ("没有", "不要", "切勿", "未曾", "未服", "未", "无"):
        if tok in text:
            return text.replace(tok, "", 1)
    return text


def _corrupt_medical_term_text(text: str, target_fields: Tuple[str, ...] = ()) -> str:
    replacements = [
        ("盐酸二甲双胍", "盐酸二丙双"),
        ("阿托伐他汀钙", "阿托他钙"),
        ("阿司匹林", "阿匹林"),
        ("氨氯地平", "氨地平"),
        ("硝苯地平", "硝酸地平"),
        ("美托洛尔", "美洛尔"),
        ("瑞舒伐他汀", "瑞舒他汀"),
        ("康复科", "皮肤科"),
        ("心内科", "心外科"),
        ("呼吸科", "消化科"),
        ("内分泌科", "泌尿科"),
        ("神经内科", "神经外科"),
        ("骨科", "眼科"),
    ]
    for src, dst in replacements:
        if src in text:
            return text.replace(src, dst, 1)
    for tf in target_fields:
        if len(tf) >= 2 and tf in text:
            mid = len(tf) // 2
            corrupted_tf = tf[:mid] + tf[mid + 1 :]
            if corrupted_tf:
                return text.replace(tf, corrupted_tf, 1)
    return "嗯啊" + text[2:]


def _inject_signal_fault(wav: np.ndarray, fault_kind: str) -> np.ndarray:
    x = wav.astype(np.float32, copy=True)
    if fault_kind == "silence":
        return (x * 0.015).astype(np.float32)
    if fault_kind == "clipping":
        return np.clip(x * 12.0, -0.999, 0.999).astype(np.float32)
    # trailing_abnormal: append 4.5s low-level buzz/silence so cps drops below 1.35
    tail = np.random.default_rng(77).normal(0.0, 0.002, size=int(SAMPLE_RATE * 5.0)).astype(np.float32)
    return np.concatenate([x, tail])


def _build_250_injected_suite(datasets: Dict[str, List[Phase3Sample]]) -> List[Dict[str, Any]]:
    """Construct exact 250-item suite: 100 normal + 5x30 anomaly categories."""
    clinic = datasets["clinic_medical"]
    t0_list = [s for s in clinic if s.tier == 0]
    t1_list = [s for s in clinic if s.tier == 1]
    t2_list = [s for s in clinic if s.tier == 2]

    suite: List[Dict[str, Any]] = []
    # 1. Normal 100 (30 Tier 0 + 30 Tier 1 + 40 Tier 2)
    normal_pool = (t0_list * 2)[:30] + t1_list[:30] + t2_list[:40]
    for i, sp in enumerate(normal_pool):
        suite.append({
            "case_id": f"inj_norm_{i+1:03d}",
            "category": "normal",
            "is_anomaly": False,
            "sample": sp,
            "synth_text": sp.text,
            "fault_fn": None,
        })

    # 2. Truncation 30 (Tier 2 sentences truncated at end)
    for i in range(30):
        sp = t2_list[i % len(t2_list)]
        suite.append({
            "case_id": f"inj_trunc_{i+1:03d}",
            "category": "truncation",
            "is_anomaly": True,
            "sample": sp,
            "synth_text": sp.text,
            "fault_fn": lambda w: w[: max(int(0.4 * SAMPLE_RATE), int(len(w) * 0.52))],
        })

    # 3. Numeric misread 30
    num_pool = [s for s in t2_list if s.numeric_terms] + [s for s in datasets["medical_polyphone_hard"] if s.numeric_terms]
    for i in range(30):
        sp = num_pool[i % len(num_pool)]
        suite.append({
            "case_id": f"inj_num_{i+1:03d}",
            "category": "numeric_misread",
            "is_anomaly": True,
            "sample": sp,
            "synth_text": _corrupt_numeric_text(sp.text),
            "fault_fn": None,
        })

    # 4. Negation omission 30
    neg_pool = [s for s in t2_list if s.negation_terms] + [s for s in datasets["medical_polyphone_hard"] if s.negation_terms]
    for i in range(30):
        sp = neg_pool[i % len(neg_pool)]
        suite.append({
            "case_id": f"inj_neg_{i+1:03d}",
            "category": "negation_omission",
            "is_anomaly": True,
            "sample": sp,
            "synth_text": _corrupt_negation_text(sp.text),
            "fault_fn": None,
        })

    # 5. Medical term mispronunciation 30
    med_pool = [s for s in t2_list if s.drug_terms or s.target_fields]
    for i in range(30):
        sp = med_pool[i % len(med_pool)]
        suite.append({
            "case_id": f"inj_med_{i+1:03d}",
            "category": "medical_term_error",
            "is_anomaly": True,
            "sample": sp,
            "synth_text": _corrupt_medical_term_text(sp.text, tuple(sp.target_fields)),
            "fault_fn": None,
        })

    # 6. Signal corruption 30 (10 silence + 10 clipping + 10 trailing abnormal)
    sig_faults = ["silence"] * 10 + ["clipping"] * 10 + ["trailing_abnormal"] * 10
    for i, fk in enumerate(sig_faults):
        sp = t2_list[(i * 2) % len(t2_list)]
        suite.append({
            "case_id": f"inj_sig_{i+1:03d}",
            "category": "signal_corruption",
            "sub_category": fk,
            "is_anomaly": True,
            "sample": sp,
            "synth_text": sp.text,
            "fault_fn": (lambda f=fk: (lambda w: _inject_signal_fault(w, f)))(),
        })

    return suite


def run_direction3_experiments(threads: int = 2) -> Dict[str, Any]:
    PHASE3_OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    datasets = load_phase3_datasets(auto_prepare=False)
    evaluator = DualASREvaluator(threads=threads, enable_zipformer=True, enable_sensevoice=True)
    guard = SpeechQualityGuard(evaluator=evaluator, sample_rate_tier1=0.25, max_retries=2)

    engine = create_tts_engine(backend="matcha_vocos", num_threads=threads)
    engine.warmup()

    with tempfile.TemporaryDirectory() as tmp_root:
        tmp_dir = Path(tmp_root)

        # ------------------------------------------------------------------
        # Exp 3A: 250-sample Controlled Anomaly Injection & Recovery Suite
        # ------------------------------------------------------------------
        print("[Dir3-3A] Generating 250 injected & normal audio cases...", flush=True)
        suite = _build_250_injected_suite(datasets)
        prepared_cases: List[Dict[str, Any]] = []

        # Cache clean synthesis by (synth_text, tier) to avoid duplicate TTS work across identical text
        synth_cache: Dict[str, Tuple[np.ndarray, int, float]] = {}
        for idx, item in enumerate(suite):
            sp: Phase3Sample = item["sample"]
            s_txt = item["synth_text"]
            cache_k = f"{s_txt}|{sp.action}|{sp.tier}"
            if cache_k not in synth_cache:
                w_path = tmp_dir / f"base_{idx:03d}.wav"
                res = engine.synthesize(
                    s_txt,
                    w_path,
                    mode="tn_psp_ec",
                    action=sp.action,
                    use_cache=False,
                    cacheable=False,
                    clear_speech=(sp.tier == 2),
                    trim_silence=(sp.tier == 2),
                    speech_hints=sp.speech_hints if s_txt == sp.text else None,
                    speaking_style="field_protected" if (sp.tier == 2 and s_txt == sp.text) else "default",
                )
                sr_w, pcm_w = wavfile.read(str(w_path))
                synth_cache[cache_k] = (pcm_w.astype(np.float32) / 32768.0, sr_w, res.total_ms)

            wav_arr, sr_w, synth_ms = synth_cache[cache_k]
            if item["fault_fn"] is not None:
                wav_arr = item["fault_fn"](wav_arr)

            # Evaluate initial key-field recall on raw injected audio before guard/resynthesis
            if sp.target_fields:
                hyp_init, _ = evaluator.transcribe_sensevoice(wav_arr, sr_w)
                init_recall, _ = compute_field_recall_and_ker(hyp_init, sp.target_fields)
            else:
                init_recall = 1.0 if not item["is_anomaly"] else 0.0

            prepared_cases.append({
                **item,
                "wav": wav_arr,
                "sr": sr_w,
                "init_synth_ms": synth_ms,
                "init_field_recall": init_recall,
            })

        # Pre-generate clean resynthesized recovery WAVs for flagged anomaly cases (using sp.text cleanly)
        recovery_cache: Dict[str, Tuple[np.ndarray, int, float]] = {}

        def _get_recovery(sp: Phase3Sample) -> Tuple[np.ndarray, int, float]:
            if sp.sample_id not in recovery_cache:
                rec_w = tmp_dir / f"rec_{sp.sample_id}.wav"
                r_res = engine.synthesize(
                    sp.text,
                    rec_w,
                    mode="tn_psp_ec",
                    action=sp.action,
                    pause_ms=300,
                    short_pause_ms=200,
                    use_cache=False,
                    cacheable=False,
                    clear_speech=True,
                    trim_silence=True,
                    speech_hints=sp.speech_hints,
                    speaking_style="field_protected",
                    override_speed=0.84,
                )
                sr_r, pcm_r = wavfile.read(str(rec_w))
                recovery_cache[sp.sample_id] = (pcm_r.astype(np.float32) / 32768.0, sr_r, r_res.total_ms)
            return recovery_cache[sp.sample_id]

        strategies = (
            "no_check",
            "full_check_only",
            "selective_check_only",
            "selective_check_resynth",
            "full_check_resynth",
        )
        strategy_reports: Dict[str, Any] = {}
        # Exact memoization table keyed by (wav_blake2b, sp.text, sp.action, sp.tier, policy_run_asr, use_dual_asr)
        # so identical check_wav calls across check-only and resynth strategies reuse exact results + authentic check_ms.
        check_memo: Dict[Any, Any] = {}

        def _cached_check(
            w_arr: np.ndarray,
            sr_val: int,
            sample: Phase3Sample,
            pol: str,
            *,
            dual_asr: bool,
        ) -> Any:
            if pol == "none":
                return guard.check_wav(
                    w_arr, sr_val, sample.text, policy="none", action=sample.action,
                    explicit_tier=sample.tier, speech_hints=sample.speech_hints,
                    has_correction=sample.has_correction, target_fields=sample.target_fields,
                    negation_terms=sample.negation_terms, numeric_terms=sample.numeric_terms,
                    drug_terms=sample.drug_terms, use_dual_asr=False,
                )
            w_h = hashlib.blake2b(np.asarray(w_arr, dtype=np.float32).tobytes(), digest_size=12).hexdigest()
            tier_obj = guard.classify_tier(
                sample.text, action=sample.action, speech_hints=sample.speech_hints,
                has_correction=sample.has_correction, explicit_tier=sample.tier,
            )
            # Note: signal check takes ~0.5ms; run it cleanly so Tier 0/1 signal-triggered ASR escalation is exact
            from e_module.quality_guard import check_audio_signal
            sig_probe = check_audio_signal(w_arr, sr_val, sample.text)
            will_asr = (
                (pol == "full")
                or (tier_obj == VerificationTier.TIER_2_FULL_ASR)
                or (tier_obj == VerificationTier.TIER_1_SAMPLED and guard._should_sample_tier1(sample.text, sig_probe))
                or (tier_obj == VerificationTier.TIER_0_SIGNAL_ONLY and not sig_probe.passed)
            )
            mkey = (w_h, sample.text, tier_obj.value, bool(will_asr), bool(dual_asr))
            if mkey not in check_memo:
                check_memo[mkey] = guard.check_wav(
                    w_arr, sr_val, sample.text, policy=pol, action=sample.action,
                    explicit_tier=sample.tier, speech_hints=sample.speech_hints,
                    has_correction=sample.has_correction, target_fields=sample.target_fields,
                    negation_terms=sample.negation_terms, numeric_terms=sample.numeric_terms,
                    drug_terms=sample.drug_terms, use_dual_asr=dual_asr,
                )
            return copy.deepcopy(check_memo[mkey])

        for strat in strategies:
            policy = "none" if strat == "no_check" else ("full" if strat.startswith("full") else "selective")
            do_resynth = strat.endswith("_resynth")

            cat_stats: Dict[str, Dict[str, Any]] = {}
            extra_latencies: List[float] = []
            normal_latencies: List[float] = []
            final_recalls: List[float] = []
            detected_anomalies = 0
            total_anomalies = 0
            false_alarms = 0
            total_normals = 0
            recovered_cnt = 0

            for case in prepared_cases:
                sp: Phase3Sample = case["sample"]
                cat = case["category"]
                b = cat_stats.setdefault(cat, {"total": 0, "flagged": 0, "recovered": 0, "final_recalls": []})
                b["total"] += 1

                # Enable on-demand secondary Zipformer confirmation when primary ASR flags a suspicion
                rep = _cached_check(case["wav"], case["sr"], sp, policy, dual_asr=True)
                extra_ms = rep.check_ms
                flagged = not rep.passed
                final_recall = case["init_field_recall"]

                if case["is_anomaly"]:
                    total_anomalies += 1
                    if flagged:
                        detected_anomalies += 1
                else:
                    total_normals += 1
                    if flagged:
                        false_alarms += 1

                if flagged:
                    b["flagged"] += 1
                    if do_resynth:
                        rec_wav, rec_sr, rec_synth_ms = _get_recovery(sp)
                        rec_rep = _cached_check(rec_wav, rec_sr, sp, policy, dual_asr=True)
                        extra_ms += rec_synth_ms + rec_rep.check_ms
                        if rec_rep.passed and case["is_anomaly"]:
                            recovered_cnt += 1
                            b["recovered"] += 1
                        if sp.target_fields:
                            hyp_rec = rec_rep.asr_result.hypothesis if rec_rep.asr_result else evaluator.transcribe_sensevoice(rec_wav, rec_sr)[0]
                            final_recall, _ = compute_field_recall_and_ker(hyp_rec, sp.target_fields)
                        elif rec_rep.passed:
                            final_recall = 1.0

                extra_latencies.append(extra_ms)
                if not case["is_anomaly"]:
                    normal_latencies.append(extra_ms)
                final_recalls.append(final_recall)
                b["final_recalls"].append(final_recall)

            per_cat_out = {}
            for cat, b in cat_stats.items():
                rate = round(b["flagged"] / max(b["total"], 1), 4)
                per_cat_out[cat] = {
                    "total": b["total"],
                    "flagged_count": b["flagged"],
                    "detection_or_fp_rate": rate,
                    "recovered_count": b["recovered"],
                    "recovery_rate_given_flagged": round(b["recovered"] / max(b["flagged"], 1), 4) if b["flagged"] else 0.0,
                    "final_field_recall": round(float(np.mean(b["final_recalls"])), 4),
                }

            strategy_reports[strat] = {
                "policy": policy,
                "resynthesis_enabled": do_resynth,
                "anomaly_detection_tpr": round(detected_anomalies / max(total_anomalies, 1), 4),
                "normal_false_positive_fpr": round(false_alarms / max(total_normals, 1), 4),
                "resynthesis_recovery_rate": round(recovered_cnt / max(detected_anomalies, 1), 4) if do_resynth and detected_anomalies else 0.0,
                "final_key_field_accuracy": round(float(np.mean(final_recalls)), 4),
                "mean_extra_latency_ms": round(float(np.mean(extra_latencies)), 2),
                "p90_extra_latency_ms": _pct(extra_latencies, 90),
                "normal_traffic_mean_latency_ms": round(float(np.mean(normal_latencies)), 2) if normal_latencies else 0.0,
                "normal_traffic_p90_latency_ms": _pct(normal_latencies, 90) if normal_latencies else 0.0,
                "by_category": per_cat_out,
            }
            print(
                f"  [3A] {strat:24s} TPR={strategy_reports[strat]['anomaly_detection_tpr']} "
                f"FPR={strategy_reports[strat]['normal_false_positive_fpr']} "
                f"FinalAcc={strategy_reports[strat]['final_key_field_accuracy']} "
                f"ExtraMean={strategy_reports[strat]['mean_extra_latency_ms']}ms "
                f"P90={strategy_reports[strat]['p90_extra_latency_ms']}ms",
                flush=True,
            )

        # ------------------------------------------------------------------
        # Exp 3B: Uninjected Real TTS Output Audit (Separated from Injected Suite)
        # ------------------------------------------------------------------
        print("[Dir3-3B] Auditing 150 real uninjected TTS utterances (clinic 120 + polyphone_hard 30)...", flush=True)
        real_pool = datasets["clinic_medical"] + datasets["medical_polyphone_hard"]
        flagged_rows: List[Dict[str, Any]] = []
        total_real = len(real_pool)
        signal_flagged = 0
        single_asr_flagged = 0
        dual_asr_agreed_flagged = 0
        resynth_resolved = 0

        for idx, sp in enumerate(real_pool):
            w_p = tmp_dir / f"real_{sp.sample_id}.wav"
            engine.synthesize(
                sp.text,
                w_p,
                mode="tn_psp_ec",
                action=sp.action,
                use_cache=False,
                cacheable=False,
                clear_speech=(sp.tier == 2),
                trim_silence=(sp.tier == 2),
                speech_hints=sp.speech_hints,
                speaking_style="field_protected" if sp.speech_hints else "default",
            )
            sr_r, pcm_r = wavfile.read(str(w_p))
            wav_r = pcm_r.astype(np.float32) / 32768.0

            # Run full dual-ASR audit independently for honest separation of TTS error vs ASR discrepancy
            rep_sv = guard.check_wav(
                wav_r,
                sr_r,
                sp.text,
                policy="full",
                action=sp.action,
                explicit_tier=2,
                speech_hints=sp.speech_hints,
                target_fields=sp.target_fields,
                negation_terms=sp.negation_terms,
                numeric_terms=sp.numeric_terms,
                drug_terms=sp.drug_terms,
                use_dual_asr=False,
            )
            z_txt, _ = evaluator.transcribe_zipformer(wav_r, sr_r)
            sv_txt = rep_sv.asr_result.hypothesis if rep_sv.asr_result else ""

            if not rep_sv.signal_result.passed:
                signal_flagged += 1

            if not rep_sv.passed:
                # Check whether Zipformer independently agrees on the same issue
                rep_dual = guard.check_wav(
                    wav_r,
                    sr_r,
                    sp.text,
                    policy="full",
                    action=sp.action,
                    explicit_tier=2,
                    speech_hints=sp.speech_hints,
                    target_fields=sp.target_fields,
                    negation_terms=sp.negation_terms,
                    numeric_terms=sp.numeric_terms,
                    drug_terms=sp.drug_terms,
                    use_dual_asr=True,
                )
                dual_agreed = not rep_dual.passed
                if dual_agreed:
                    dual_asr_agreed_flagged += 1
                else:
                    single_asr_flagged += 1

                # Try resynthesis on flagged real sample
                rec_w, rec_sr, _ = _get_recovery(sp)
                rep_after = guard.check_wav(
                    rec_w,
                    rec_sr,
                    sp.text,
                    policy="full",
                    action=sp.action,
                    explicit_tier=2,
                    speech_hints=sp.speech_hints,
                    target_fields=sp.target_fields,
                    negation_terms=sp.negation_terms,
                    numeric_terms=sp.numeric_terms,
                    drug_terms=sp.drug_terms,
                    use_dual_asr=True,
                )
                if rep_after.passed:
                    resynth_resolved += 1

                flagged_rows.append({
                    "sample_id": sp.sample_id,
                    "dataset": sp.dataset,
                    "tier": sp.tier,
                    "ref_text": sp.text,
                    "sensevoice_hyp": sv_txt,
                    "zipformer_hyp": z_txt,
                    "issues": "|".join(rep_sv.issues),
                    "dual_asr_agreed_error": dual_agreed,
                    "resolved_after_resynth": rep_after.passed,
                    "manual_review_status": "PENDING_HUMAN_REVIEW",
                })

        review_csv = PHASE3_OUT_DIR / "real_tts_flagged_review.csv"
        with review_csv.open("w", encoding="utf-8-sig", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "sample_id",
                    "dataset",
                    "tier",
                    "ref_text",
                    "sensevoice_hyp",
                    "zipformer_hyp",
                    "issues",
                    "dual_asr_agreed_error",
                    "resolved_after_resynth",
                    "manual_review_status",
                ],
            )
            writer.writeheader()
            for row in flagged_rows:
                writer.writerow(row)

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
        "exp3a_injected_suite": {
            "total_cases": 250,
            "category_counts": {
                "normal": 100,
                "truncation": 30,
                "numeric_misread": 30,
                "negation_omission": 30,
                "medical_term_error": 30,
                "signal_corruption": 30,
            },
            "strategies": strategy_reports,
        },
        "exp3b_real_uninjected_audit": {
            "note": "Strictly separated from synthetic anomaly injection; distinguishes dual-ASR confirmed TTS anomalies from single-ASR transcription disagreements.",
            "total_samples": total_real,
            "signal_flagged_count": signal_flagged,
            "single_asr_disagreement_count": single_asr_flagged,
            "dual_asr_agreed_error_count": dual_asr_agreed_flagged,
            "total_flagged_count": len(flagged_rows),
            "resynth_resolved_count": resynth_resolved,
            "review_csv": str(review_csv),
            "flagged_samples": flagged_rows[:25],
        },
    }

    json_out = PHASE3_OUT_DIR / "exp3_quality_guard.json"
    md_out = PHASE3_OUT_DIR / "exp3_quality_guard.md"
    json_out.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    md_out.write_text(_render_markdown(report), encoding="utf-8")
    return report


def _render_markdown(report: Dict[str, Any]) -> str:
    p = report["platform"]
    lines = [
        f"# 方向 03：面向医疗信息的语音质量自检与闭环纠错实验报告（{p['system']} / {p['machine']}）",
        "",
        "## 3A. 受控异常注入与重合成恢复实验（N=250：正常 100 + 五类异常各 30）",
        "",
        "| 核验策略 | 异常检出率 (TPR) | 正常误报率 (FPR) | 重合成恢复率 | 关键字段最终正确率 | 全量均延迟 (ms) | 全量 P90 (ms) | 正常流量均延迟 (ms) | 正常流量 P90 (ms) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for s_name, st in report["exp3a_injected_suite"]["strategies"].items():
        lines.append(
            f"| `{s_name}` | {st['anomaly_detection_tpr']} | {st['normal_false_positive_fpr']} | "
            f"{st['resynthesis_recovery_rate']} | {st['final_key_field_accuracy']} | "
            f"{st['mean_extra_latency_ms']} | {st['p90_extra_latency_ms']} | "
            f"{st['normal_traffic_mean_latency_ms']} | {st['normal_traffic_p90_latency_ms']} |"
        )

    sel = report["exp3a_injected_suite"]["strategies"]["selective_check_resynth"]["by_category"]
    lines.extend([
        "",
        "### 选择性核验 + 重合成 (`selective_check_resynth`) 各类别细则",
        "",
        "| 异常类别 | 样本数 | 检出 / 误报率 | 重合成恢复率 | 最终关键字段正确率 |",
        "| :--- | ---: | ---: | ---: | ---: |",
    ])
    for cat, info in sel.items():
        lines.append(
            f"| `{cat}` | {info['total']} | {info['detection_or_fp_rate']} | "
            f"{info['recovery_rate_given_flagged']} | {info['final_field_recall']} |"
        )

    r3b = report["exp3b_real_uninjected_audit"]
    lines.extend([
        "",
        "## 3B. 真实未注入 TTS 合成音频独立审计（N=150：临床 120 + 多音字困难集 30，与 3A 严格分离）",
        "",
        f"- 审计样本总数：`{r3b['total_samples']}`",
        f"- 信号层标疑数：`{r3b['signal_flagged_count']}`",
        f"- **双 ASR 一致判错（高置信真实 TTS/发音缺陷）**：`{r3b['dual_asr_agreed_error_count']}`",
        f"- **单 ASR 转写偏差（需人工复核界定）**：`{r3b['single_asr_disagreement_count']}`",
        f"- 局部重合成后通过双 ASR 核验数：`{r3b['resynth_resolved_count']} / {r3b['total_flagged_count']}`",
        f"- 人工听审复核清单已导出至：`{r3b['review_csv']}`",
        "",
    ])
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 3 Direction 03 quality guard experiments.")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)
    rep = run_direction3_experiments(threads=args.threads)
    print(f"Direction 03 complete in {rep['platform']['elapsed_s']}s -> {PHASE3_OUT_DIR / 'exp3_quality_guard.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
