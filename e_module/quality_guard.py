"""Medical TTS-ASR closed-loop quality guard, selective tiered verification, and local resynthesis."""

from __future__ import annotations

import hashlib
import re
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from pypinyin import Style, lazy_pinyin
from scipy.io import wavfile

from e_module.config import SAMPLE_RATE
from e_module.dual_asr_eval import (
    DualASREvaluator,
    _match_term,
    clean_for_cer,
    compute_cer,
    compute_field_recall_and_ker,
    compute_term_accuracy,
)
from e_module.tts_frontend import build_hint_aware_segments, normalize_text

_NEGATION_EXTRACT_RE = re.compile(r"(没有|未服用|未服|未曾|切勿|不要|不能|无药物过敏|否认|尚未|无|未)")
_NUMERIC_EXTRACT_RE = re.compile(
    r"([零一二三四五六七八九十两百千\d]+(?:月|日|号|点半|点一刻|点|分|天|周|个月|年|次|片|粒|毫克|毫升|度[零一二三四五六七八九\d]*))"
)
_DRUG_EXTRACT_RE = re.compile(
    r"(?:盐酸二甲双胍|阿司匹林肠溶片|阿司匹林|氨氯地平|苯磺酸氨氯地平片|阿托伐他汀钙片|阿托伐他汀钙|硝苯地平控释片|硝苯地平|美托洛尔|瑞舒伐他汀钙|硫酸氢氯吡格雷片|左氧氟沙星滴眼液|头孢克肟胶囊|阿莫西林|青霉素|降压药|降糖药)"
)


class VerificationTier(str, Enum):
    TIER_0_SIGNAL_ONLY = "tier_0_signal_only"
    TIER_1_SAMPLED = "tier_1_sampled"
    TIER_2_FULL_ASR = "tier_2_full_asr"


@dataclass
class RiskWeights:
    negation_weight: float = 3.0
    numeric_weight: float = 2.5
    drug_weight: float = 2.0
    general_char_weight: float = 1.0


@dataclass
class SignalCheckResult:
    passed: bool
    issues: List[str]
    duration_s: float
    active_rms: float
    active_ratio: float
    clipping_rate: float
    chars_per_sec: float
    tail_drop_ratio: float


@dataclass
class ASRVerifyResult:
    passed: bool
    hypothesis: str
    cer: float
    field_recall: float
    negation_acc: Optional[float]
    numeric_acc: Optional[float]
    drug_acc: Optional[float]
    weighted_error_score: float
    issues: List[str]
    homophone_warnings: List[str]


@dataclass
class GuardReport:
    passed: bool
    tier: VerificationTier
    ran_asr: bool
    signal_result: SignalCheckResult
    asr_result: Optional[ASRVerifyResult]
    issues: List[str]
    check_ms: float
    retry_count: int = 0
    recovered: bool = False
    needs_clarification: bool = False
    record_mutated: bool = False  # E module must NEVER mutate patient clinical records

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": self.passed,
            "tier": self.tier.value,
            "ran_asr": self.ran_asr,
            "signal_result": asdict(self.signal_result),
            "asr_result": asdict(self.asr_result) if self.asr_result is not None else None,
            "issues": list(self.issues),
            "check_ms": self.check_ms,
            "retry_count": self.retry_count,
            "recovered": self.recovered,
            "needs_clarification": self.needs_clarification,
            "record_mutated": self.record_mutated,
        }


def _pinyin_syllables(text: str, with_tone: bool = False) -> List[str]:
    clean = re.sub(r"[^\u4e00-\u9fff]+", "", text)
    if not clean:
        return []
    style = Style.TONE3 if with_tone else Style.NORMAL
    return [s.lower() for s in lazy_pinyin(clean, style=style, neutral_tone_with_five=True) if s.strip()]


def _pinyin_match(term: str, hyp_text: str) -> bool:
    """Check whether a medical term matches phonetically (toneless pinyin subsequence) in ASR output."""
    t_py = _pinyin_syllables(term, with_tone=False)
    h_py = _pinyin_syllables(hyp_text, with_tone=False)
    if not t_py or len(t_py) > len(h_py):
        return False
    n = len(t_py)
    for i in range(len(h_py) - n + 1):
        if h_py[i : i + n] == t_py:
            return True
    return False


def extract_medical_verification_targets(
    ref_text: str,
    speech_hints: Optional[Dict[str, Any]] = None,
    target_fields: Sequence[str] = (),
    negation_terms: Sequence[str] = (),
    numeric_terms: Sequence[str] = (),
    drug_terms: Sequence[str] = (),
) -> Dict[str, List[str]]:
    """Infer critical verification slots automatically if explicit metadata is omitted."""
    norm, _, _ = normalize_text(ref_text)
    negs = list(negation_terms) or list(dict.fromkeys(_NEGATION_EXTRACT_RE.findall(ref_text)))
    nums = list(numeric_terms) or list(dict.fromkeys(_NUMERIC_EXTRACT_RE.findall(norm) + _NUMERIC_EXTRACT_RE.findall(ref_text)))
    drugs = list(drug_terms) or list(dict.fromkeys(_DRUG_EXTRACT_RE.findall(ref_text)))
    fields = list(target_fields)
    if not fields and isinstance(speech_hints, dict):
        for kf in speech_hints.get("key_fields") or []:
            if isinstance(kf, dict) and kf.get("spoken_text"):
                fields.append(str(kf["spoken_text"]))
    return {
        "target_fields": list(dict.fromkeys(fields)),
        "negation_terms": list(dict.fromkeys(negs)),
        "numeric_terms": list(dict.fromkeys(nums)),
        "drug_terms": list(dict.fromkeys(drugs)),
    }


def check_audio_signal(
    wav: np.ndarray,
    sr: int,
    ref_text: str,
    expected_pause_ms: float = 0.0,
) -> SignalCheckResult:
    """Fast (<3 ms) signal-level integrity check for silence, clipping, abnormal duration, and truncation."""
    if wav.size < int(0.05 * sr):
        return SignalCheckResult(
            passed=False,
            issues=["silence_abnormal:empty_or_too_short"],
            duration_s=round(wav.size / max(sr, 1), 4),
            active_rms=0.0,
            active_ratio=0.0,
            clipping_rate=0.0,
            chars_per_sec=0.0,
            tail_drop_ratio=0.0,
        )

    x = wav.astype(np.float64)
    dur_s = float(len(x) / sr)
    peak = float(np.max(np.abs(x)))
    clip_rate = float(np.mean(np.abs(x) >= 0.985))

    frame_len = max(16, int(0.020 * sr))
    hop = max(8, int(0.010 * sr))
    n_frames = max(1, (len(x) - frame_len) // hop + 1)
    frames = np.lib.stride_tricks.sliding_window_view(x, frame_len)[::hop]
    rms_frames = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    active_thresh = max(0.008, 0.06 * peak)
    active_mask = rms_frames >= active_thresh
    active_ratio = float(np.mean(active_mask))
    active_rms = float(np.mean(rms_frames[active_mask])) if np.any(active_mask) else float(np.mean(rms_frames))

    issues: List[str] = []
    if peak < 0.020 or active_rms < 0.010 or active_ratio < 0.12:
        issues.append("silence_abnormal")

    if clip_rate > 0.004:
        issues.append("clipping_distortion")

    n_chars = max(1, len(clean_for_cer(ref_text)))
    net_speech_s = max(0.08, dur_s - (expected_pause_ms / 1000.0))
    cps = n_chars / net_speech_s
    if cps < 1.35:
        issues.append("abnormal_trailing_or_slow")
    elif cps > 11.5 or (n_chars >= 6 and dur_s < 0.45):
        issues.append("abnormal_short_truncation")

    # Catch prolonged dead/buzz tails even on long utterances where whole-clip CPS stays >= 1.35
    speech_thresh = max(0.015, 0.12 * peak)
    strong_frames = np.where(rms_frames >= speech_thresh)[0]
    if strong_frames.size > 0:
        last_active_end_s = float(min(len(x), int(strong_frames[-1]) * hop + frame_len) / sr)
        trailing_low_energy_s = dur_s - last_active_end_s
        if trailing_low_energy_s > 1.8 and "abnormal_trailing_or_slow" not in issues:
            issues.append("abnormal_trailing_or_slow")

    # Tail truncation heuristic: detect abrupt high-energy ending in the final 40 ms
    tail_win = min(len(x), int(0.040 * sr))
    tail_rms = float(np.sqrt(np.mean(x[-tail_win:] ** 2) + 1e-12))
    tail_drop_ratio = tail_rms / max(active_rms, 1e-6)
    if tail_drop_ratio > 0.72 and n_chars >= 4:
        issues.append("suspected_tail_truncation")

    return SignalCheckResult(
        passed=(len(issues) == 0),
        issues=issues,
        duration_s=round(dur_s, 4),
        active_rms=round(active_rms, 4),
        active_ratio=round(active_ratio, 4),
        clipping_rate=round(clip_rate, 6),
        chars_per_sec=round(cps, 2),
        tail_drop_ratio=round(tail_drop_ratio, 3),
    )


def verify_medical_utterance(
    wav: np.ndarray,
    sr: int,
    ref_text: str,
    evaluator: DualASREvaluator,
    *,
    use_dual_asr: bool = False,
    weights: Optional[RiskWeights] = None,
    speech_hints: Optional[Dict[str, Any]] = None,
    target_fields: Sequence[str] = (),
    negation_terms: Sequence[str] = (),
    numeric_terms: Sequence[str] = (),
    drug_terms: Sequence[str] = (),
) -> ASRVerifyResult:
    """Perform weighted clinical keyword and text integrity verification via offline ASR."""
    w_cfg = weights or RiskWeights()
    targets = extract_medical_verification_targets(
        ref_text,
        speech_hints=speech_hints,
        target_fields=target_fields,
        negation_terms=negation_terms,
        numeric_terms=numeric_terms,
        drug_terms=drug_terms,
    )

    # Primary ASR pass (SenseVoice fast CTC, fallback to Zipformer)
    if evaluator.sensevoice is not None:
        hyp_primary, _ = evaluator.transcribe_sensevoice(wav, sr)
    else:
        hyp_primary, _ = evaluator.transcribe_zipformer(wav, sr)

    def _check_single_hyp(hyp: str) -> Tuple[float, float, Optional[float], Optional[float], Optional[float], float, List[str], List[str]]:
        ref_c = clean_for_cer(ref_text)
        hyp_c = clean_for_cer(hyp)
        cer = compute_cer(ref_text, hyp)
        recall, _ = compute_field_recall_and_ker(hyp, targets["target_fields"])
        neg_acc = compute_term_accuracy(hyp, targets["negation_terms"], is_negation=True)
        num_acc = compute_term_accuracy(hyp, targets["numeric_terms"], is_negation=False)
        drug_acc = compute_term_accuracy(hyp, targets["drug_terms"], is_negation=False)

        issues: List[str] = []
        homophones: List[str] = []
        weighted_err = cer * w_cfg.general_char_weight

        # Explicit negation polarity-flip check (e.g. 没有吃药 -> 在吃药, 暂未做过 -> 已经做过)
        polarity_pairs = (
            ("没有吃药", "在吃药", ("没有", "没", "未")),
            ("未服用", "已服用", ("未", "没有", "没")),
            ("没有药物过敏", "有药物过敏", ("没有", "无", "未")),
            ("暂未做过", "已经做过", ("暂未", "未", "没有", "没")),
            ("没有停用", "已经停用", ("没有", "未", "没")),
            ("没有发热", "有发热", ("没有", "无", "未")),
        )
        polarity_flipped = False
        for neg_pat, aff_pat, cues in polarity_pairs:
            if neg_pat in ref_text and aff_pat in hyp and not any(c in hyp for c in cues):
                polarity_flipped = True
                break
        if polarity_flipped:
            issues.append("negation_polarity_flip")
            weighted_err += w_cfg.negation_weight
        elif neg_acc is not None and neg_acc < 1.0:
            issues.append("negation_omission")
            weighted_err += (1.0 - neg_acc) * w_cfg.negation_weight

        if num_acc is not None and num_acc < 1.0:
            issues.append("numeric_mismatch")
            weighted_err += (1.0 - num_acc) * w_cfg.numeric_weight

        if drug_acc is not None and drug_acc < 1.0:
            missing_drugs = [d for d in targets["drug_terms"] if not _match_term(d, hyp, hyp_c)]
            real_miss = []
            for d in missing_drugs:
                if _pinyin_match(d, hyp):
                    homophones.append(f"drug_homophone:{d}")
                else:
                    real_miss.append(d)
            if real_miss:
                issues.append(f"medical_term_error:{','.join(real_miss)}")
                weighted_err += (len(real_miss) / max(len(targets["drug_terms"]), 1)) * w_cfg.drug_weight

        # Also check clinical target_fields (departments, symptoms, etc.) not covered by drug/negation/numeric slots
        covered_slots = set(targets["drug_terms"]) | set(targets["negation_terms"]) | set(targets["numeric_terms"])
        uncovered_fields = [tf for tf in targets["target_fields"] if tf not in covered_slots]
        if uncovered_fields:
            real_field_miss = []
            for tf in uncovered_fields:
                if _match_term(tf, hyp, hyp_c):
                    continue
                # Handle non-contiguous abbreviated targets like '没有心脏手术' in '也没有做过心脏手术'
                matched_split = False
                if tf not in ref_text:
                    for cue in ("没有", "未", "切勿", "不要"):
                        if tf.startswith(cue) and len(tf) > len(cue) + 1:
                            tail = tf[len(cue) :]
                            if cue in ref_text and tail in ref_text:
                                tail_ok = _match_term(tail, hyp, hyp_c) or _pinyin_match(tail, hyp)
                                cue_ok = compute_term_accuracy(hyp, [cue], is_negation=True) == 1.0
                                if tail_ok and cue_ok:
                                    matched_split = True
                                    break
                if matched_split:
                    continue
                norm_tf, _, _ = normalize_text(tf)
                if _pinyin_match(tf, hyp) or _pinyin_match(norm_tf, hyp):
                    homophones.append(f"field_homophone:{tf}")
                else:
                    real_field_miss.append(tf)
            if real_field_miss:
                issues.append(f"key_field_mismatch:{','.join(real_field_miss)}")
                weighted_err += (len(real_field_miss) / max(len(targets["target_fields"]), 1)) * w_cfg.drug_weight

        # Check severe tail truncation (last 2+ Chinese chars omitted and high CER)
        if len(ref_c) >= 6 and len(hyp_c) <= max(2, int(len(ref_c) * 0.65)):
            issues.append("asr_severe_truncation")
            weighted_err += 1.5
        elif cer > 0.45 and recall < 0.75:
            issues.append("high_cer_field_loss")
            weighted_err += 1.2

        return cer, recall, neg_acc, num_acc, drug_acc, round(weighted_err, 3), issues, homophones

    cer, recall, neg_acc, num_acc, drug_acc, w_err, issues, homophones = _check_single_hyp(hyp_primary)
    chosen_hyp = hyp_primary

    # On-demand dual-ASR consensus: only invoke Zipformer when primary ASR flags a suspicion,
    # keeping normal-traffic overhead minimal while filtering single-ASR false alarms.
    if issues and use_dual_asr and evaluator.zipformer is not None and evaluator.sensevoice is not None:
        hyp_secondary, _ = evaluator.transcribe_zipformer(wav, sr)
        if hyp_secondary:
            cer2, rec2, neg2, num2, drug2, w_err2, issues2, homo2 = _check_single_hyp(hyp_secondary)
            if not issues2 and "negation_polarity_flip" not in issues:
                chosen_hyp = hyp_secondary
                cer, recall, neg_acc, num_acc, drug_acc, w_err, issues, homophones = (
                    cer2,
                    rec2,
                    neg2,
                    num2,
                    drug2,
                    w_err2,
                    issues2,
                    homo2 + [f"primary_asr_disagreed:{hyp_primary}"],
                )

    return ASRVerifyResult(
        passed=(len(issues) == 0),
        hypothesis=chosen_hyp,
        cer=cer,
        field_recall=recall,
        negation_acc=neg_acc,
        numeric_acc=num_acc,
        drug_acc=drug_acc,
        weighted_error_score=w_err,
        issues=issues,
        homophone_warnings=homophones,
    )


class SpeechQualityGuard:
    """Three-tier selective TTS quality verification and local-segment resynthesis controller."""

    def __init__(
        self,
        evaluator: Optional[DualASREvaluator] = None,
        sample_rate_tier1: float = 0.25,
        max_retries: int = 2,
        weights: Optional[RiskWeights] = None,
    ) -> None:
        self.evaluator = evaluator
        self.sample_rate_tier1 = float(sample_rate_tier1)
        self.max_retries = int(max_retries)
        self.weights = weights or RiskWeights()

    @staticmethod
    def classify_tier(
        text: str,
        action: Optional[str] = None,
        speech_hints: Optional[Dict[str, Any]] = None,
        has_correction: bool = False,
        explicit_tier: Optional[int] = None,
    ) -> VerificationTier:
        if explicit_tier is not None:
            if explicit_tier <= 0:
                return VerificationTier.TIER_0_SIGNAL_ONLY
            if explicit_tier == 1:
                return VerificationTier.TIER_1_SAMPLED
            return VerificationTier.TIER_2_FULL_ASR

        if has_correction or action in ("confirm", "restate_confirm", "faq_resume_confirm", "retry_save"):
            return VerificationTier.TIER_2_FULL_ASR
        if isinstance(speech_hints, dict) and speech_hints.get("key_fields"):
            return VerificationTier.TIER_2_FULL_ASR
        if _NEGATION_EXTRACT_RE.search(text) or _DRUG_EXTRACT_RE.search(text) or _NUMERIC_EXTRACT_RE.search(text):
            return VerificationTier.TIER_2_FULL_ASR
        if action in ("greeting", "prompt", "done", "cancel"):
            return VerificationTier.TIER_0_SIGNAL_ONLY
        return VerificationTier.TIER_1_SAMPLED

    def _should_sample_tier1(self, text: str, sig: SignalCheckResult) -> bool:
        if not sig.passed or sig.chars_per_sec < 2.0 or sig.chars_per_sec > 8.5 or sig.tail_drop_ratio > 0.55:
            return True
        digest = int(hashlib.sha1(text.encode("utf-8")).hexdigest()[:8], 16)
        return (digest % 100) < int(round(self.sample_rate_tier1 * 100))

    def check_wav(
        self,
        wav: np.ndarray,
        sr: int,
        ref_text: str,
        *,
        policy: str = "selective",  # "none" | "selective" | "full"
        action: Optional[str] = None,
        explicit_tier: Optional[int] = None,
        speech_hints: Optional[Dict[str, Any]] = None,
        has_correction: bool = False,
        expected_pause_ms: float = 0.0,
        target_fields: Sequence[str] = (),
        negation_terms: Sequence[str] = (),
        numeric_terms: Sequence[str] = (),
        drug_terms: Sequence[str] = (),
        use_dual_asr: bool = False,
    ) -> GuardReport:
        t0 = time.perf_counter()
        tier = self.classify_tier(
            ref_text,
            action=action,
            speech_hints=speech_hints,
            has_correction=has_correction,
            explicit_tier=explicit_tier,
        )
        if policy == "none":
            return GuardReport(
                passed=True,
                tier=tier,
                ran_asr=False,
                signal_result=SignalCheckResult(True, [], round(len(wav) / max(sr, 1), 4), 0.1, 0.8, 0.0, 4.0, 0.1),
                asr_result=None,
                issues=[],
                check_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                record_mutated=False,
            )

        sig_res = check_audio_signal(wav, sr, ref_text, expected_pause_ms=expected_pause_ms)
        run_asr = False
        if self.evaluator is not None:
            if policy == "full":
                run_asr = True
            elif policy == "selective":
                if tier == VerificationTier.TIER_2_FULL_ASR:
                    run_asr = True
                elif tier == VerificationTier.TIER_1_SAMPLED and self._should_sample_tier1(ref_text, sig_res):
                    run_asr = True
                elif tier == VerificationTier.TIER_0_SIGNAL_ONLY and not sig_res.passed:
                    run_asr = True

        asr_res: Optional[ASRVerifyResult] = None
        if run_asr and self.evaluator is not None:
            asr_res = verify_medical_utterance(
                wav,
                sr,
                ref_text,
                self.evaluator,
                use_dual_asr=use_dual_asr,
                weights=self.weights,
                speech_hints=speech_hints,
                target_fields=target_fields,
                negation_terms=negation_terms,
                numeric_terms=numeric_terms,
                drug_terms=drug_terms,
            )

        all_issues = list(sig_res.issues)
        if asr_res is not None:
            for iss in asr_res.issues:
                if iss not in all_issues:
                    all_issues.append(iss)

        passed = sig_res.passed and (asr_res.passed if asr_res is not None else True)
        return GuardReport(
            passed=passed,
            tier=tier,
            ran_asr=run_asr,
            signal_result=sig_res,
            asr_result=asr_res,
            issues=all_issues,
            check_ms=round((time.perf_counter() - t0) * 1000.0, 2),
            record_mutated=False,
        )

    def synthesize_with_guard(
        self,
        engine: Any,
        text: str,
        out_wav: Path,
        *,
        policy: str = "selective",
        action: Optional[str] = None,
        explicit_tier: Optional[int] = None,
        speech_hints: Optional[Dict[str, Any]] = None,
        has_correction: bool = False,
        target_fields: Sequence[str] = (),
        negation_terms: Sequence[str] = (),
        numeric_terms: Sequence[str] = (),
        drug_terms: Sequence[str] = (),
        fallback_engine: Optional[Any] = None,
    ) -> Tuple[Any, GuardReport]:
        """Synthesize reply, run tiered verification, and selectively resynthesize on failure."""
        res = engine.synthesize(
            text,
            out_wav,
            mode="tn_psp_ec",
            action=action,
            use_cache=False,
            cacheable=False,
            clear_speech=True,
            trim_silence=True,
            speech_hints=speech_hints,
            speaking_style="field_protected" if speech_hints else "default",
        )
        sr, pcm = wavfile.read(str(out_wav))
        wav_f = pcm.astype(np.float32) / 32768.0
        report = self.check_wav(
            wav_f,
            sr,
            text,
            policy=policy,
            action=action,
            explicit_tier=explicit_tier,
            speech_hints=speech_hints,
            has_correction=has_correction,
            target_fields=target_fields,
            negation_terms=negation_terms,
            numeric_terms=numeric_terms,
            drug_terms=drug_terms,
            use_dual_asr=True,
        )
        if report.passed or policy == "none":
            return res, report

        # Selective resynthesis retries: slow down + stronger pause + fallback engine on last retry
        for attempt in range(1, self.max_retries + 1):
            cur_eng = fallback_engine if (attempt == self.max_retries and fallback_engine is not None) else engine
            retry_speed = 0.84 if attempt == 1 else 0.76
            res = cur_eng.synthesize(
                text,
                out_wav,
                mode="tn_psp_ec",
                action=action,
                pause_ms=300,
                short_pause_ms=200,
                use_cache=False,
                cacheable=False,
                clear_speech=True,
                trim_silence=True,
                speech_hints=speech_hints,
                speaking_style="field_protected",
                override_speed=retry_speed,
            )
            sr, pcm = wavfile.read(str(out_wav))
            wav_f = pcm.astype(np.float32) / 32768.0
            new_rep = self.check_wav(
                wav_f,
                sr,
                text,
                policy=policy,
                action=action,
                explicit_tier=explicit_tier,
                speech_hints=speech_hints,
                has_correction=has_correction,
                target_fields=target_fields,
                negation_terms=negation_terms,
                numeric_terms=numeric_terms,
                drug_terms=drug_terms,
                use_dual_asr=True,
            )
            new_rep.retry_count = attempt
            if new_rep.passed:
                new_rep.recovered = True
                return res, new_rep
            report = new_rep

        # Exceeded retry cap: keep original text intact and request clarification (never mutate patient records)
        report.retry_count = self.max_retries
        report.recovered = False
        report.needs_clarification = True
        report.record_mutated = False
        return res, report
