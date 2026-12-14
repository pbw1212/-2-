"""Dual independent ASR evaluator (Zipformer RNN-T + SenseVoice CTC) and medical metrics."""

from __future__ import annotations

import concurrent.futures
import queue
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal
from scipy.io import wavfile

from e_module.clear_speech import measure_clarity_band_ratio_db
from e_module.config import PROJECT_ROOT
from e_module.fetch_models import SHERPA_MODELS_DIR
from e_module.tts_frontend import normalize_text

SENSEVOICE_DIR = SHERPA_MODELS_DIR / "sherpa-onnx-sense-voice-zh-en-ja-ko-yue-int8-2024-07-17"

_PUNCT_SPACE_RE = re.compile(r"[\s，。？！、；：“”‘’（）()\[\],.?!;:\"'—…·\-]+")
_SENSEVOICE_TAG_RE = re.compile(r"<\|[^|]+\|>")

_NUMBER_SPOKEN_VARIANTS: Dict[str, Tuple[str, ...]] = {
    "0": ("0", "零"),
    "1": ("1", "一", "幺"),
    "2": ("2", "二", "两"),
    "3": ("3", "三"),
    "4": ("4", "四"),
    "5": ("5", "五"),
    "6": ("6", "六"),
    "7": ("7", "七"),
    "8": ("8", "八"),
    "9": ("9", "九"),
    "10": ("10", "十"),
    "12": ("12", "十二"),
    "14": ("14", "十四"),
    "15": ("15", "十五"),
    "20": ("20", "二十"),
    "30": ("30", "三十"),
}

_NEGATION_EQUIV = (
    ("没有", ("没有", "没", "未", "无", "不", "切勿")),
    ("未", ("未", "没有", "没", "无")),
    ("不要", ("不要", "别", "切勿", "勿", "不能", "不")),
    ("切勿", ("切勿", "不要", "勿", "不能")),
    ("否认", ("否认", "没有", "无", "不承认")),
    ("无", ("无", "没有", "未", "没")),
    ("尚未", ("尚未", "还没", "还没有", "未")),
)


def resample_to_16k(wav: np.ndarray, sr: int) -> np.ndarray:
    if wav.size == 0:
        return np.zeros(0, dtype=np.float32)
    x = wav.astype(np.float64)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    if sr != 16000:
        from math import gcd

        g = gcd(int(sr), 16000)
        x = signal.resample_poly(x, 16000 // g, int(sr) // g)
    return x.astype(np.float32)


def clean_for_cer(text: str) -> str:
    """Normalize text for Mandarin CER calculation (keep Chinese, digits, letters; unify digits via normalize_text)."""
    if not text or not text.strip():
        return ""
    clean = _SENSEVOICE_TAG_RE.sub("", text)
    norm, _, _ = normalize_text(clean)
    norm = _PUNCT_SPACE_RE.sub("", norm).lower()
    return norm


def _char_edit_distance(ref: str, hyp: str) -> int:
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        r_ch = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if r_ch == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_cer(ref_text: str, hyp_text: str) -> float:
    ref_c = clean_for_cer(ref_text)
    hyp_c = clean_for_cer(hyp_text)
    if not ref_c:
        return 0.0 if not hyp_c else 1.0
    dist = _char_edit_distance(ref_c, hyp_c)
    return round(min(1.5, dist / len(ref_c)), 4)


def _match_term(term: str, hyp_raw: str, hyp_clean: str) -> bool:
    t_clean = clean_for_cer(term)
    if not t_clean:
        return True
    if term in hyp_raw or t_clean in hyp_clean:
        return True
    # Also check digit-vs-Chinese equivalence for numbers/times
    if term in _NUMBER_SPOKEN_VARIANTS:
        if any(v in hyp_raw or v in hyp_clean for v in _NUMBER_SPOKEN_VARIANTS[term]):
            return True

    # Handle HH:MM where normalize_text auto-prepends "上午"/"下午" (e.g. "08:05到11:30" -> hyp omits second "上午")
    if re.match(r"^\d{1,2}:\d{2}$", term.strip()):
        t_core = re.sub(r"^(?:上午|下午|凌晨|晚上)", "", t_clean)
        hhmm_cands = [t_core]
        if "零五分" in t_core:
            hhmm_cands.append(t_core.replace("零五分", "零五"))
        if "十五分" in t_core:
            hhmm_cands.extend([t_core.replace("十五分", "十五"), t_core.replace("十五分", "一刻")])
        if "两点" in t_core:
            hhmm_cands.append(t_core.replace("两点", "二点"))
        for cand in hhmm_cands:
            if not cand:
                continue
            pos = hyp_clean.find(cand)
            if pos >= 0:
                # Ensure "八点" does not match "八点半" or "八点十五"
                after = hyp_clean[pos + len(cand) : pos + len(cand) + 1]
                if not cand.endswith(("半", "刻", "分")) and after in ("半", "一", "二", "三", "四", "五", "零", "十"):
                    continue
                return True

    # Handle common Chinese time variants (14:30 <-> 十四点三十 / 两点半)
    alt = t_clean.replace("十四点三十", "两点半").replace("十三点三十", "一点半").replace("十点零零", "十点")
    if alt in hyp_clean:
        return True

    # Standard 二/两 interchange in durations/ranges/times (never blurring distinct numbers)
    for src, dst in (("两点", "二点"), ("两周", "二周"), ("一到两", "一到二"), ("一到二", "一到两")):
        if src in t_clean and t_clean.replace(src, dst) in hyp_clean:
            return True
    return False


def compute_field_recall_and_ker(
    hyp_text: str,
    target_fields: Sequence[str],
) -> Tuple[float, float]:
    if not target_fields:
        return 1.0, 0.0
    hyp_clean = clean_for_cer(hyp_text)
    hits = sum(1 for tf in target_fields if _match_term(tf, hyp_text, hyp_clean))
    recall = hits / len(target_fields)
    return round(recall, 4), round(1.0 - recall, 4)


def compute_term_accuracy(
    hyp_text: str,
    terms: Sequence[str],
    is_negation: bool = False,
) -> Optional[float]:
    if not terms:
        return None
    hyp_clean = clean_for_cer(hyp_text)
    hits = 0
    for term in terms:
        if _match_term(term, hyp_text, hyp_clean):
            hits += 1
            continue
        if is_negation:
            matched_neg = False
            for cue, eqs in _NEGATION_EQUIV:
                if cue in term and any(eq in hyp_clean or eq in hyp_text for eq in eqs):
                    # Verify the negated target noun/verb root is also present if term is multi-char
                    tail = clean_for_cer(term.replace(cue, ""))
                    if not tail or tail[:2] in hyp_clean or tail in hyp_clean:
                        matched_neg = True
                        break
            if matched_neg:
                hits += 1
    return round(hits / len(terms), 4)


def compute_audio_signal_stats(wav: np.ndarray, sr: int) -> Dict[str, Any]:
    if wav.size == 0:
        return {
            "duration_s": 0.0,
            "active_rms_dbfs": -99.0,
            "peak_abs": 0.0,
            "clipping_rate": 0.0,
            "clarity_band_db": -99.0,
        }
    x = wav.astype(np.float64)
    peak = float(np.max(np.abs(x)))
    clip_rate = float(np.mean(np.abs(x) >= 0.985))
    active = x[np.abs(x) > 0.01 * max(peak, 1e-6)]
    if active.size == 0:
        active = x
    rms = float(np.sqrt(np.mean(active * active) + 1e-12))
    rms_dbfs = round(20.0 * float(np.log10(max(rms, 1e-9))), 2)
    return {
        "duration_s": round(float(len(x) / sr), 4),
        "active_rms_dbfs": rms_dbfs,
        "peak_abs": round(peak, 4),
        "clipping_rate": round(clip_rate, 6),
        "clarity_band_db": measure_clarity_band_ratio_db(x.astype(np.float32), sr=sr),
    }


class DualASREvaluator:
    """Runs two architecturally independent offline ASRs: Zipformer (RNN-T) + SenseVoice (CTC)."""

    def __init__(
        self,
        threads: int = 2,
        enable_zipformer: bool = True,
        enable_sensevoice: bool = True,
    ) -> None:
        self.threads = int(threads)
        self.zipformer = None
        self.sensevoice = None
        self._worker_pool: Optional[queue.Queue[Tuple[Any, Any]]] = None
        self._worker_pool_cfg: Optional[Tuple[int, bool, bool]] = None

        if enable_zipformer:
            a_pkg = PROJECT_ROOT / "a_module"
            if str(a_pkg) not in sys.path:
                sys.path.insert(0, str(a_pkg))
            try:
                from module_a.asr import DEFAULT_ASR_MODEL, Zipformer

                if (DEFAULT_ASR_MODEL / "encoder.int8.onnx").is_file():
                    self.zipformer = Zipformer(DEFAULT_ASR_MODEL, threads=self.threads)
            except Exception:
                self.zipformer = None

        if enable_sensevoice:
            sv_model = SENSEVOICE_DIR / "model.int8.onnx"
            sv_tokens = SENSEVOICE_DIR / "tokens.txt"
            if sv_model.is_file() and sv_tokens.is_file():
                import sherpa_onnx

                self.sensevoice = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                    model=str(sv_model),
                    tokens=str(sv_tokens),
                    num_threads=self.threads,
                    language="zh",
                    use_itn=True,
                    provider="cpu",
                )

    def transcribe_zipformer(self, wav: np.ndarray, sr: int) -> Tuple[str, float]:
        if self.zipformer is None or wav.size == 0:
            return "", 0.0
        t0 = time.perf_counter()
        w16 = resample_to_16k(wav, sr)
        pcm16 = np.clip(np.round(w16 * 32767.0), -32768, 32767).astype(np.int16)
        stream = self.zipformer.stream()
        step = 1600
        for i in range(0, len(pcm16), step):
            stream.push(pcm16[i : i + step].tobytes())
        txt = stream.finish()
        return txt.strip(), round((time.perf_counter() - t0) * 1000.0, 2)

    def transcribe_sensevoice(self, wav: np.ndarray, sr: int) -> Tuple[str, float]:
        if self.sensevoice is None or wav.size == 0:
            return "", 0.0
        t0 = time.perf_counter()
        w16 = resample_to_16k(wav, sr)
        stream = self.sensevoice.create_stream()
        stream.accept_waveform(16000, w16)
        self.sensevoice.decode_stream(stream)
        txt = _SENSEVOICE_TAG_RE.sub("", stream.result.text).strip()
        return txt, round((time.perf_counter() - t0) * 1000.0, 2)

    def evaluate_utterance(
        self,
        wav: np.ndarray,
        sr: int,
        ref_text: str,
        target_fields: Sequence[str] = (),
        negation_terms: Sequence[str] = (),
        numeric_terms: Sequence[str] = (),
        drug_terms: Sequence[str] = (),
        use_both: bool = True,
    ) -> Dict[str, Any]:
        sig_stats = compute_audio_signal_stats(wav, sr)
        z_txt, z_ms = self.transcribe_zipformer(wav, sr) if self.zipformer is not None else ("", 0.0)
        s_txt, s_ms = (
            self.transcribe_sensevoice(wav, sr)
            if (use_both and self.sensevoice is not None)
            else ("", 0.0)
        )

        def _score(hyp: str) -> Dict[str, Any]:
            recall, ker = compute_field_recall_and_ker(hyp, target_fields)
            return {
                "text": hyp,
                "cer": compute_cer(ref_text, hyp),
                "field_recall": recall,
                "ker": ker,
                "negation_acc": compute_term_accuracy(hyp, negation_terms, is_negation=True),
                "numeric_acc": compute_term_accuracy(hyp, numeric_terms, is_negation=False),
                "drug_acc": compute_term_accuracy(hyp, drug_terms, is_negation=False),
            }

        z_res = _score(z_txt) if self.zipformer is not None else None
        s_res = _score(s_txt) if (use_both and self.sensevoice is not None) else None

        active_res = [r for r in (z_res, s_res) if r is not None]
        mean_cer = round(float(np.mean([r["cer"] for r in active_res])), 4) if active_res else None
        mean_recall = round(float(np.mean([r["field_recall"] for r in active_res])), 4) if active_res else None
        mean_ker = round(float(np.mean([r["ker"] for r in active_res])), 4) if active_res else None

        def _mean_opt(key: str) -> Optional[float]:
            vals = [r[key] for r in active_res if r[key] is not None]
            return round(float(np.mean(vals)), 4) if vals else None

        return {
            **sig_stats,
            "zipformer_ms": z_ms,
            "sensevoice_ms": s_ms,
            "zipformer": z_res,
            "sensevoice": s_res,
            "dual_cer": mean_cer,
            "dual_field_recall": mean_recall,
            "dual_ker": mean_ker,
            "dual_negation_acc": _mean_opt("negation_acc"),
            "dual_numeric_acc": _mean_opt("numeric_acc"),
            "dual_drug_acc": _mean_opt("drug_acc"),
        }

    def _get_worker_pool(self, workers: int, use_both: bool) -> queue.Queue[Tuple[Any, Any]]:
        cfg = (int(workers), self.zipformer is not None, bool(use_both and self.sensevoice is not None))
        if self._worker_pool is not None and self._worker_pool_cfg == cfg:
            return self._worker_pool

        pool_q: queue.Queue[Tuple[Any, Any]] = queue.Queue(maxsize=workers)
        a_pkg = PROJECT_ROOT / "a_module"
        if str(a_pkg) not in sys.path:
            sys.path.insert(0, str(a_pkg))

        for _ in range(workers):
            zf_w = None
            if cfg[1]:
                from module_a.asr import DEFAULT_ASR_MODEL, Zipformer

                if (DEFAULT_ASR_MODEL / "encoder.int8.onnx").is_file():
                    zf_w = Zipformer(DEFAULT_ASR_MODEL, threads=1)
            sv_w = None
            if cfg[2]:
                import sherpa_onnx

                sv_model = SENSEVOICE_DIR / "model.int8.onnx"
                sv_tokens = SENSEVOICE_DIR / "tokens.txt"
                if sv_model.is_file() and sv_tokens.is_file():
                    sv_w = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                        model=str(sv_model),
                        tokens=str(sv_tokens),
                        num_threads=1,
                        language="zh",
                        use_itn=True,
                        provider="cpu",
                    )
            pool_q.put((zf_w, sv_w))

        self._worker_pool = pool_q
        self._worker_pool_cfg = cfg
        return pool_q

    @staticmethod
    def _unpack_batch_item(item: Any) -> Tuple[np.ndarray, int, str, Sequence[str], Sequence[str], Sequence[str], Sequence[str]]:
        if isinstance(item, dict):
            return (
                item["wav"],
                int(item["sr"]),
                str(item["ref_text"]),
                item.get("target_fields", ()),
                item.get("negation_terms", ()),
                item.get("numeric_terms", ()),
                item.get("drug_terms", ()),
            )
        padded = list(item) + [(), (), (), ()]
        return padded[0], int(padded[1]), str(padded[2]), padded[3], padded[4], padded[5], padded[6]

    def evaluate_batch(
        self,
        items: Sequence[Any],
        *,
        use_both: bool = True,
        workers: int = 4,
    ) -> List[Dict[str, Any]]:
        """Batch-evaluate offline audio items in parallel worker ASR instances (preserving item order).

        Callers must finish any latency-sensitive TTS timing sequentially before invoking evaluate_batch.
        """
        if not items:
            return []
        unpacked = [self._unpack_batch_item(it) for it in items]
        if workers <= 1 or len(unpacked) <= 2:
            return [
                self.evaluate_utterance(
                    wav, sr, ref_text,
                    target_fields=tf, negation_terms=nt, numeric_terms=numt, drug_terms=dt,
                    use_both=use_both,
                )
                for wav, sr, ref_text, tf, nt, numt, dt in unpacked
            ]

        pool_q = self._get_worker_pool(workers, use_both)

        def _eval_one(entry: Tuple[np.ndarray, int, str, Sequence[str], Sequence[str], Sequence[str], Sequence[str]]) -> Dict[str, Any]:
            wav, sr, ref_text, target_fields, negation_terms, numeric_terms, drug_terms = entry
            sig_stats = compute_audio_signal_stats(wav, sr)
            w16 = resample_to_16k(wav, sr)
            zf_w, sv_w = pool_q.get()
            try:
                z_txt, z_ms = "", 0.0
                if zf_w is not None and w16.size > 0:
                    tz0 = time.perf_counter()
                    pcm16 = np.clip(np.round(w16 * 32767.0), -32768, 32767).astype(np.int16)
                    stream = zf_w.stream()
                    for i in range(0, len(pcm16), 1600):
                        stream.push(pcm16[i : i + 1600].tobytes())
                    z_txt = stream.finish().strip()
                    z_ms = round((time.perf_counter() - tz0) * 1000.0, 2)

                s_txt, s_ms = "", 0.0
                if sv_w is not None and w16.size > 0:
                    ts0 = time.perf_counter()
                    st = sv_w.create_stream()
                    st.accept_waveform(16000, w16)
                    sv_w.decode_stream(st)
                    s_txt = _SENSEVOICE_TAG_RE.sub("", st.result.text).strip()
                    s_ms = round((time.perf_counter() - ts0) * 1000.0, 2)
            finally:
                pool_q.put((zf_w, sv_w))

            def _score(hyp: str) -> Dict[str, Any]:
                recall, ker = compute_field_recall_and_ker(hyp, target_fields)
                return {
                    "text": hyp,
                    "cer": compute_cer(ref_text, hyp),
                    "field_recall": recall,
                    "ker": ker,
                    "negation_acc": compute_term_accuracy(hyp, negation_terms, is_negation=True),
                    "numeric_acc": compute_term_accuracy(hyp, numeric_terms, is_negation=False),
                    "drug_acc": compute_term_accuracy(hyp, drug_terms, is_negation=False),
                }

            z_res = _score(z_txt) if zf_w is not None else None
            s_res = _score(s_txt) if sv_w is not None else None
            active_res = [r for r in (z_res, s_res) if r is not None]
            mean_cer = round(float(np.mean([r["cer"] for r in active_res])), 4) if active_res else None
            mean_recall = round(float(np.mean([r["field_recall"] for r in active_res])), 4) if active_res else None
            mean_ker = round(float(np.mean([r["ker"] for r in active_res])), 4) if active_res else None

            def _mean_opt(key: str) -> Optional[float]:
                vals = [r[key] for r in active_res if r[key] is not None]
                return round(float(np.mean(vals)), 4) if vals else None

            return {
                **sig_stats,
                "zipformer_ms": z_ms,
                "sensevoice_ms": s_ms,
                "zipformer": z_res,
                "sensevoice": s_res,
                "dual_cer": mean_cer,
                "dual_field_recall": mean_recall,
                "dual_ker": mean_ker,
                "dual_negation_acc": _mean_opt("negation_acc"),
                "dual_numeric_acc": _mean_opt("numeric_acc"),
                "dual_drug_acc": _mean_opt("drug_acc"),
            }

        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(_eval_one, unpacked))
