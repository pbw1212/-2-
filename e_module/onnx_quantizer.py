"""Controlled ONNX quantization, mixed-precision sensitivity, and Matcha+Vocos split profiler."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import jieba
import numpy as np
import onnx
import onnxruntime as ort
from scipy import signal

from e_module.config import SAMPLE_RATE
from e_module.tts_common import _normalize_segment
from e_module.tts_frontend import normalize_text

QUANT_SCHEMES = (
    "fp32",
    "fp16",
    "dynamic_int8_pertensor",
    "dynamic_int8_perchannel",
    "static_int8",
    "weight_only_int4",
    "mixed_precision_int8",
)


def copy_onnx_metadata(src_path: Path, dst_path: Path) -> None:
    """Copy ONNX custom metadata_props from source model to quantized/converted model."""
    src_m = onnx.load(str(src_path), load_external_data=False)
    dst_m = onnx.load(str(dst_path))
    while len(dst_m.metadata_props):
        dst_m.metadata_props.pop()
    for prop in src_m.metadata_props:
        new_p = dst_m.metadata_props.add()
        new_p.key = prop.key
        new_p.value = prop.value
    onnx.save(dst_m, str(dst_path))


def inspect_onnx_ops(model_path: Path) -> Dict[str, int]:
    """Count operator types inside an ONNX graph."""
    m = onnx.load(str(model_path), load_external_data=False)
    counts: Dict[str, int] = {}
    for node in m.graph.node:
        counts[node.op_type] = counts.get(node.op_type, 0) + 1
    return dict(sorted(counts.items(), key=lambda x: (-x[1], x[0])))


class MatchaTokenizerFrontend:
    """Pure-Python Matcha Chinese frontend mapping text -> intersperse token IDs."""

    def __init__(self, matcha_dir: Path) -> None:
        self.matcha_dir = Path(matcha_dir)
        user_dict = self.matcha_dir / "dict" / "user.dict.utf8"
        if user_dict.is_file():
            jieba.load_userdict(str(user_dict))

        self.lexicon: Dict[str, List[str]] = {}
        lex_path = self.matcha_dir / "lexicon.txt"
        for line in lex_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split()
            if len(parts) >= 2:
                self.lexicon[parts[0]] = parts[1:]

        self.token2id: Dict[str, int] = {}
        tok_path = self.matcha_dir / "tokens.txt"
        for line in tok_path.read_text(encoding="utf-8").splitlines():
            parts = line.rstrip().split()
            if len(parts) == 1:
                self.token2id[" "] = int(parts[0])
            elif len(parts) >= 2:
                self.token2id[parts[0]] = int(parts[1])

        self.pad_id = self.token2id.get("_", 1)
        self.space_id = self.token2id.get(" ", 0)

    def encode_text(self, text: str) -> Tuple[np.ndarray, np.ndarray]:
        """Encode normalized Chinese text into Matcha intersperse token IDs (no inter-word spaces)."""
        ids = self._encode_clause(text)
        x = np.array([ids], dtype=np.int64)
        x_len = np.array([len(ids)], dtype=np.int64)
        return x, x_len

    def encode_clauses(self, text: str) -> List[Tuple[np.ndarray, np.ndarray]]:
        """Split text at punctuation boundaries matching sherpa-onnx Matcha sentence chunking."""
        import re

        norm, _, _ = normalize_text(text)
        raw_clauses = [c.strip() for c in re.findall(r"[^,.?!]+[,.?!]?", norm) if c.strip()]
        if not raw_clauses:
            raw_clauses = [norm]
        out: List[Tuple[np.ndarray, np.ndarray]] = []
        for cl in raw_clauses:
            ids = self._encode_clause(cl, already_normalized=True)
            out.append((np.array([ids], dtype=np.int64), np.array([len(ids)], dtype=np.int64)))
        return out

    def _encode_clause(self, text: str, already_normalized: bool = False) -> List[int]:
        norm = text if already_normalized else normalize_text(text)[0]
        ids: List[int] = [self.pad_id]
        words = jieba.lcut(norm)
        for word in words:
            if not word or word.isspace():
                continue
            if word in self.lexicon:
                for ph in self.lexicon[word]:
                    tid = self.token2id.get(ph)
                    if tid is not None:
                        ids.extend([tid, self.pad_id])
            elif word in (",", "，", ".", "。", "?", "？", "!", "！", ";", "；", ":"):
                mapped = {",": ",", "，": ",", ".": ".", "。": ".", "?": "?", "？": "?", "!": "!", "！": "!"}.get(word, ",")
                tid = self.token2id.get(mapped)
                if tid is not None:
                    ids.extend([tid, self.pad_id])
            else:
                for ch in word:
                    if ch in self.lexicon:
                        for ph in self.lexicon[ch]:
                            tid = self.token2id.get(ph)
                            if tid is not None:
                                ids.extend([tid, self.pad_id])
                    elif ch in self.token2id and ch != " ":
                        ids.extend([self.token2id[ch], self.pad_id])
                    elif ch in (",", "，", ".", "。", "?", "？", "!", "！", ";", "；", ":"):
                        mapped = {",": ",", "，": ",", ".": ".", "。": ".", "?": "?", "？": "?", "!": "!", "！": "!"}.get(ch, ",")
                        tid = self.token2id.get(mapped)
                        if tid is not None:
                            ids.extend([tid, self.pad_id])
        return ids


def vocos_istft_numpy(
    mag: np.ndarray,
    cos_x: np.ndarray,
    sin_y: np.ndarray,
    n_fft: int = 1024,
    hop_length: int = 256,
    win_length: int = 1024,
) -> np.ndarray:
    """Pure NumPy Hann-windowed center-padded ISTFT matching Vocos 22kHz without importing torch."""
    spec = mag[0] * (cos_x[0] + 1j * sin_y[0])  # (n_freq, n_frames)
    n_frames = spec.shape[1]
    if n_frames == 0:
        return np.zeros(0, dtype=np.float32)

    frames_td = np.fft.irfft(spec, n=n_fft, axis=0).T  # (n_frames, n_fft)
    win = np.hanning(win_length + 1)[:-1].astype(np.float64)
    out_len = (n_frames - 1) * hop_length + win_length
    y = np.zeros(out_len, dtype=np.float64)
    win_sq = np.zeros(out_len, dtype=np.float64)
    w2 = win * win

    for i in range(n_frames):
        start = i * hop_length
        y[start : start + win_length] += frames_td[i, :win_length] * win
        win_sq[start : start + win_length] += w2

    # Remove center padding (win_length // 2 on each side)
    pad = win_length // 2
    valid = win_sq > 1e-8
    y[valid] /= win_sq[valid]
    if out_len > 2 * pad:
        y = y[pad : out_len - pad]
    return y.astype(np.float32)


class _DictCalibrationReader:
    """CalibrationDataReader wrapper for static INT8 quantization."""

    def __init__(self, feed_list: Sequence[Dict[str, np.ndarray]]) -> None:
        self._feeds = list(feed_list)
        self._idx = 0

    def get_next(self) -> Optional[Dict[str, np.ndarray]]:
        if self._idx >= len(self._feeds):
            return None
        item = self._feeds[self._idx]
        self._idx += 1
        return item

    def rewind(self) -> None:
        self._idx = 0


def build_matcha_calibration_feeds(
    matcha_dir: Path,
    texts: Sequence[str],
    noise_scale: float = 0.8,
    length_scale: float = 1.0,
) -> List[Dict[str, np.ndarray]]:
    fe = MatchaTokenizerFrontend(matcha_dir)
    feeds: List[Dict[str, np.ndarray]] = []
    for txt in texts:
        x, xl = fe.encode_text(txt)
        feeds.append(
            {
                "x": x,
                "x_length": xl,
                "noise_scale": np.array([noise_scale], dtype=np.float32),
                "length_scale": np.array([length_scale], dtype=np.float32),
            }
        )
    return feeds


def build_vocos_calibration_feeds(
    matcha_onnx_path: Path,
    matcha_feeds: Sequence[Dict[str, np.ndarray]],
) -> List[Dict[str, np.ndarray]]:
    sess = ort.InferenceSession(str(matcha_onnx_path), providers=["CPUExecutionProvider"])
    voc_feeds: List[Dict[str, np.ndarray]] = []
    for feed in matcha_feeds:
        mel = sess.run(None, feed)[0]
        voc_feeds.append({"mels": mel})
    return voc_feeds


def _select_sensitive_nodes_for_mixed_precision(
    model_path: Path,
    sample_feed: Dict[str, np.ndarray],
    protect_ratio: float = 0.25,
    op_types: Tuple[str, ...] = ("MatMul", "Gemm", "Conv"),
) -> List[str]:
    """Identify boundary/duration/output-sensitive MatMul/Gemm/Conv nodes to keep in FP32."""
    model = onnx.load(str(model_path))
    target_nodes = [n for n in model.graph.node if n.op_type in op_types]
    if not target_nodes:
        return []

    total = len(target_nodes)
    always_protect = set()
    head_k = max(2, int(total * 0.10))
    tail_k = max(2, int(total * 0.12))
    for n in target_nodes[:head_k] + target_nodes[-tail_k:]:
        if n.name:
            always_protect.add(n.name)
    for n in target_nodes:
        low = (n.name or "").lower()
        if any(kw in low for kw in ("dur", "proj", "emb", "final", "head", "out")):
            if n.name:
                always_protect.add(n.name)

    try:
        target_names = [n.output[0] for n in target_nodes if n.output and n.name and n.name not in always_protect]
        if target_names and sample_feed:
            tmp_m = onnx.load(str(model_path))
            existing = {o.name for o in tmp_m.graph.output}
            for tname in target_names[:80]:
                if tname not in existing:
                    tmp_m.graph.output.append(onnx.helper.make_tensor_value_info(tname, onnx.TensorProto.FLOAT, None))
            sess = ort.InferenceSession(tmp_m.SerializeToString(), providers=["CPUExecutionProvider"])
            out_names = [o.name for o in sess.get_outputs()]
            vals = sess.run(out_names, sample_feed)
            name_to_val = dict(zip(out_names, vals))

            scored: List[Tuple[float, str]] = []
            for n in target_nodes:
                if not n.name or n.name in always_protect or not n.output:
                    continue
                arr = name_to_val.get(n.output[0])
                if arr is None or arr.size == 0:
                    continue
                a_f = np.asarray(arr, dtype=np.float64)
                rms = float(np.sqrt(np.mean(a_f * a_f)) + 1e-9)
                crest = float(np.max(np.abs(a_f)) / rms)
                scored.append((crest, n.name))

            scored.sort(reverse=True)
            extra_budget = max(0, int(total * protect_ratio) - len(always_protect))
            for _, node_name in scored[:extra_budget]:
                always_protect.add(node_name)
    except Exception:
        pass

    return sorted(always_protect)


def _probe_ort(model_path: Path, calibration_feeds: Optional[Sequence[Dict[str, np.ndarray]]]) -> Tuple[bool, str]:
    try:
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        sess = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        if calibration_feeds:
            _ = sess.run(None, dict(calibration_feeds[0]))
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def quantize_onnx_model(
    src_path: Path,
    dst_path: Path,
    scheme: str,
    calibration_feeds: Optional[Sequence[Dict[str, np.ndarray]]] = None,
    op_types: Tuple[str, ...] = ("MatMul", "Gemm", "Conv"),
) -> Dict[str, Any]:
    """Apply a controlled ONNX quantization/conversion scheme and verify ORT CPU execution."""
    src_path = Path(src_path)
    dst_path = Path(dst_path)
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    orig_mb = round(src_path.stat().st_size / (1024.0 * 1024.0), 3)

    if scheme not in QUANT_SCHEMES:
        raise ValueError(f"Unsupported scheme '{scheme}', expected one of {QUANT_SCHEMES}")

    notes: List[str] = []
    if scheme == "fp32":
        if src_path.resolve() != dst_path.resolve():
            shutil.copyfile(src_path, dst_path)
    elif scheme == "fp16":
        from onnxconverter_common import float16

        model = onnx.load(str(src_path))
        model_fp16 = float16.convert_float_to_float16(
            model,
            keep_io_types=True,
            disable_shape_infer=True,
            op_block_list=[
                "Resize",
                "Range",
                "Loop",
                "If",
                "Cast",
                "Where",
                "NonZero",
                "Shape",
                "Gather",
                "ReduceMean",
                "Pow",
                "Sqrt",
                "LayerNormalization",
                "Div",
                "SimplifiedLayerNormFusion",
            ],
        )
        onnx.save(model_fp16, str(dst_path))
        copy_onnx_metadata(src_path, dst_path)
        notes.append("keep_io_types=True")
    elif scheme in ("dynamic_int8_pertensor", "dynamic_int8_perchannel"):
        from onnxruntime.quantization import QuantType, quantize_dynamic

        per_ch = scheme == "dynamic_int8_perchannel"
        w_type = QuantType.QInt8 if per_ch else QuantType.QUInt8
        quantize_dynamic(
            model_input=str(src_path),
            model_output=str(dst_path),
            per_channel=per_ch,
            reduce_range=False,
            weight_type=w_type,
            op_types_to_quantize=list(op_types),
        )
        copy_onnx_metadata(src_path, dst_path)
        ok_conv, err_conv = _probe_ort(dst_path, calibration_feeds)
        if not ok_conv and "Conv" in op_types:
            notes.append(f"conv_int8_unsupported_fallback_matmul_gemm:{err_conv.splitlines()[0][:120]}")
            fallback_ops = [op for op in op_types if op != "Conv"] or ["MatMul", "Gemm"]
            quantize_dynamic(
                model_input=str(src_path),
                model_output=str(dst_path),
                per_channel=per_ch,
                reduce_range=False,
                weight_type=w_type,
                op_types_to_quantize=fallback_ops,
            )
            copy_onnx_metadata(src_path, dst_path)
    elif scheme == "static_int8":
        from onnxruntime.quantization import QuantFormat, QuantType, quant_pre_process, quantize_static

        if not calibration_feeds:
            raise ValueError("static_int8 requires calibration_feeds")
        pre_path = dst_path.with_suffix(".pre.onnx")
        try:
            quant_pre_process(
                str(src_path),
                str(pre_path),
                skip_optimization=False,
                skip_onnx_shape=True,
                skip_symbolic_shape=True,
            )
            in_model = pre_path if pre_path.is_file() else src_path
        except Exception as exc:
            notes.append(f"pre_process_skipped:{type(exc).__name__}")
            in_model = src_path

        reader = _DictCalibrationReader(calibration_feeds)
        quantize_static(
            model_input=str(in_model),
            model_output=str(dst_path),
            calibration_data_reader=reader,
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            op_types_to_quantize=list(op_types),
            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
        )
        if pre_path.exists():
            pre_path.unlink()
        copy_onnx_metadata(src_path, dst_path)
        notes.append(f"qdq_op_types={list(op_types)}")
    elif scheme == "weight_only_int4":
        from onnxruntime.quantization import matmul_nbits_quantizer

        algo_cfg = matmul_nbits_quantizer.DefaultWeightOnlyQuantConfig(
            block_size=32,
            is_symmetric=True,
            bits=4,
        )
        quant = matmul_nbits_quantizer.MatMulNBitsQuantizer(
            model=str(src_path),
            algo_config=algo_cfg,
        )
        quant.process()
        quant.model.save_model_to_file(str(dst_path), use_external_data_format=False)
        copy_onnx_metadata(src_path, dst_path)
        notes.append("MatMulNBits bits=4 block=32")
    elif scheme == "mixed_precision_int8":
        from onnxruntime.quantization import QuantFormat, QuantType, quantize_static

        sample_feed = dict(calibration_feeds[0]) if calibration_feeds else {}
        exclude = _select_sensitive_nodes_for_mixed_precision(src_path, sample_feed, protect_ratio=0.25, op_types=op_types)
        if calibration_feeds:
            reader = _DictCalibrationReader(calibration_feeds)
            quantize_static(
                model_input=str(src_path),
                model_output=str(dst_path),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                activation_type=QuantType.QUInt8,
                weight_type=QuantType.QInt8,
                per_channel=True,
                op_types_to_quantize=list(op_types),
                nodes_to_exclude=exclude,
                extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
            )
            notes.append(f"qdq_mixed_precision excluded_fp32_nodes={len(exclude)}")
        else:
            from onnxruntime.quantization import quantize_dynamic

            quantize_dynamic(
                model_input=str(src_path),
                model_output=str(dst_path),
                per_channel=True,
                weight_type=QuantType.QInt8,
                op_types_to_quantize=["MatMul", "Gemm"],
                nodes_to_exclude=exclude,
            )
            notes.append(f"dyn_mixed_precision excluded_fp32_nodes={len(exclude)}")
        copy_onnx_metadata(src_path, dst_path)

    new_mb = round(dst_path.stat().st_size / (1024.0 * 1024.0), 3)
    comp_ratio = round(orig_mb / max(new_mb, 1e-6), 3)
    size_reduction_pct = round((1.0 - new_mb / max(orig_mb, 1e-6)) * 100.0, 2)

    ort_ok, ort_err = _probe_ort(dst_path, calibration_feeds)

    return {
        "scheme": scheme,
        "src_path": str(src_path),
        "dst_path": str(dst_path),
        "orig_mb": orig_mb,
        "size_mb": new_mb,
        "compression_ratio": comp_ratio,
        "size_reduction_pct": size_reduction_pct,
        "ort_runnable": ort_ok,
        "ort_error": ort_err,
        "op_counts": inspect_onnx_ops(dst_path),
        "notes": notes,
    }


def compute_log_spectral_distance_db(ref_wav: np.ndarray, test_wav: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """Compute time-aligned Log-Spectral Distance (LSD, dB) between two 22.05 kHz waveforms."""
    if ref_wav.size < 512 or test_wav.size < 512:
        return 99.0
    n_fft = 1024
    hop = 256
    _, _, s1 = signal.stft(ref_wav.astype(np.float64), fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    _, _, s2 = signal.stft(test_wav.astype(np.float64), fs=sr, nperseg=n_fft, noverlap=n_fft - hop)
    l1 = 20.0 * np.log10(np.abs(s1) + 1e-5)
    l2 = 20.0 * np.log10(np.abs(s2) + 1e-5)
    n_f = min(l1.shape[1], l2.shape[1])
    if n_f == 0:
        return 99.0
    # Resample temporal axis gently if durations differ slightly
    if l1.shape[1] != l2.shape[1]:
        idx = np.linspace(0, l2.shape[1] - 1, l1.shape[1])
        l2_aligned = np.empty_like(l1)
        for b in range(l1.shape[0]):
            l2_aligned[b] = np.interp(idx, np.arange(l2.shape[1]), l2[b])
        diff = l1 - l2_aligned
    else:
        diff = l1 - l2
    lsd = float(np.mean(np.sqrt(np.mean(diff * diff, axis=0))))
    return round(lsd, 3)


def compute_dtw_mcd_fast(ref_wav: np.ndarray, test_wav: np.ndarray, sr: int = SAMPLE_RATE) -> float:
    """Compute textbook DTW-aligned Mel-Cepstral Distortion (dB) without importing torch."""
    import librosa
    from scipy.fftpack import dct
    from e_module.clear_speech import trim_segment_silence

    if ref_wav.size < 512 or test_wav.size < 512:
        return 99.0

    def _prep(w: np.ndarray) -> np.ndarray:
        t = trim_segment_silence(w.astype(np.float32), sr=sr, top_db=30.0, keep_margin_ms=10.0)
        pk = float(np.max(np.abs(t))) if t.size > 0 else 0.0
        if pk > 1e-6:
            t = t * (0.8 / pk)
        mel = librosa.feature.melspectrogram(
            y=t, sr=sr, n_fft=1024, hop_length=256, win_length=1024, n_mels=80, fmin=50.0, fmax=7600.0, power=1.0
        )
        log_mel = np.log(np.maximum(mel, 1e-5))
        return dct(log_mel, type=2, axis=0, norm="ortho")[1:25, :]

    m1 = _prep(ref_wav)
    m2 = _prep(test_wav)
    _, wp = librosa.sequence.dtw(X=m1, Y=m2, metric="euclidean")
    diff = m1[:, wp[:, 0]] - m2[:, wp[:, 1]]
    alpha = (10.0 / np.log(10.0)) * np.sqrt(2.0)
    return round(float(np.mean(alpha * np.sqrt(np.sum(diff * diff, axis=0)))), 3)


class MatchaVocosSplitProfiler:
    """Independent ORT profiler separating Frontend, Matcha Acoustic, Vocoder, and ISTFT stages."""

    def __init__(
        self,
        acoustic_onnx: Path,
        vocoder_onnx: Path,
        matcha_dir: Path,
        num_threads: int = 2,
        noise_scale: float = 0.8,
        length_scale: float = 1.0,
    ) -> None:
        self.acoustic_onnx = Path(acoustic_onnx)
        self.vocoder_onnx = Path(vocoder_onnx)
        self.matcha_dir = Path(matcha_dir)
        self.num_threads = int(num_threads)
        self.noise_scale = float(noise_scale)
        self.length_scale = float(length_scale)
        self.frontend = MatchaTokenizerFrontend(self.matcha_dir)

        so = ort.SessionOptions()
        so.intra_op_num_threads = self.num_threads
        so.inter_op_num_threads = 1
        self.acoustic_sess = ort.InferenceSession(str(self.acoustic_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        self.vocoder_sess = ort.InferenceSession(str(self.vocoder_onnx), sess_options=so, providers=["CPUExecutionProvider"])
        self.vocoder_in_name = self.vocoder_sess.get_inputs()[0].name
        self.vocoder_out_count = len(self.vocoder_sess.get_outputs())

    def warmup(self) -> None:
        x, xl = self.frontend.encode_text("你好。")
        mel = self.acoustic_sess.run(
            None,
            {
                "x": x,
                "x_length": xl,
                "noise_scale": np.array([self.noise_scale], dtype=np.float32),
                "length_scale": np.array([self.length_scale], dtype=np.float32),
            },
        )[0]
        _ = self.vocoder_sess.run(None, {self.vocoder_in_name: mel})

    def synthesize(self, text: str, speed: float = 1.0, seed: int = 1234) -> Dict[str, Any]:
        t0 = time.perf_counter()
        clauses = self.frontend.encode_clauses(text)
        t_fe = time.perf_counter()

        l_scale = np.array([self.length_scale / max(speed, 0.3)], dtype=np.float32)
        n_scale = np.array([self.noise_scale], dtype=np.float32)
        ac_ms = 0.0
        voc_ms = 0.0
        istft_ms = 0.0
        chunks: List[np.ndarray] = []

        for idx, (x, xl) in enumerate(clauses):
            ta0 = time.perf_counter()
            mel = self.acoustic_sess.run(
                None,
                {"x": x, "x_length": xl, "noise_scale": n_scale, "length_scale": l_scale},
            )[0]
            ta1 = time.perf_counter()
            ac_ms += (ta1 - ta0) * 1000.0

            tv0 = time.perf_counter()
            voc_outs = self.vocoder_sess.run(None, {self.vocoder_in_name: mel})
            tv1 = time.perf_counter()
            voc_ms += (tv1 - tv0) * 1000.0

            ti0 = time.perf_counter()
            if self.vocoder_out_count >= 3:
                w_c = vocos_istft_numpy(voc_outs[0], voc_outs[1], voc_outs[2])
            else:
                w_c = np.asarray(voc_outs[0], dtype=np.float32).reshape(-1)
            w_c = _normalize_segment(w_c)
            chunks.append(w_c)
            if idx < len(clauses) - 1:
                chunks.append(np.zeros(int(0.08 * SAMPLE_RATE), dtype=np.float32))
            istft_ms += (time.perf_counter() - ti0) * 1000.0

        wav = np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
        t_end = time.perf_counter()

        dur_s = float(len(wav) / SAMPLE_RATE) if wav.size else 0.0
        fe_ms = (t_fe - t0) * 1000.0
        total_ms = (t_end - t0) * 1000.0
        return {
            "wav": wav,
            "sample_rate": SAMPLE_RATE,
            "audio_duration_s": round(dur_s, 4),
            "frontend_ms": round(fe_ms, 2),
            "acoustic_ms": round(ac_ms, 2),
            "vocoder_ms": round(voc_ms, 2),
            "istft_ms": round(istft_ms, 2),
            "total_ms": round(total_ms, 2),
            "rtf": round((total_ms / 1000.0) / max(dur_s, 1e-6), 4),
        }
