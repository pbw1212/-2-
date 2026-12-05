"""语流分段后端：把一轮音频切成"有声区间"。

两个后端共用同一份接口，输出都是毫秒级的 ``Segment`` 列表：

* ``energy``：复用阶段一的 20 ms 帧能量判决（−45 dBFS），可解释、无需模型；
* ``silero``：Silero VAD（onnx/torch 版），用于第三阶段的独立对照。

首尾静音不在本层丢弃——那属于"指标口径"（见 :mod:`b_module.flow.metrics`），
后端只负责如实给出所有有声区间。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional

import numpy as np

from .. import vad

BACKENDS = ("energy", "silero")
DEFAULT_BACKEND = "energy"


@dataclass(frozen=True)
class Segment:
    start_ms: float
    end_ms: float

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms

    def to_dict(self) -> Dict[str, float]:
        return {"start_ms": round(self.start_ms, 1), "end_ms": round(self.end_ms, 1)}


def _merge(segments: List[Segment], merge_gap_ms: float) -> List[Segment]:
    """把间隔小于 ``merge_gap_ms`` 的相邻段合并（处理断帧、字间短停）。"""
    if not segments:
        return []
    merged = [segments[0]]
    for seg in segments[1:]:
        last = merged[-1]
        if seg.start_ms - last.end_ms <= merge_gap_ms:
            merged[-1] = Segment(last.start_ms, seg.end_ms)
        else:
            merged.append(seg)
    return merged


def _drop_short(segments: List[Segment], min_speech_ms: float) -> List[Segment]:
    return [s for s in segments if s.duration_ms >= min_speech_ms]


def detect_energy(samples: np.ndarray, sample_rate: int, config: Mapping) -> List[Segment]:
    """能量阈值后端：逐帧判决后聚成区间。"""
    audio_cfg = config["audio"]
    frame_ms = float(audio_cfg["frame_ms"])
    threshold = float(audio_cfg["detect_dbfs"])
    min_speech_ms = float(audio_cfg["min_speech_ms"])
    merge_gap_ms = float(audio_cfg["merge_gap_ms"])

    energies = vad.frame_energies_db(samples, sample_rate, frame_ms)
    voiced = vad.voiced_frames(energies, threshold)
    regions = vad.speech_regions(voiced, frame_ms=frame_ms, min_gap_ms=merge_gap_ms)
    segments = [Segment(start * frame_ms, (end + 1) * frame_ms) for start, end in regions]
    return _drop_short(_merge(segments, merge_gap_ms), min_speech_ms)


def detect_silero(samples: np.ndarray, sample_rate: int, config: Mapping) -> List[Segment]:
    """Silero VAD 后端；未安装时给出可读的报错。"""
    if sample_rate != 16_000:
        raise ValueError(f"Silero VAD 需要 16 kHz 输入：{sample_rate}")
    try:
        import torch
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise RuntimeError("未安装 silero-vad / torch，无法使用 silero 后端") from exc

    cfg = config.get("silero", {})
    stamps = get_speech_timestamps(
        torch.from_numpy(np.asarray(samples, dtype=np.float32)),
        load_silero_vad(),
        sampling_rate=sample_rate,
        threshold=float(cfg.get("threshold", 0.5)),
        min_speech_duration_ms=int(cfg.get("min_speech_ms", 250)),
        min_silence_duration_ms=int(cfg.get("min_silence_ms", 100)),
        speech_pad_ms=int(cfg.get("speech_pad_ms", 30)),
        return_seconds=False,
    )
    segments = [
        Segment(item["start"] * 1000.0 / sample_rate, item["end"] * 1000.0 / sample_rate)
        for item in stamps
    ]
    return _merge(segments, float(config["audio"]["merge_gap_ms"]))


_BACKENDS: Dict[str, Callable[[np.ndarray, int, Mapping], List[Segment]]] = {
    "energy": detect_energy,
    "silero": detect_silero,
}


def detect(
    samples: np.ndarray,
    sample_rate: int,
    backend: str = DEFAULT_BACKEND,
    *,
    config: Mapping,
) -> List[Segment]:
    """按名字选择后端；``backend`` 无效时报错而不是静默回退。"""
    if backend not in _BACKENDS:
        raise ValueError(f"未知的语流后端：{backend!r}（可选 {BACKENDS}）")
    return _BACKENDS[backend](samples, sample_rate, config)


def total_speech_ms(segments: List[Segment]) -> float:
    return float(sum(seg.duration_ms for seg in segments))


def first_and_last(segments: List[Segment]) -> Optional[tuple[Segment, Segment]]:
    """首段与末段；没有语音时返回 ``None``。"""
    if not segments:
        return None
    return segments[0], segments[-1]
