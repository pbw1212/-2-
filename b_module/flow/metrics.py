"""T5：把有声区间换算成停顿、有声时长与语速。

口径（与组内方案一致）：

* 只统计**首段有声与末段有声之间**的无声区间——起音前、末尾等待中的静音不算停顿；
* 两段之间间隔 **≥ ``min_pause_ms``** 才算一个停顿（字间短停不算）；
* 语速 = 去标点后的转写字数 ÷ 有声秒数；没有转写时留空（``None``）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from .segments import Segment

# 中文、英文、数字都算"一个字"；标点与空白不计入
_STRIP = re.compile(r"[\s，。！？、；：,.!?;:…—·\"'“”‘’（）()【】\[\]《》<>~\-]+")


@dataclass(frozen=True)
class FlowMetrics:
    speech_ms: float
    pause_count: int
    pause_ms_max: Optional[float]
    pause_ms_total: float
    first_speech_ms: Optional[float]
    last_speech_end_ms: Optional[float]
    char_count: Optional[int]
    speech_rate_chars_per_s: Optional[float]

    def to_dict(self) -> Dict[str, object]:
        data: Dict[str, object] = {
            "speech_ms": round(self.speech_ms, 1),
            "pause_count": self.pause_count,
        }
        if self.pause_ms_max is not None:
            data["pause_ms_max"] = round(self.pause_ms_max, 1)
        if self.speech_rate_chars_per_s is not None:
            data["speech_rate_chars_per_s"] = round(self.speech_rate_chars_per_s, 2)
        data["detail"] = {
            "pause_ms_total": round(self.pause_ms_total, 1),
            "char_count": self.char_count,
        }
        return data


def count_chars(transcript: Optional[str]) -> Optional[int]:
    """去标点后的字数；空转写返回 ``None``（与"没给转写"区分开）。"""
    if transcript is None:
        return None
    cleaned = _STRIP.sub("", transcript)
    return len(cleaned) if cleaned else None


def pause_intervals(
    segments: Sequence[Segment], min_pause_ms: float
) -> List[Tuple[float, float]]:
    """相邻有声段之间的停顿区间 ``(start_ms, end_ms)``，按出现顺序返回。"""
    spans: List[Tuple[float, float]] = []
    for prev, cur in zip(segments, segments[1:]):
        gap = cur.start_ms - prev.end_ms
        if gap >= min_pause_ms:
            spans.append((prev.end_ms, cur.start_ms))
    return spans


def pauses_between(segments: Sequence[Segment], min_pause_ms: float) -> List[float]:
    """相邻有声段之间的停顿长度（毫秒），按出现顺序返回。"""
    return [end - start for start, end in pause_intervals(segments, min_pause_ms)]


def measure(
    segments: Sequence[Segment],
    *,
    config: Mapping,
    transcript: Optional[str] = None,
) -> FlowMetrics:
    """由有声区间算出本轮的语流指标。"""
    min_pause_ms = float(config["flow"]["min_pause_ms"])
    ordered = sorted(segments, key=lambda s: s.start_ms)

    speech_ms = float(sum(seg.duration_ms for seg in ordered))
    gaps = pauses_between(ordered, min_pause_ms)
    chars = count_chars(transcript)
    rate = None
    if chars is not None and speech_ms > 0:
        rate = chars / (speech_ms / 1000.0)

    return FlowMetrics(
        speech_ms=speech_ms,
        pause_count=len(gaps),
        pause_ms_max=max(gaps) if gaps else None,
        pause_ms_total=float(sum(gaps)),
        first_speech_ms=ordered[0].start_ms if ordered else None,
        last_speech_end_ms=ordered[-1].end_ms if ordered else None,
        char_count=chars,
        speech_rate_chars_per_s=rate,
    )
