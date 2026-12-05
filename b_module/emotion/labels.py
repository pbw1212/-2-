"""情感标签：统一到四类 + unknown，并给出可解释的映射。

对外只暴露四类（``happy / sad / angry / neutral``）与 ``unknown``：

* **SenseVoiceSmall** 直接在输出文本里带 `<|HAPPY|>` 这类标记；
* **emotion2vec+ base** 输出 9 类概率，需要映射后再比较——不能直接比原始标签。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

LABELS = ("happy", "sad", "angry", "neutral", "unknown")

# SenseVoice 的情感标记 → 我们的四类
SENSEVOICE_TAGS: Dict[str, str] = {
    "HAPPY": "happy",
    "SAD": "sad",
    "ANGRY": "angry",
    "NEUTRAL": "neutral",
}

# emotion2vec+ 的 9 类 → 我们的四类；不适配的归到 unknown（不硬凑）
EMOTION2VEC_MAP: Dict[str, str] = {
    "angry": "angry",
    "disgusted": "angry",
    "happy": "happy",
    "neutral": "neutral",
    "sad": "sad",
    "fearful": "unknown",
    "surprised": "unknown",
    "other": "unknown",
    "<unk>": "unknown",
}

_TAG = re.compile(r"<\|([A-Za-z_]+)\|>")


@dataclass(frozen=True)
class EmotionResult:
    label: str
    score: Optional[float]
    model: str
    raw: Mapping[str, object] = field(default_factory=dict)

    def to_payload(self) -> Dict[str, object]:
        payload: Dict[str, object] = {"label": self.label, "model": self.model}
        if self.score is not None:
            payload["score"] = round(float(self.score), 4)
        return payload


def parse_tags(text: str) -> List[str]:
    """抽取 SenseVoice 输出里的 ``<|XXX|>`` 标记。"""
    return _TAG.findall(text or "")


def map_sensevoice(text: str) -> Tuple[str, Optional[float]]:
    """SenseVoice 只给标签不给分数，所以分数恒为 ``None``。"""
    for tag in parse_tags(text):
        label = SENSEVOICE_TAGS.get(tag)
        if label:
            return label, None
    return "unknown", None


def _split_label(raw: str) -> str:
    """``"中立/neutral"`` → ``"neutral"``；``"<unk>"`` 原样。"""
    return raw.split("/")[-1].strip().lower()


def aggregate_emotion2vec(
    labels: Sequence[str], scores: Sequence[float]
) -> Tuple[str, Optional[float], Dict[str, float]]:
    """把 9 类概率按映射聚合到四类，取最大者。

    返回 ``(label, score, 每类的聚合概率)``；若最大者落在 unknown，则 ``label="unknown"``
    且 ``score=None``（对"不确定"不给置信度）。
    """
    if len(labels) != len(scores):
        raise ValueError(f"标签与分数数量不一致：{len(labels)} vs {len(scores)}")

    totals: Dict[str, float] = {label: 0.0 for label in LABELS}
    for raw, prob in zip(labels, scores):
        mapped = EMOTION2VEC_MAP.get(_split_label(raw), "unknown")
        totals[mapped] += float(prob)

    best = max(LABELS, key=lambda name: totals[name])
    if best == "unknown":
        return "unknown", None, totals
    return best, totals[best], totals


def require_label(label: str) -> str:
    if label not in LABELS:
        raise ValueError(f"未知的情感标签：{label!r}")
    return label


def normalize_scores(pairs: Iterable[Tuple[str, float]]) -> Dict[str, float]:
    """给调试用：把 ``(label, prob)`` 序列按映射合并成字典。"""
    totals: Dict[str, float] = {label: 0.0 for label in LABELS}
    for raw, prob in pairs:
        totals[EMOTION2VEC_MAP.get(_split_label(raw), "unknown")] += float(prob)
    return totals
