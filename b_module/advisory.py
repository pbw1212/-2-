"""交互提示：把语流与情感换成"下一问怎么问"。

输出只有三种，交给 C 决定最终话术：

* ``split_question``：本轮出现长停顿 → 下一问把"持续时间 + 是否还有其他不适"拆成两次；
* ``restate``：语速过慢或高置信负向情感 → 下一问换短句重述；
* ``none``：不做调整，沿用默认问法。

优先级：长停顿 > 语速 > 情感。长停顿最接近"一句话塞多个信息点"的直接证据；
情感只在置信足够时才用，避免把中性样本读成负向。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Optional

from .emotion.labels import EmotionResult
from .flow.metrics import FlowMetrics

HINTS = ("none", "split_question", "restate")


@dataclass(frozen=True)
class Hint:
    interaction_hint: str
    reason: str

    def to_dict(self) -> dict:
        return {"interaction_hint": self.interaction_hint, "reason": self.reason}


def decide(
    metrics: FlowMetrics,
    emotion: Optional[EmotionResult],
    *,
    config: Mapping,
) -> Hint:
    """按配置里的阈值给出提示与可复核的原因。"""
    cfg = config["advisory"]

    split_ms = float(cfg["split_pause_ms"])
    if metrics.pause_ms_max is not None and metrics.pause_ms_max >= split_ms:
        return Hint(
            "split_question",
            f"最长停顿 {metrics.pause_ms_max:.0f} ms ≥ {split_ms:.0f} ms",
        )

    rate = metrics.speech_rate_chars_per_s
    rate_floor = float(cfg["restate_rate_chars_per_s"])
    min_chars = int(cfg.get("rate_min_chars", 4))
    if rate is not None and rate < rate_floor and (metrics.char_count or 0) >= min_chars:
        return Hint(
            "restate",
            f"语速 {rate:.1f} 字/秒 < {rate_floor:.1f}（{metrics.char_count} 字）",
        )

    if emotion is not None:
        labels = set(cfg.get("restate_emotions", ("sad", "angry")))
        floor = float(cfg.get("emotion_min_score", 0.6))
        # 太短的轮次（如单个确认词）情感分数不可靠（TTS 的 "对" 被判成 angry 1.0），
        # 只对有足够语音时长的轮次使用情感线索。
        min_speech = float(cfg.get("emotion_min_speech_ms", 300.0))
        # 已拍板：情感置信度只由 emotion2vec 提供。SenseVoice 没有分数（score=None），
        # 只作标签对照，不参与"按情感重述"，避免拿无置信度的标签触发策略。
        score = emotion.score
        if (metrics.speech_ms >= min_speech and emotion.label in labels
                and score is not None and score >= floor):
            return Hint(
                "restate",
                f"情感 {emotion.label} 置信 {score:.2f} ≥ {floor:.2f}",
            )

    return Hint("none", "未触发拆问或重述")

