"""T7：交互提示规则的测试。"""

from __future__ import annotations

import pytest

from b_module import paths
from b_module.advisory import decide
from b_module.emotion.labels import EmotionResult
from b_module.flow.metrics import FlowMetrics


@pytest.fixture(scope="module")
def config():
    return paths.load_paralinguistic_config()


def metrics(*, pause=None, rate=None, chars=None, speech_ms=3000.0) -> FlowMetrics:
    return FlowMetrics(
        speech_ms=speech_ms,
        pause_count=1 if pause else 0,
        pause_ms_max=pause,
        pause_ms_total=pause or 0.0,
        first_speech_ms=0.0,
        last_speech_end_ms=speech_ms,
        char_count=chars,
        speech_rate_chars_per_s=rate,
    )


def test_long_pause_splits(config):
    hint = decide(metrics(pause=980.0), None, config=config)
    assert hint.interaction_hint == "split_question"
    assert "980" in hint.reason


def test_pause_below_threshold_does_not_split(config):
    assert decide(metrics(pause=500.0), None, config=config).interaction_hint == "none"


def test_slow_rate_restates(config):
    hint = decide(metrics(rate=2.0, chars=8), None, config=config)
    assert hint.interaction_hint == "restate"
    assert "语速" in hint.reason


def test_short_answer_is_not_judged_by_rate(config):
    # 2 个字 / 1 秒 = 2 字/秒，但字数不足 4，不触发重述
    assert decide(metrics(rate=2.0, chars=2), None, config=config).interaction_hint == "none"


def test_negative_emotion_restates(config):
    emotion = EmotionResult("sad", 0.82, "emotion2vec+base")
    hint = decide(metrics(rate=4.0, chars=10), emotion, config=config)
    assert hint.interaction_hint == "restate"
    assert "sad" in hint.reason


def test_short_turn_ignores_emotion(config):
    # 单个确认词（语音时长很短）上的情感分数不可靠，不据此重述
    emotion = EmotionResult("angry", 1.0, "emotion2vec+base")
    hint = decide(metrics(rate=4.0, chars=1, speech_ms=160.0), emotion, config=config)
    assert hint.interaction_hint == "none"


def test_label_without_score_never_restates(config):
    # 已拍板：只有 emotion2vec 给置信度；SenseVoice 的标签不触发"按情感重述"
    emotion = EmotionResult("sad", None, "SenseVoiceSmall")
    assert decide(metrics(rate=4.0, chars=10), emotion, config=config).interaction_hint == "none"


def test_low_confidence_emotion_ignored(config):
    emotion = EmotionResult("angry", 0.4, "emotion2vec+base")
    assert decide(metrics(rate=4.0, chars=10), emotion, config=config).interaction_hint == "none"


def test_positive_emotion_ignored(config):
    emotion = EmotionResult("happy", 0.95, "emotion2vec+base")
    assert decide(metrics(rate=4.0, chars=10), emotion, config=config).interaction_hint == "none"


def test_pause_wins_over_emotion(config):
    emotion = EmotionResult("sad", 0.9, "emotion2vec+base")
    hint = decide(metrics(pause=1000.0, rate=2.0, chars=10), emotion, config=config)
    assert hint.interaction_hint == "split_question"


def test_healthy_turn_gets_none(config):
    hint = decide(metrics(rate=4.2, chars=12), EmotionResult("neutral", 0.9, "m"), config=config)
    assert hint.interaction_hint == "none"
    assert hint.reason


def test_reason_is_reviewable(config):
    hint = decide(metrics(pause=980.0), None, config=config)
    assert hint.to_dict()["reason"].endswith("ms")
