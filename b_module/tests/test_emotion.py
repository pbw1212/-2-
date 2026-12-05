"""T6：情感标签映射与后端的测试。

模型推理测试默认跳过（首次加载要 1–3 秒），需要时：

    $env:B_RUN_MODEL_TESTS="1"; python -m pytest b_module/tests/test_emotion.py -q
"""

from __future__ import annotations

import os

import numpy as np
import pytest

from b_module import paths
from b_module.emotion import (
    EMOTION2VEC_MAP,
    LABELS,
    aggregate_emotion2vec,
    analyze,
    map_sensevoice,
    parse_tags,
)
from b_module.emotion.labels import EmotionResult, normalize_scores, require_label

E2V_LABELS = ["生气/angry", "厌恶/disgusted", "恐惧/fearful", "开心/happy", "中立/neutral",
              "其他/other", "难过/sad", "吃惊/surprised", "<unk>"]


# ------------------------------------------------------------ SenseVoice 解析
def test_parse_tags_keeps_order():
    text = "<|zh|><|NEUTRAL|><|Speech|><|withitn|>请给我挂耳鼻喉科。"
    assert parse_tags(text) == ["zh", "NEUTRAL", "Speech", "withitn"]


@pytest.mark.parametrize(
    "tag,label",
    [("HAPPY", "happy"), ("SAD", "sad"), ("ANGRY", "angry"), ("NEUTRAL", "neutral")],
)
def test_map_sensevoice(tag, label):
    assert map_sensevoice(f"<|zh|><|{tag}|><|Speech|>嗯") == (label, None)


def test_map_sensevoice_unknown_when_no_tag():
    assert map_sensevoice("没有任何标记") == ("unknown", None)
    assert map_sensevoice("") == ("unknown", None)


# ------------------------------------------------------------ emotion2vec 聚合
def probs(**weights: float) -> tuple[list[str], list[float]]:
    scores = [weights.get(_split(name), 0.0) for name in E2V_LABELS]
    return E2V_LABELS, scores


def _split(raw: str) -> str:
    return raw.split("/")[-1]


def test_aggregate_merges_disgust_into_angry():
    labels = ["生气/angry", "厌恶/disgusted", "中立/neutral"]
    label, score, totals = aggregate_emotion2vec(labels, [0.3, 0.4, 0.3])
    assert label == "angry"
    assert score == pytest.approx(0.7)
    assert totals["angry"] == pytest.approx(0.7)


def test_aggregate_unknown_wins_gives_no_score():
    labels = ["恐惧/fearful", "吃惊/surprised", "中立/neutral"]
    label, score, _ = aggregate_emotion2vec(labels, [0.5, 0.3, 0.2])
    assert label == "unknown"
    assert score is None


def test_aggregate_all_nine_labels():
    labels, scores = probs(**{"happy": 0.6, "neutral": 0.4})
    label, score, totals = aggregate_emotion2vec(labels, scores)
    assert label == "happy"
    assert score == pytest.approx(0.6)
    assert sum(totals.values()) == pytest.approx(1.0)


def test_aggregate_rejects_length_mismatch():
    with pytest.raises(ValueError):
        aggregate_emotion2vec(["happy"], [0.5, 0.5])


def test_normalize_scores_matches_aggregate():
    labels, scores = probs(**{"sad": 0.5, "neutral": 0.5})
    _, _, totals = aggregate_emotion2vec(labels, scores)
    assert normalize_scores(zip(labels, scores)) == pytest.approx(totals)


def test_mapping_covers_every_e2v_label():
    for raw in E2V_LABELS:
        assert _split(raw).lower() in EMOTION2VEC_MAP


def test_labels_and_payload():
    assert require_label("neutral") == "neutral"
    with pytest.raises(ValueError):
        require_label("excited")
    payload = EmotionResult("neutral", 0.71234, "SenseVoiceSmall").to_payload()
    assert payload == {"label": "neutral", "model": "SenseVoiceSmall", "score": 0.7123}
    assert "score" not in EmotionResult("unknown", None, "m").to_payload()
    assert set(LABELS) == {"happy", "sad", "angry", "neutral", "unknown"}


def test_analyze_rejects_unknown_backend(config):
    with pytest.raises(ValueError):
        analyze(np.zeros(1600, dtype=np.float32), 16000, "wav2vec", config)


def test_analyze_checks_sample_rate(config):
    with pytest.raises(ValueError):
        analyze(np.zeros(1600, dtype=np.float32), 8000, "sensevoice", config)


@pytest.fixture(scope="module")
def config():
    return paths.load_paralinguistic_config()


# ------------------------------------------------------------ 真模型（可选）
run_models = pytest.mark.skipif(
    os.environ.get("B_RUN_MODEL_TESTS") != "1", reason="设 B_RUN_MODEL_TESTS=1 才跑真模型"
)


def _speech_wave():
    from b_module import audio

    wav = paths.REPO_ROOT / "a_module/examples/clinic/audio/dev_02-01.wav"
    if not wav.is_file():
        pytest.skip("缺少 A 的样例音频")
    samples, rate = audio.read_wav(wav)
    if rate != 16000:
        samples = audio.resample_linear(samples, rate, 16000)
    return samples


@run_models
def test_sensevoice_real(config):
    result = analyze(_speech_wave(), 16000, "sensevoice", config)
    assert result.label in LABELS
    assert result.model == "SenseVoiceSmall"


@run_models
def test_emotion2vec_real(config):
    result = analyze(_speech_wave(), 16000, "emotion2vec", config)
    assert result.label in LABELS
    if result.score is not None:
        assert 0.0 <= result.score <= 1.0
