"""T4/T5：语流分段与指标的测试。"""

from __future__ import annotations

import numpy as np
import pytest

from b_module import audio, paths
from b_module.flow import Segment, count_chars, detect, detect_energy, measure, pauses_between
from b_module.flow.segments import _merge, _drop_short

SR = 16_000
FRAME = 20


@pytest.fixture(scope="module")
def config():
    return paths.load_paralinguistic_config()


def tone(duration_ms: float, amplitude: float = 0.3, freq: float = 220.0) -> np.ndarray:
    n = int(round(SR * duration_ms / 1000.0))
    t = np.arange(n) / SR
    return (amplitude * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(duration_ms: float) -> np.ndarray:
    return np.zeros(int(round(SR * duration_ms / 1000.0)), dtype=np.float32)


# ---------------------------------------------------------------- 分段后端
def test_energy_finds_two_speech_regions(config):
    samples = np.concatenate([silence(1000), tone(500), silence(1000), tone(500), silence(1000)])
    segments = detect_energy(samples, SR, config)
    assert len(segments) == 2
    assert segments[0].duration_ms == pytest.approx(500, abs=FRAME * 2)
    gap = segments[1].start_ms - segments[0].end_ms
    assert gap == pytest.approx(1000, abs=FRAME * 2)


def test_energy_merges_short_gaps(config):
    samples = np.concatenate([tone(400), silence(100), tone(400)])
    segments = detect_energy(samples, SR, config)  # merge_gap=200 > 100
    assert len(segments) == 1
    assert segments[0].duration_ms == pytest.approx(900, abs=FRAME * 3)


def test_energy_drops_short_blips(config):
    samples = np.concatenate([silence(500), tone(40), silence(500)])
    assert detect_energy(samples, SR, config) == []


def test_detect_rejects_unknown_backend(config):
    with pytest.raises(ValueError):
        detect(np.zeros(1600, dtype=np.float32), SR, "webrtc", config=config)


def test_merge_and_drop_helpers():
    segs = [Segment(0, 100), Segment(150, 300), Segment(900, 950)]
    assert _merge(segs, merge_gap_ms=100) == [Segment(0, 300), Segment(900, 950)]
    assert _drop_short(segs, min_speech_ms=120) == [Segment(150, 300)]


@pytest.mark.skipif(not pytest.importorskip("silero_vad", reason="未安装 silero-vad"), reason="no silero")
def test_silero_on_real_speech(config):
    wav = paths.REPO_ROOT / "a_module/examples/clinic/audio/dev_02-01.wav"
    if not wav.is_file():
        pytest.skip("缺少 A 的样例音频")
    samples, rate = audio.read_wav(wav)
    if rate != SR:
        samples = audio.resample_linear(samples, rate, SR)
    segments = detect(samples, SR, "silero", config=config)
    assert segments, "Silero 应在一段语音上给出至少一段区间"
    assert all(seg.end_ms > seg.start_ms for seg in segments)


# ---------------------------------------------------------------- 语流指标
def segs(*pairs) -> list[Segment]:
    return [Segment(a, b) for a, b in pairs]


def test_measure_counts_pauses_between_speech(config):
    metrics = measure(segs((0, 1000), (2000, 3000)), config=config, transcript="我想约康复科")
    assert metrics.speech_ms == pytest.approx(2000.0)
    assert metrics.pause_count == 1
    assert metrics.pause_ms_max == pytest.approx(1000.0)
    assert metrics.char_count == 6
    assert metrics.speech_rate_chars_per_s == pytest.approx(3.0)


def test_measure_ignores_head_and_tail_silence(config):
    # 首段从 800 ms 才开始、末段之后还有 2 s 静音：都不算停顿
    metrics = measure(segs((800, 1800), (2600, 3600)), config=config)
    assert metrics.pause_count == 1
    assert metrics.first_speech_ms == pytest.approx(800.0)
    assert metrics.last_speech_end_ms == pytest.approx(3600.0)


def test_measure_ignores_short_gaps(config):
    metrics = measure(segs((0, 500), (600, 900)), config=config)  # 间隔 100 < 200
    assert metrics.pause_count == 0
    assert metrics.pause_ms_max is None


def test_measure_without_transcript_has_no_rate(config):
    metrics = measure(segs((0, 1000)), config=config, transcript=None)
    assert metrics.speech_rate_chars_per_s is None
    assert metrics.char_count is None


def test_measure_with_empty_transcript_has_no_rate(config):
    metrics = measure(segs((0, 1000)), config=config, transcript="，。！")
    assert metrics.char_count is None
    assert metrics.speech_rate_chars_per_s is None


def test_measure_empty_audio(config):
    metrics = measure([], config=config)
    assert metrics.speech_ms == 0.0
    assert metrics.pause_count == 0
    assert metrics.pause_ms_max is None
    assert metrics.first_speech_ms is None


def test_count_chars_strips_punctuation():
    assert count_chars("对，。") == 1
    assert count_chars("12 月 5 日") == 5
    assert count_chars("") is None


def test_pauses_between_respects_min_pause():
    # 间隔 100 ms（<200）不计入；700 ms 计入
    gaps = pauses_between(segs((0, 100), (200, 300), (1000, 1100)), min_pause_ms=200)
    assert gaps == [pytest.approx(700.0)]
