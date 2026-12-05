"""第二、三阶段旁路接口与无头 PCM 读取的测试。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from b_module import audio, protocol
from b_module.paralinguistic import (
    AUDIO_READY,
    RESULT,
    ParalinguisticError,
    choose_ref,
    load_audio,
    make_result,
    parse_audio_ready,
    resolve_ref,
    validate_result,
)


def audio_ready_event(**overrides) -> dict:
    payload = {
        "audio_ref": r"D:\tmp\turn3.pcm",
        "sample_rate_hz": 16000,
        "channels": 1,
        "encoding": "pcm_s16le",
        "start_audio_ms": 0.0,
        "end_audio_ms": 4200.0,
        "status": "ok",
        "final_text": "我这几天有点咳嗽",
    }
    payload.update(overrides)
    return {
        "schema_version": 1,
        "event": AUDIO_READY,
        "session_id": "s01",
        "turn_id": 3,
        "emitted_mono_ms": 15820,
        "payload": payload,
    }


# ------------------------------------------------------------------ 解析入参
def test_parse_audio_ready():
    ready = parse_audio_ready(audio_ready_event())
    assert ready.session_id == "s01"
    assert ready.turn_id == 3
    assert ready.audio_ref.name == "turn3.pcm"
    assert ready.enhanced_audio_ref is None
    assert ready.has_enhanced is False
    assert ready.duration_ms == pytest.approx(4200.0)
    assert ready.final_text == "我这几天有点咳嗽"


def test_parse_enhanced_ref():
    ready = parse_audio_ready(audio_ready_event(enhanced_audio_ref=r"D:\tmp\turn3.enhanced.pcm"))
    assert ready.has_enhanced is True
    assert ready.enhanced_audio_ref.name == "turn3.enhanced.pcm"


@pytest.mark.parametrize(
    "override",
    [
        {"encoding": "pcm_s16be"},
        {"sample_rate_hz": 8000},
        {"channels": 2},
        {"audio_ref": ""},
        {"start_audio_ms": 500.0, "end_audio_ms": 100.0},
        {"status": "cancelled"},
        {"final_text": 123},
    ],
)
def test_parse_audio_ready_rejects(override):
    with pytest.raises(ParalinguisticError):
        parse_audio_ready(audio_ready_event(**override))


def test_parse_rejects_wrong_event_name():
    event = audio_ready_event()
    event["event"] = "ASR_FINAL"
    with pytest.raises(ParalinguisticError):
        parse_audio_ready(event)


def test_release_request():
    ready = parse_audio_ready(audio_ready_event())
    assert ready.release_request() == {
        "op": "release_audio",
        "session_id": "s01",
        "turn_id": 3,
        "consumer": "B",
    }


# ------------------------------------------------------------------ 构造结果
def test_make_result_ok():
    event = make_result(
        "s01", 3,
        pause_ms_max=980.4,
        speech_ms=4200.0,
        speech_rate_chars_per_s=3.456,
        emotion={"label": "neutral", "score": 0.7123},
        interaction_hint="split_question",
        detail={"backend": "energy", "transcript_source": "asr"},
        emitted_mono_ms=15980,
    )
    payload = event["payload"]
    assert event["event"] == RESULT
    assert payload["status"] == "ok"
    assert payload["pause_ms_max"] == 980.4
    assert payload["speech_ms"] == 4200.0
    assert payload["speech_rate_chars_per_s"] == 3.46
    assert payload["emotion"]["score"] == 0.7123
    assert payload["interaction_hint"] == "split_question"
    validate_result(event)


def test_make_result_omits_missing_metrics():
    event = make_result("s01", 1, speech_ms=1200.0)
    payload = event["payload"]
    assert "pause_ms_max" not in payload
    assert "speech_rate_chars_per_s" not in payload
    assert "emotion" not in payload
    assert "interaction_hint" not in payload


def test_make_result_requires_speech_ms_when_ok():
    with pytest.raises(ParalinguisticError):
        make_result("s01", 1)


def test_make_result_unavailable_needs_nothing():
    event = make_result("s01", 2, status="unavailable")
    assert event["payload"] == {"status": "unavailable"}
    validate_result(event)


@pytest.mark.parametrize("hint", ["split_question", "restate", "none"])
def test_make_result_hint_values(hint):
    event = make_result("s01", 1, speech_ms=900.0, interaction_hint=hint)
    assert event["payload"]["interaction_hint"] == hint


def test_make_result_rejects_unknown_hint():
    with pytest.raises(ParalinguisticError):
        make_result("s01", 1, speech_ms=900.0, interaction_hint="ask_again")


@pytest.mark.parametrize(
    "emotion",
    [
        {"label": "excited", "score": 0.5},
        {"label": "happy", "score": 1.2},
        {"label": "happy", "score": -0.1},
    ],
)
def test_make_result_rejects_bad_emotion(emotion):
    with pytest.raises(ParalinguisticError):
        make_result("s01", 1, speech_ms=900.0, emotion=emotion)


def test_unknown_emotion_allows_no_score():
    event = make_result("s01", 1, speech_ms=900.0, emotion={"label": "unknown"})
    assert event["payload"]["emotion"] == {"label": "unknown"}


def test_validate_result_catches_bad_payload():
    event = make_result("s01", 1, speech_ms=900.0)
    event["payload"]["interaction_hint"] = "shout"
    with pytest.raises(ParalinguisticError):
        validate_result(event)
    event["payload"].pop("interaction_hint")
    event["payload"]["speech_ms"] = -1
    with pytest.raises(ParalinguisticError):
        validate_result(event)


def test_result_survives_json_line():
    event = make_result("s01", 4, speech_ms=1800.0, interaction_hint="restate", emitted_mono_ms=7)
    line = json.dumps(event, ensure_ascii=False)
    assert json.loads(line)["payload"]["interaction_hint"] == "restate"


def test_new_events_are_known_to_shared_protocol():
    assert AUDIO_READY in protocol.EVENT_NAMES
    assert RESULT in protocol.EVENT_NAMES


# --------------------------------------------------------------- 无头 PCM
def test_pcm16_roundtrip(tmp_path):
    samples = np.array([0, 32767, -32768, 1234, -1234], dtype="<i2")
    path = tmp_path / "turn1.pcm"
    path.write_bytes(samples.tobytes())

    decoded = audio.read_pcm16(path)
    assert decoded.dtype == np.float32
    assert decoded.shape == (5,)
    assert decoded[0] == pytest.approx(0.0)
    assert decoded[1] == pytest.approx(32767 / 32768)
    assert decoded[2] == pytest.approx(-1.0)


def test_pcm16_stereo_downmix():
    interleaved = np.array([1000, 3000, -1000, -3000], dtype="<i2")
    decoded = audio.decode_pcm16(interleaved.tobytes(), channels=2)
    assert decoded.shape == (2,)
    assert decoded[0] == pytest.approx(2000 / 32768)


@pytest.mark.parametrize("payload", [b"", b"\x01\x02\x03"])
def test_pcm16_rejects_bad_length(payload):
    with pytest.raises(audio.AudioFormatError):
        audio.decode_pcm16(payload)


def test_pcm16_rejects_missing_file(tmp_path):
    with pytest.raises(audio.AudioFormatError):
        audio.read_pcm16(tmp_path / "absent.pcm")


def test_pcm16_duration_matches_samples():
    samples = np.zeros(16000, dtype="<i2")  # 1 秒 @16k
    decoded = audio.decode_pcm16(samples.tobytes())
    assert audio.duration_ms(len(decoded), 16000) == pytest.approx(1000.0)


# ---------------------------------------------------------- 读一轮音频
def _write_pcm(path, seconds=1.0, rate=16000, value=1000):
    count = int(round(seconds * rate))
    path.write_bytes(np.full(count, value, dtype="<i2").tobytes())
    return path


def test_load_audio_checks_length(tmp_path):
    pcm = _write_pcm(tmp_path / "turn1.pcm", seconds=1.0)
    event = audio_ready_event(audio_ref=str(pcm), start_audio_ms=0.0, end_audio_ms=1000.0)
    ready = parse_audio_ready(event)
    samples = load_audio(ready)
    assert samples.shape == (16000,)
    assert samples[0] == pytest.approx(1000 / 32768)


def test_load_audio_rejects_length_mismatch(tmp_path):
    pcm = _write_pcm(tmp_path / "turn1.pcm", seconds=1.0)
    event = audio_ready_event(audio_ref=str(pcm), end_audio_ms=3000.0)
    with pytest.raises(ParalinguisticError):
        load_audio(parse_audio_ready(event))


def test_load_audio_prefers_enhanced_when_asked(tmp_path):
    original = _write_pcm(tmp_path / "turn1.pcm", value=1000)
    enhanced = _write_pcm(tmp_path / "turn1.enhanced.pcm", value=2000)
    event = audio_ready_event(audio_ref=str(original), enhanced_audio_ref=str(enhanced),
                              end_audio_ms=1000.0)
    ready = parse_audio_ready(event)
    assert choose_ref(ready, "enhanced")["fallback"] is False
    assert load_audio(ready, variant="enhanced")[0] == pytest.approx(2000 / 32768)
    assert load_audio(ready, variant="original")[0] == pytest.approx(1000 / 32768)


def test_load_audio_falls_back_when_enhanced_missing(tmp_path):
    original = _write_pcm(tmp_path / "turn1.pcm", value=1000)
    ready = parse_audio_ready(audio_ready_event(audio_ref=str(original), end_audio_ms=1000.0))
    choice = choose_ref(ready, "enhanced")
    assert choice["fallback"] is True
    assert load_audio(ready, variant="enhanced")[0] == pytest.approx(1000 / 32768)


def test_relative_ref_resolves_against_repo_root(tmp_path, monkeypatch):
    from b_module import paths as paths_module

    monkeypatch.setattr(paths_module, "REPO_ROOT", tmp_path)
    _write_pcm(tmp_path / "rel.pcm", value=1000)
    ready = parse_audio_ready(
        audio_ready_event(audio_ref="rel.pcm", end_audio_ms=1000.0)
    )
    assert resolve_ref("rel.pcm") == tmp_path / "rel.pcm"
    assert load_audio(ready)[0] == pytest.approx(1000 / 32768)


def test_load_audio_accepts_wav_files(tmp_path):
    """本地回放常常直接给 wav；带 44 字节头不能当无头 PCM 读。"""
    samples = np.full(16000, 1000, dtype="<i2")
    wav = audio.write_wav(tmp_path / "turn1.wav", samples / 32768.0, 16000)
    ready = parse_audio_ready(audio_ready_event(audio_ref=str(wav), end_audio_ms=1000.0))
    loaded = load_audio(ready)
    assert loaded.shape == (16000,)
    assert loaded[0] == pytest.approx(1000 / 32768, abs=1e-3)


def test_load_audio_rejects_wav_with_wrong_rate(tmp_path):
    wav = audio.write_wav(tmp_path / "turn1.wav", np.zeros(22050, dtype=np.float32), 22050)
    ready = parse_audio_ready(audio_ready_event(audio_ref=str(wav), end_audio_ms=1000.0))
    with pytest.raises(ParalinguisticError):
        load_audio(ready)
