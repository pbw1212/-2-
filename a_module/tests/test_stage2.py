from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import time

import numpy as np
import pytest

from b_module import paths, protocol

from a_module.module_a.stage2.array import SOUND_SPEED_M_S, unit_directions
from a_module.module_a.stage2.capture import CaptureFormat
from a_module.module_a.stage2.frontend import ArrayConfig, Frontend, FrontendConfig
from a_module.module_a.stage2.runtime import Stage2A
from a_module.module_a.stage2.turn_audio import TurnAudioStore


class RecorderDecoder:
    def __init__(self):
        self.text = ""
        self.had_voice = False

    def push(self, pcm: bytes) -> str:
        voiced = np.max(np.abs(np.frombuffer(pcm, "<i2").astype(np.int32))) > 1000
        if voiced and not self.had_voice:
            self.text += "我这几天有点咳" if not self.text else "晚上更明显"
        self.had_voice = voiced
        return self.text

    def finish(self) -> str:
        return self.text


class RecorderRecognizer:
    def stream(self, words=()):
        return RecorderDecoder()


class StubWake:
    def __init__(self):
        self.inputs = 0

    def reset(self):
        pass

    def push(self, pcm):
        self.inputs += 1
        return "你好助手"

    def finish(self):
        return None


SILENCE = np.zeros((320, 1), dtype=np.float32)
SPEECH = np.full((320, 1), 0.2, dtype=np.float32)


def turn_context(session: str, turn: int, question: str, **values):
    return protocol.make_event("TURN_CONTEXT", session, turn, {
        "dialog_phase": "confirming" if question == "yes_no" else "collecting",
        "question_type": question,
        "expected_slots": [],
        "expected_slot": None,
        "reference_date": "2026-12-01",
        **values,
    })


def listen(session: str, turn: int, *, flushed: bool = True):
    return protocol.make_event("LISTEN_START", session, turn, {"mic_buffer_flushed": flushed})


def feed(app: Stage2A, key: tuple[str, int], *runs) -> list[dict]:
    events = []
    for data, count in runs:
        for _ in range(count):
            events.extend(app.push_audio(data, key=key))
    return events


def select(events: list[dict], name: str) -> list[dict]:
    return [event for event in events if event.get("event") == name]


def test_wake_gated_two_turns_follow_the_same_session(tmp_path):
    store = TurnAudioStore(tmp_path)
    try:
        wake = StubWake()
        app = Stage2A(RecorderRecognizer(), wake, audio_store=store, trace_ticks=True)
        wake_event, = app.push_audio(SPEECH)
        session = wake_event["session_id"]
        assert wake_event["type"] == "wake"
        assert app.push_audio(SPEECH) == []
        assert wake.inputs == 1
        app.handle_event(listen(session, 1))
        assert app.active_turn is None
        app.handle_event(turn_context(session, 1, "open"))
        app.handle_event(listen(session, 1, flushed=False))
        assert app.active_turn is None

        app.handle_event(listen(session, 1))
        first = session, 1
        assert app.active_turn == first
        assert app.push_audio(SPEECH) == []
        assert app.push_audio(SPEECH, key=("old-session", 1)) == []
        records = feed(app, first, (SPEECH, 12), (SILENCE, 50), (SPEECH, 11), (SILENCE, 90))
        stop, = select(records, "TURN_STOP")
        final, = select(records, "ASR_FINAL")
        audio, = select(records, "TURN_AUDIO_READY")
        ticks = select(records, "ASR_TICK")
        assert final["payload"]["final_text"] == "我这几天有点咳晚上更明显"
        assert final["payload"]["end_audio_ms"] == stop["payload"]["decision_audio_ms"] == 2960
        assert ticks[50]["payload"]["partial_updated_ms"] == 20
        assert ticks[-1]["payload"]["audio_ms"] == 2960
        raw = Path(audio["payload"]["audio_ref"])
        assert raw.stat().st_size == 2960 * 32
        stream = np.frombuffer(raw.read_bytes(), dtype="<i2")
        assert not stream[320 * 12:320 * 62].any()
        assert "enhanced_audio_ref" not in audio["payload"]

        # A ignores both the tail of the previous round and the speaker during a failed retry.
        app.handle_event(turn_context(session, 2, "yes_no"))
        assert app.handle_event(listen(session, 1)) == []
        assert app.push_audio(SPEECH, key=first) == []
        assert app.push_audio(SPEECH) == []
        assert app.active_turn is None
        app.handle_event(listen(session, 2))
        second = session, 2
        assert app.active_turn == second
        assert app.handle_event(listen(session, 2)) == []
        assert app.push_audio(SPEECH, key=first) == []
        out = feed(app, second, (SPEECH, 8), (SILENCE, 40))
        final, = select(out, "ASR_FINAL")
        stop, = select(out, "TURN_STOP")
        assert (final["session_id"], final["turn_id"]) == second
        assert stop["payload"]["decision_audio_ms"] == 760
        assert app.finish_input(key=second) == []
        assert app.end_session(session)
        assert app.handle_event(listen(session, 2)) == []
        assert app.push_audio(SPEECH)[0]["session_id"] != session

        store.release(first, "B")
        assert raw.is_file()
        store.release(first, "D")
        assert not raw.exists()
    finally:
        store.close()


@pytest.mark.parametrize(("key_delta", "parameter"), [
    ({"expected_slots": ["duration"], "expected_slot": "other"}, "expected_slot"),
    ({"reference_date": "20261201"}, "reference_date"),
    ({"expected_slots": ["duration", 3]}, "expected_slots"),
])
def test_reject_incompatible_context(key_delta, parameter):
    app = Stage2A(RecorderRecognizer(), StubWake())
    session = app.begin_session()
    with pytest.raises(ValueError, match=parameter):
        app.handle_event(turn_context(session, 1, "open", **key_delta))
    app.handle_event(listen(session, 1))
    assert app.active_turn is None


def test_context_reference_date_stays_fixed_across_midnight():
    app = Stage2A(RecorderRecognizer(), StubWake())
    session = app.begin_session()
    app.handle_event(turn_context(session, 1, "open"))
    app.handle_event(listen(session, 1))
    app.finish_input(key=(session, 1))
    with pytest.raises(ValueError, match="reference_date"):
        app.handle_event(turn_context(session, 2, "yes_no", reference_date="2026-12-02"))


def test_missing_question_type_uses_explicit_fallback_wait():
    app = Stage2A(RecorderRecognizer(), StubWake())
    session = app.begin_session()
    event = turn_context(session, 1, "open")
    del event["payload"]["question_type"]
    app.handle_event(event)
    app.handle_event(listen(session, 1))
    stop, = select(feed(app, (session, 1), (SPEECH, 5), (SILENCE, 60)), "TURN_STOP")
    assert stop["payload"]["decision_audio_ms"] == 1000  # 100 ms speech + 900 ms fallback


@pytest.mark.parametrize(("frames", "stop_reason", "status"), [
    (SILENCE, "no_speech", "no_input"),
    (SPEECH, "timeout", "error"),
])
def test_silence_and_watchdog_have_distinct_final_statuses(frames, stop_reason, status):
    config = deepcopy(paths.load_config())
    config["limits"].update(no_speech_ms=80, hard_cap_ms=160)
    app = Stage2A(RecorderRecognizer(), StubWake(), endpoint_config=config)
    session = app.begin_session()
    app.handle_event(turn_context(session, 1, "open"))
    app.handle_event(listen(session, 1))
    key = (session, 1)
    out = feed(app, key, (frames, 15))
    stop, = select(out, "TURN_STOP")
    final, = select(out, "ASR_FINAL")
    assert stop["payload"]["reason"] == stop_reason
    assert final["payload"]["status"] == status
    assert final["payload"]["final_text"] is None
    assert ("error_code" in final["payload"]) == (status == "error")
    assert app.finish_input(key=key) == []


def test_input_overflow_ends_once_with_last_submitted_sample():
    app = Stage2A(RecorderRecognizer(), StubWake())
    session = app.begin_session()
    key = session, 1
    app.handle_event(turn_context(*key, "open"))
    app.handle_event(listen(*key))
    feed(app, key, (SPEECH, 2))
    final, = select(app.capture_failed("input_overflow", OSError("lost frame")), "ASR_FINAL")
    assert final["payload"] == {
        "status": "error", "final_text": None, "start_audio_ms": 0.0, "end_audio_ms": 40.0,
        "error_code": "input_overflow",
    }
    assert app.finish_input(key=key) == []


def test_native_resampling_flushes_exact_paired_tracks():
    fmt = CaptureFormat(48000, 2)
    front = Frontend(fmt, FrontendConfig(reference_channel=1))
    frames = []
    rng = np.random.default_rng(0)
    for size in [960] * 7 + [333]:
        source = rng.uniform(-0.2, 0.2, (size, 2)).astype(np.float32)
        frames.extend(front.push(source))
    frames.extend(front.finish())
    assert sum(len(frame.recognition) // 2 for frame in frames) == (960 * 7 + 333) // 3
    assert all(frame.reference == frame.recognition for frame in frames)
    assert front.finish() == []


class BufferedResampler:
    def __init__(self):
        self.pending = np.empty((0, 2), dtype=np.float32)

    def resample_chunk(self, tracks, last=False):
        self.pending = np.concatenate((self.pending, tracks))
        if not last and len(self.pending) < 1600:
            return np.empty((0, 2), dtype=np.float32)
        ready, self.pending = self.pending, np.empty((0, 2), dtype=np.float32)
        return ready


def test_buffered_tail_already_accepted_at_decision_is_decoded_and_referenced(tmp_path, monkeypatch):
    monkeypatch.setattr("a_module.module_a.stage2.frontend.resampler", lambda *_: BufferedResampler())
    store = TurnAudioStore(tmp_path)
    try:
        config = deepcopy(paths.load_config())
        config["limits"]["no_speech_ms"] = 80
        app = Stage2A(
            RecorderRecognizer(), StubWake(),
            endpoint_config=config, audio_store=store,
        )
        session = app.begin_session()
        key = session, 1
        app.handle_event(turn_context(*key, "open"))
        app.handle_event(listen(*key))
        records = feed(app, key, (SILENCE, 5))
        stop, = select(records, "TURN_STOP")
        final, = select(records, "ASR_FINAL")
        ready, = select(records, "TURN_AUDIO_READY")
        assert stop["payload"]["decision_audio_ms"] == 80
        assert final["payload"]["end_audio_ms"] == 100
        assert Path(ready["payload"]["audio_ref"]).stat().st_size == 3200
    finally:
        store.close()


@pytest.mark.parametrize("angle", [0, 90, -55])
def test_array_arrival_convention_and_causal_beamformer(angle):
    fmt = CaptureFormat(48000, 6)
    points = unit_directions(np.arange(0, 360, 60)) * 0.05
    array = ArrayConfig(tuple(range(6)), tuple(map(tuple, points)))
    config = FrontendConfig(array=array, locate=True, beamform=True, direction_interval_ms=20)
    front = Frontend(fmt, config)
    native_idx = np.arange(-256, 10 * fmt.block_samples + 256)
    source = np.random.default_rng(10).normal(0, 0.08, len(native_idx))
    delays = -(points @ unit_directions(angle)) * fmt.sample_rate / SOUND_SPEED_M_S
    indices = np.arange(10 * fmt.block_samples)
    captured = np.column_stack([np.interp(indices - delay, native_idx, source) for delay in delays])
    frames = []
    estimates = []
    for samples in np.split(captured.astype(np.float32), 10):
        frames.extend(front.push(samples))
        estimates.append(front.new_angle)
    frames.extend(front.finish())
    assert abs((float(np.median(estimates)) - angle + 180) % 360 - 180) <= 10
    assert sum(len(frame.recognition) // 2 for frame in frames) == 3200
    assert any(frame.reference != frame.recognition for frame in frames)


def test_audio_reference_expires_without_consumer_acknowledgment(tmp_path):
    store = TurnAudioStore(tmp_path, ttl_seconds=0.1)
    try:
        refs = store.publish(("session", 1), b"\0\0", b"\x01\0")
        files = [Path(path) for path in refs.values()]
        deadline = time.monotonic() + 2
        while any(path.exists() for path in files) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert not any(path.exists() for path in files)
    finally:
        store.close()


def test_failed_capture_discards_only_its_unfinished_wav(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from a_module.module_a.stage2 import __main__ as cli
    from a_module.module_a.stage2.capture import CaptureFailure

    output = tmp_path / "capture.wav"
    monkeypatch.setattr(cli, "open_input", lambda *_: nullcontext(None))
    captured = iter((SPEECH,))

    def broken_read(*_):
        block = next(captured, None)
        if block is None:
            raise CaptureFailure("input_overflow", "recording interrupted")
        return block

    monkeypatch.setattr(cli, "read_input", broken_read)
    with pytest.raises(CaptureFailure, match="recording interrupted"):
        cli.capture(CaptureFormat(), None, output, 0.06)
    assert not output.exists()
    output.write_bytes(b"existing sample")
    with pytest.raises(FileExistsError):
        cli.capture(CaptureFormat(), None, output, 0.06)
    assert output.read_bytes() == b"existing sample"
