"""Second-stage A owns standby, business capture, endpointing and ASR_FINAL."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date
from typing import Protocol
from uuid import uuid4

import numpy as np

from b_module import context, paths, protocol, strategies
from b_module.detector import Detector, Tick, TurnStop

from ..pcm import SAMPLE_RATE, activity
from .capture import CaptureFormat
from .frontend import Denoiser, Frontend, FrontendConfig, MonoFrame
from .turn_audio import TurnAudioStore
from .wake import WakeDetector


class Decoder(Protocol):
    def push(self, pcm: bytes) -> str: ...
    def finish(self) -> str: ...


class Recognizer(Protocol):
    def stream(self, words: tuple[str, ...] = ()) -> Decoder: ...


@dataclass
class _Turn:
    context: context.TurnContext
    frontend: Frontend
    decoder: Decoder
    detector: Detector
    partial: str = ""
    partial_updated_ms: float | None = None
    samples: int = 0
    reference: bytearray = field(default_factory=bytearray)
    recognition: bytearray = field(default_factory=bytearray)

    @property
    def key(self) -> tuple[str, int]:
        return self.context.session_id, self.context.turn_id

    @property
    def audio_ms(self) -> float:
        return self.samples * 1000 / SAMPLE_RATE


class Stage2A:
    """Serial event-loop API. Only the active session's granted round can accept PCM."""

    def __init__(
        self,
        recognizer: Recognizer,
        wake: WakeDetector,
        capture_format: CaptureFormat = CaptureFormat(),
        frontend: FrontendConfig = FrontendConfig(),
        *,
        denoiser: Denoiser | None = None,
        endpoint: str = "adaptive_question",
        endpoint_config: Mapping | None = None,
        vad_dbfs: float = -45.0,
        hotwords: Mapping[str, tuple[str, ...]] | None = None,
        audio_store: TurnAudioStore | None = None,
        trace_ticks: bool = False,
    ):
        if not -120 <= vad_dbfs <= 0:
            raise ValueError("语音活动阈值应在 -120 到 0 dBFS 之间")
        self.recognizer = recognizer
        self.wake = wake
        self.capture_format = capture_format
        self.frontend_config = frontend
        self.denoiser = denoiser
        self.endpoint_config = endpoint_config if endpoint_config is not None else paths.load_config()
        self.strategy = strategies.build_strategy(endpoint, self.endpoint_config)
        self.vad_dbfs = vad_dbfs
        self.hotwords = hotwords or {}
        self.audio_store = audio_store
        self.trace_ticks = trace_ticks

        # Validate the array setting before opening the device.
        Frontend(self.capture_format, self.frontend_config, self.denoiser)
        self.session_id: str | None = None
        self._turn: _Turn | None = None
        self._pending: context.TurnContext | None = None
        self._last_turn = 0
        self._reference_date: str | None = None
        self._reset_standby()

    @property
    def active_turn(self) -> tuple[str, int] | None:
        return None if self._turn is None else self._turn.key

    def _reset_standby(self) -> None:
        self.wake.reset()
        config = FrontendConfig(reference_channel=self.frontend_config.reference_channel)
        self._standby = Frontend(self.capture_format, config)
        self._wake_samples = 0

    def begin_session(self) -> str:
        """Start a fresh anonymous session for supervised replay or a wake hit."""
        if self.session_id is not None:
            raise ValueError("请先结束当前会话")
        self.session_id = uuid4().hex
        self._last_turn = 0
        self._pending = None
        self._reference_date = None
        self._reset_standby()
        return self.session_id

    def end_session(self, session_id: str) -> bool:
        """Call after the last reply has played, or to abort the current capture."""
        if session_id != self.session_id:
            return False
        self.session_id = None
        self._turn = None
        self._pending = None
        self._reset_standby()
        return True

    def handle_event(self, envelope: dict) -> list[dict]:
        """Consume a C context or an E gate from the group coordinator."""
        if type(envelope.get("schema_version")) is not int:
            raise protocol.ProtocolError("schema_version 须为整数")
        protocol.validate_event(envelope)
        name = envelope["event"]
        if name not in ("TURN_CONTEXT", "LISTEN_START"):
            raise protocol.ProtocolError(f"A 的接收入口只消费 TURN_CONTEXT 或 LISTEN_START，收到 {name}")
        if envelope["session_id"] != self.session_id or envelope["turn_id"] != self._last_turn + 1:
            return []

        if name == "TURN_CONTEXT":
            self._register_context(envelope)
            return []

        if self._pending is None or self._turn is not None:
            return []
        if envelope["payload"].get("mic_buffer_flushed") is not True:
            return []

        turn_context = self._pending
        self._pending = None
        self._last_turn = turn_context.turn_id
        key = turn_context.session_id, turn_context.turn_id
        try:
            self._open_turn(turn_context)
        except (OSError, RuntimeError, ValueError) as exc:
            return [
                self._final_event(key, 0.0, "error", error_code="turn_open"),
                self._diagnostic(key, "turn_open", exc),
            ]
        return []

    def _register_context(self, envelope: dict) -> None:
        payload = envelope["payload"]
        slots = payload.get("expected_slots")
        if not isinstance(slots, list) or any(not isinstance(slot, str) or not slot for slot in slots):
            raise protocol.ProtocolError("expected_slots 须为字段名数组")
        derived_slot = slots[0] if len(slots) == 1 else None
        if "expected_slot" in payload and payload["expected_slot"] != derived_slot:
            raise protocol.ProtocolError("expected_slot 与 expected_slots 不一致")
        if payload.get("dialog_phase") not in ("idle", "collecting", "confirming"):
            raise protocol.ProtocolError("dialog_phase 不合法")
        reference = payload.get("reference_date")
        if not isinstance(reference, str) or date.fromisoformat(reference).isoformat() != reference:
            raise protocol.ProtocolError("reference_date 须采用 YYYY-MM-DD")
        if self._reference_date is not None and reference != self._reference_date:
            raise protocol.ProtocolError("会话内的 reference_date 须固定")

        proposed = context.from_event(envelope)
        if self._pending is not None and proposed != self._pending:
            raise protocol.ProtocolError("轮次已登记不同的 TURN_CONTEXT")
        self._reference_date = reference
        self._pending = proposed

    def _open_turn(self, turn_context: context.TurnContext) -> None:
        phrases = self.hotwords.get(turn_context.expected_slot, self.hotwords.get("general", ()))
        front = Frontend(self.capture_format, self.frontend_config, self.denoiser)
        detector = Detector(
            turn_context.session_id, turn_context.turn_id, self.endpoint_config, self.strategy, turn_context
        )
        self._turn = _Turn(turn_context, front, self.recognizer.stream(phrases), detector)

    def _wake_result(self, word: str) -> dict:
        wake_ms = self._wake_samples * 1000 / SAMPLE_RATE
        return {
            "type": "wake",
            "session_id": self.begin_session(),
            "keyword": word,
            "audio_ms": round(wake_ms, 2),
            "emitted_mono_ms": protocol.monotonic_ms(),
        }

    def _wake_frames(self, frames: list[MonoFrame]) -> list[dict]:
        for frame in frames:
            self._wake_samples += len(frame.reference) // 2
            if word := self.wake.push(frame.reference):
                return [self._wake_result(word)]
        return []

    def push_audio(self, samples: np.ndarray, *, key: tuple[str, int] | None = None) -> list[dict]:
        """Feed one native capture block, explicitly tagged while a business round is open."""
        if self.session_id is None:
            if key is not None:
                return []
            try:
                return self._wake_frames(self._standby.push(samples))
            except (OSError, ValueError, RuntimeError) as exc:
                return self.capture_failed("wake_decode", exc)

        turn = self._turn
        if turn is None or key != turn.key:
            return []

        try:
            frames = turn.frontend.push(samples)
        except (OSError, ValueError, RuntimeError) as exc:
            return self.capture_failed("audio_frontend", exc)

        output: list[dict] = []
        for index, frame in enumerate(frames):
            try:
                tick = self._decode(turn, frame)
            except (OSError, ValueError, RuntimeError) as exc:
                return output + self.capture_failed("asr_decode", exc)
            if self.trace_ticks:
                output.append(self._tick_event(turn, tick))
            if stop := turn.detector.on_tick(tick):
                # The current native block is already accepted. Decode its buffered remainder.
                return output + [stop.to_event()] + self._finish_turn(turn, stop, frames[index + 1:])
        return output

    def _decode(self, turn: _Turn, frame: MonoFrame) -> Tick:
        _, voiced = activity(frame.recognition, self.vad_dbfs)
        text = turn.decoder.push(frame.recognition)
        turn.samples += len(frame.recognition) // 2
        if self.audio_store is not None:
            turn.reference.extend(frame.reference)
            turn.recognition.extend(frame.recognition)
        if text != turn.partial:
            turn.partial = text
            turn.partial_updated_ms = turn.audio_ms
        return Tick(turn.audio_ms, voiced, turn.partial, turn.partial_updated_ms, turn.context.turn_id)

    def _tick_event(self, turn: _Turn, tick: Tick) -> dict:
        return protocol.make_event("ASR_TICK", *turn.key, {
            "audio_ms": round(tick.audio_ms, 2),
            "is_speech": tick.is_speech,
            "partial_text": tick.partial_text if tick.partial_updated_ms is not None else None,
            "partial_updated_ms": None if tick.partial_updated_ms is None else round(tick.partial_updated_ms, 2),
            "frontend_buffered_ms": round(turn.frontend.buffered_ms, 2),
            "beam_delay_ms": round(turn.frontend.beam_delay_ms, 2),
            "direction_deg": turn.frontend.new_angle,
        })

    def finish_input(self, *, key: tuple[str, int] | None = None) -> list[dict]:
        """Finish a finite replay input. An actual detector stop has its own TURN_STOP event."""
        if self.session_id is None and key is None:
            output = self._wake_frames(self._standby.finish())
            if output:
                return output
            word = self.wake.finish()
            if word is not None:
                return [self._wake_result(word)]
            self._reset_standby()
            return []
        if self._turn is None or key != self._turn.key:
            return []
        return self._finish_turn(self._turn, None, [])

    def _finish_turn(self, turn: _Turn, stop: TurnStop | None, remainder: list[MonoFrame]) -> list[dict]:
        self._turn = None
        speech_seen = turn.detector.last_voiced_ms is not None
        try:
            for frame in remainder + turn.frontend.finish():
                tick = self._decode(turn, frame)
                speech_seen = speech_seen or tick.is_speech
            text = turn.decoder.finish().strip()
        except (OSError, ValueError, RuntimeError) as exc:
            return [
                self._final_event(turn.key, turn.audio_ms, "error", error_code="asr_finalize"),
                self._diagnostic(turn.key, "asr_finalize", exc),
            ]
        reason = stop.reason if stop is not None else "input_ended"
        if reason == "timeout":
            final = self._final_event(turn.key, turn.audio_ms, "error", error_code="endpoint_timeout")
        elif reason == "no_speech" or not speech_seen or not text:
            final = self._final_event(turn.key, turn.audio_ms, "no_input")
        else:
            final = self._final_event(turn.key, turn.audio_ms, "ok", text=text)
        output = [final]
        if self.audio_store is not None and turn.reference and final["payload"]["status"] != "error":
            try:
                refs = self.audio_store.publish(turn.key, bytes(turn.reference), bytes(turn.recognition))
            except OSError as exc:
                output.append(self._diagnostic(turn.key, "audio_ref", exc))
            else:
                output.append({
                    **final,
                    "event": "TURN_AUDIO_READY",
                    "emitted_mono_ms": protocol.monotonic_ms(),
                    "payload": {
                        **refs,
                        "sample_rate_hz": SAMPLE_RATE,
                        "channels": 1,
                        "encoding": "pcm_s16le",
                        "start_audio_ms": 0.0,
                        "end_audio_ms": final["payload"]["end_audio_ms"],
                    },
                })
        return output

    def capture_failed(self, error_code: str, exc: Exception) -> list[dict]:
        """Close the active turn once after a capture or decoding failure."""
        turn, self._turn = self._turn, None
        if turn is None:
            if self.session_id is None:
                self._reset_standby()
            return [{"type": "diagnostic", "error_code": error_code, "message": str(exc)}]
        return [
            self._final_event(turn.key, turn.audio_ms, "error", error_code=error_code),
            self._diagnostic(turn.key, error_code, exc),
        ]

    @staticmethod
    def _diagnostic(key: tuple[str, int], code: str, exc: Exception) -> dict:
        return {"type": "diagnostic", "session_id": key[0], "turn_id": key[1],
                "error_code": code, "message": str(exc)}

    @staticmethod
    def _final_event(
        key: tuple[str, int], audio_ms: float, status: str, *,
        text: str | None = None, error_code: str | None = None,
    ) -> dict:
        payload = {
            "status": status,
            "final_text": text,
            "start_audio_ms": 0.0,
            "end_audio_ms": round(audio_ms, 2),
        }
        if error_code is not None:
            payload["error_code"] = error_code
        return protocol.make_event("ASR_FINAL", *key, payload)
