"""Streaming wake detection from 16 kHz PCM frames."""

from __future__ import annotations

from collections import deque
from typing import Protocol

from ..pcm import activity, duration_ms


class WakeDetector(Protocol):
    def reset(self) -> None: ...
    def push(self, pcm: bytes) -> str | None: ...
    def finish(self) -> str | None: ...


class TranscriptionWake:
    """Bounded streaming transcription with a short pre-roll before voiced frames."""

    def __init__(self, recognizer, word: str, vad_dbfs: float):
        self._recognizer = recognizer
        self._word = word
        self._vad_dbfs = vad_dbfs
        self._recent: deque[bytes] = deque(maxlen=15)
        self.reset()

    def reset(self) -> None:
        self._stream = None
        self._recent.clear()
        self._elapsed = 0.0
        self._silence = 0.0

    def _match(self, text: str) -> str | None:
        return self._word if self._word in "".join(text.split()) else None

    def push(self, pcm: bytes) -> str | None:
        _, voiced = activity(pcm, self._vad_dbfs)
        elapsed = duration_ms(pcm)

        if self._stream is None:
            self._recent.append(pcm)
            if not voiced:
                return None
            self._stream = self._recognizer.stream()
            text = self._stream.push(b"".join(self._recent))
        else:
            text = self._stream.push(pcm)
            self._recent.append(pcm)

        self._elapsed += elapsed
        self._silence = 0.0 if voiced else self._silence + elapsed
        found = self._match(text)
        if found is not None:
            self.reset()
            return found
        if self._silence >= 800 or self._elapsed >= 8000:
            recent = tuple(self._recent) if voiced else ()
            found = self.finish()
            if found is None:
                self._recent.extend(recent)
            return found
        return None

    def finish(self) -> str | None:
        found = self._match(self._stream.finish()) if self._stream is not None else None
        self.reset()
        return found
