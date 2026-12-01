"""Independent standby detectors. Both consume the same 16 kHz PCM frames."""

from __future__ import annotations

from collections import deque
from pathlib import Path
from typing import Protocol

from ..pcm import SAMPLE_RATE, activity, duration_ms, float_samples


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


class KeywordSpotterWake:
    def __init__(self, model_dir: Path, keywords: Path, word: str, threads: int):
        import sherpa_onnx

        suffix = "epoch-12-avg-2-chunk-16-left-64.int8.onnx"
        assets = {
            "tokens": model_dir / "tokens.txt",
            "encoder": model_dir / f"encoder-{suffix}",
            "decoder": model_dir / f"decoder-{suffix}",
            "joiner": model_dir / f"joiner-{suffix}",
            "keywords_file": keywords,
        }
        for path in assets.values():
            if not path.is_file():
                raise FileNotFoundError(f"缺少 KWS 文件 {path}")
        self._spotter = sherpa_onnx.KeywordSpotter(
            **{name: str(path.resolve()) for name, path in assets.items()},
            num_threads=threads,
            provider="cpu",
        )
        self._word = word
        self.reset()

    def reset(self) -> None:
        self._stream = self._spotter.create_stream()

    def _decode(self) -> str | None:
        while self._spotter.is_ready(self._stream):
            self._spotter.decode_stream(self._stream)
            found = self._spotter.get_result(self._stream)
            if found:
                self._spotter.reset_stream(self._stream)
                if found == self._word:
                    return found
        return None

    def push(self, pcm: bytes) -> str | None:
        self._stream.accept_waveform(SAMPLE_RATE, float_samples(pcm))
        return self._decode()

    def finish(self) -> str | None:
        # Match the offline KWS examples, where the end of a clip supplies trailing silence.
        self._stream.accept_waveform(SAMPLE_RATE, [0.0] * (SAMPLE_RATE // 2))
        self._stream.input_finished()
        found = self._decode()
        self.reset()
        return found
