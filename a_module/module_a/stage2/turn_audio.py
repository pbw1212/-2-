"""Session-local PCM references for B and D."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from threading import Lock, Timer
from uuid import uuid4


@dataclass
class _Audio:
    paths: tuple[Path, ...]
    waiting: set[str]
    timeout: Timer


class TurnAudioStore:
    """Keep immutable PCM files until both consumers acknowledge or the TTL expires."""

    def __init__(self, directory: Path, ttl_seconds: float = 60.0):
        if not 0 < ttl_seconds <= 3600:
            raise ValueError("轮次音频的保留秒数须大于 0 且至多为 3600")
        self.directory = directory.resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds
        self._entries: dict[tuple[str, int], _Audio] = {}
        self._lock = Lock()

    def publish(self, key: tuple[str, int], reference: bytes, enhanced: bytes) -> dict[str, str]:
        if not reference or len(reference) % 2 or len(reference) != len(enhanced):
            raise ValueError("轮次音频须包含配对的完整 PCM 采样")
        with self._lock:
            if key in self._entries:
                raise ValueError("轮次音频已经发布")
            stem = uuid4().hex
            original = self.directory / f"{stem}.pcm"
            paths = [original]
            refs = {"audio_ref": str(original)}
            try:
                original.write_bytes(reference)
                if reference != enhanced:
                    processed = self.directory / f"{stem}.enhanced.pcm"
                    paths.append(processed)
                    processed.write_bytes(enhanced)
                    refs["enhanced_audio_ref"] = str(processed)
            except OSError:
                for path in paths:
                    path.unlink(missing_ok=True)
                raise
            timer = Timer(self.ttl_seconds, self._expire, args=(key,))
            timer.daemon = True
            self._entries[key] = _Audio(tuple(paths), {"B", "D"}, timer)
            timer.start()
        return refs

    def release(self, key: tuple[str, int], consumer: str) -> None:
        if consumer not in ("B", "D"):
            raise ValueError("轮次音频的接收方须为 B 或 D")
        with self._lock:
            audio = self._entries.get(key)
            if audio is None:
                return
            audio.waiting.discard(consumer)
            if not audio.waiting:
                self._delete(key, audio)

    def _delete(self, key: tuple[str, int], audio: _Audio) -> None:
        try:
            for path in audio.paths:
                path.unlink(missing_ok=True)
        except PermissionError:
            # A Windows reader may still hold the file when the TTL elapses.
            audio.timeout.cancel()
            retry = Timer(1.0, self._expire, args=(key,))
            retry.daemon = True
            audio.timeout = retry
            retry.start()
            return
        audio.timeout.cancel()
        del self._entries[key]

    def _expire(self, key: tuple[str, int]) -> None:
        with self._lock:
            audio = self._entries.get(key)
            if audio is not None:
                self._delete(key, audio)

    def close(self) -> None:
        with self._lock:
            for key, audio in tuple(self._entries.items()):
                self._delete(key, audio)
