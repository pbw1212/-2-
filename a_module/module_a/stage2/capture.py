"""Read interleaved PCM from a configured device or a recorded multichannel WAV."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

import numpy as np
import soundfile as sf

FRAME_MS = 20


@dataclass(frozen=True)
class CaptureFormat:
    sample_rate: int = 16000
    channels: int = 1

    def __post_init__(self) -> None:
        if type(self.sample_rate) is not int or not 8000 <= self.sample_rate <= 192000:
            raise ValueError("采样率须为 8000 到 192000 Hz 的整数")
        if self.sample_rate * FRAME_MS % 1000:
            raise ValueError("采样率须能按 20 ms 整帧分包")
        if type(self.channels) is not int or not 1 <= self.channels <= 32:
            raise ValueError("声道数须为 1 到 32 的整数")

    @property
    def block_samples(self) -> int:
        return self.sample_rate * FRAME_MS // 1000

    def decode(self, pcm: bytes) -> np.ndarray:
        if len(pcm) % (2 * self.channels):
            raise ValueError("原始 PCM 缺少完整采样帧")
        data = np.frombuffer(pcm, dtype="<i2").reshape(-1, self.channels)
        return data.astype(np.float32) / 32768.0

    def check_block(self, samples: np.ndarray) -> None:
        if samples.ndim != 2 or samples.shape[1] != self.channels:
            raise ValueError(f"采样块须为 N×{self.channels} 的通道矩阵")
        if len(samples) > self.block_samples or not np.isfinite(samples).all():
            raise ValueError("采样块最长 20 ms，且须由有限数值组成")


def pcm16(samples: np.ndarray) -> bytes:
    return np.clip(np.rint(samples * 32768.0), -32768, 32767).astype("<i2").tobytes()


class CaptureFailure(OSError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


@contextmanager
def open_input(fmt: CaptureFormat, device: int | str | None, *, latency: str | None = None):
    import sounddevice as sd

    try:
        with sd.RawInputStream(
            device=device,
            samplerate=fmt.sample_rate,
            channels=fmt.channels,
            dtype="int16",
            blocksize=fmt.block_samples,
            latency=latency,
        ) as stream:
            yield stream
    except sd.PortAudioError as exc:
        raise CaptureFailure("input_device", str(exc)) from exc


def read_input(stream, fmt: CaptureFormat) -> np.ndarray:
    import sounddevice as sd

    try:
        payload, overflow = stream.read(fmt.block_samples)
    except sd.PortAudioError as exc:
        raise CaptureFailure("input_device", str(exc)) from exc
    if overflow:
        raise CaptureFailure("input_overflow", "采集缓冲溢出，当前轮音频可能缺帧")
    samples = fmt.decode(bytes(payload))
    if len(samples) != fmt.block_samples:
        raise CaptureFailure("input_short_read", "采集返回了长度不足的音频块")
    return samples


def discard_pending(stream) -> None:
    import sounddevice as sd

    try:
        for _ in range(512):
            available = stream.read_available
            if available <= 0:
                break
            stream.read(available)
    except sd.PortAudioError as exc:
        raise CaptureFailure("input_device", str(exc)) from exc


def wav_blocks(path: Path, fmt: CaptureFormat) -> Iterator[np.ndarray]:
    with sf.SoundFile(path) as source:
        if (source.samplerate, source.channels) != (fmt.sample_rate, fmt.channels):
            raise ValueError(f"{path} 的采样率或声道数与回放配置不一致")
        yield from source.blocks(blocksize=fmt.block_samples, dtype="float32", always_2d=True)
