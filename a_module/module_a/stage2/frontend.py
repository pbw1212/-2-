"""Keep capture, array processing and the 16 kHz ASR clock separate."""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Protocol

import numpy as np

from ..pcm import FRAME_BYTES, SAMPLE_RATE
from .array import DelayAndSum, GccPhat, geometry
from .capture import CaptureFormat, FRAME_MS, pcm16


class Denoiser(Protocol):
    def push(self, samples: np.ndarray) -> np.ndarray: ...
    def flush(self) -> np.ndarray: ...
    def reset(self) -> None: ...


class Gtcrn:
    """Use the streaming GTCRN export with sherpa-onnx metadata."""

    def __init__(self, path: Path, threads: int = 1):
        import sherpa_onnx as sherpa

        if not path.is_file():
            raise FileNotFoundError(f"缺少 GTCRN 模型 {path}")
        model = sherpa.OfflineSpeechDenoiserModelConfig(
            gtcrn=sherpa.OfflineSpeechDenoiserGtcrnModelConfig(model=str(path.resolve())),
            num_threads=threads,
        )
        self._denoiser = sherpa.OnlineSpeechDenoiser(sherpa.OnlineSpeechDenoiserConfig(model=model))
        if self._denoiser.sample_rate != SAMPLE_RATE:
            raise ValueError("GTCRN 模型须输出 16 kHz 音频")

    def push(self, samples: np.ndarray) -> np.ndarray:
        if not len(samples):
            return samples
        return np.asarray(self._denoiser.run(samples, SAMPLE_RATE).samples, dtype=np.float32)

    def flush(self) -> np.ndarray:
        return np.asarray(self._denoiser.flush().samples, dtype=np.float32)

    def reset(self) -> None:
        self._denoiser.reset()


@dataclass(frozen=True)
class ArrayConfig:
    channels: tuple[int, ...]
    positions_m: tuple[tuple[float, float], ...]

    @classmethod
    def read(cls, path: Path) -> ArrayConfig:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        try:
            config = cls(tuple(data["channels"]), tuple(tuple(p) for p in data["positions_m"]))
        except (KeyError, TypeError) as exc:
            raise ValueError("阵列配置须提供 channels 和 positions_m") from exc
        if len(config.channels) != len(config.positions_m):
            raise ValueError("阵列声道与坐标数量须相同")
        geometry(config.positions_m)
        return config


@dataclass(frozen=True)
class FrontendConfig:
    reference_channel: int = 0
    array: ArrayConfig | None = None
    locate: bool = False
    beamform: bool = False
    fixed_angle: float | None = None
    direction_dbfs: float = -45.0
    direction_interval_ms: int = 100


@dataclass(frozen=True)
class MonoFrame:
    reference: bytes
    recognition: bytes


def resampler(sample_rate: int, channels: int):
    if sample_rate == SAMPLE_RATE:
        return None
    import soxr

    return soxr.ResampleStream(sample_rate, SAMPLE_RATE, channels, dtype="float32", quality="LQ")


class Frontend:
    """Yield paired PCM tracks on the exact same 16 kHz sample timeline."""

    def __init__(self, fmt: CaptureFormat, config: FrontendConfig, denoiser: Denoiser | None = None):
        self.format = fmt
        self.config = config
        if type(config.reference_channel) is not int or not 0 <= config.reference_channel < fmt.channels:
            raise ValueError("单通道基准必须选择实际采集到的声道")
        if not -120 <= config.direction_dbfs <= 0 or config.direction_interval_ms < FRAME_MS:
            raise ValueError("定位音量阈值或更新间隔不合法")
        if config.fixed_angle is not None and not math.isfinite(config.fixed_angle):
            raise ValueError("固定来向须为有限角度")
        if config.beamform and not config.locate and config.fixed_angle is None:
            raise ValueError("波束形成需要定位器或固定来向")

        self._channels: tuple[int, ...] = ()
        self._locator: GccPhat | None = None
        self._beam: DelayAndSum | None = None
        if config.locate or config.beamform:
            if config.array is None:
                raise ValueError("请提供实测声道映射和阵列坐标")
            self._channels = config.array.channels
            if (len(self._channels) != len(config.array.positions_m)
                    or len(set(self._channels)) != len(self._channels)
                    or any(type(ch) is not int or not 0 <= ch < fmt.channels for ch in self._channels)):
                raise ValueError("阵列配置的麦克风声道不合法")
            points = geometry(config.array.positions_m)
            if config.locate:
                self._locator = GccPhat(points, fmt.sample_rate, fmt.block_samples)
            if config.beamform:
                self._beam = DelayAndSum(points, fmt.sample_rate)
                if 2 * self._beam.delay_samples >= fmt.block_samples:
                    raise ValueError("阵列跨距与 20 ms 波束块不匹配")

        self._resampler = resampler(fmt.sample_rate, 2)
        self._denoiser = denoiser
        if self._denoiser is not None:
            self._denoiser.reset()
        self._reference = bytearray()
        self._recognition = bytearray()
        self._native_samples = 0
        self._submitted_samples = 0
        self._next_direction_at = 0
        self._closed = False
        self.angle: float | None = config.fixed_angle
        self.new_angle: int | None = None

    @property
    def buffered_ms(self) -> float:
        native_ms = self._native_samples * 1000 / self.format.sample_rate
        mono_ms = self._submitted_samples * 1000 / SAMPLE_RATE
        return max(0.0, native_ms - mono_ms)

    @property
    def beam_delay_ms(self) -> float:
        return 0.0 if self._beam is None else self._beam.delay_samples * 1000 / self.format.sample_rate

    def _locate(self, selected: np.ndarray, reference: np.ndarray) -> None:
        if self._locator is None or self._native_samples < self._next_direction_at:
            return
        rms = np.sqrt(np.mean(reference * reference))
        if rms < 10 ** (self.config.direction_dbfs / 20.0):
            return
        interval_samples = self.format.sample_rate * self.config.direction_interval_ms // 1000
        self._next_direction_at = self._native_samples + interval_samples
        self.new_angle = self._locator.estimate(selected)
        if self.new_angle is not None and self.config.fixed_angle is None:
            self.angle = self.new_angle

    def push(self, samples: np.ndarray) -> list[MonoFrame]:
        if self._closed:
            raise ValueError("音频前端已经收尾")
        self.format.check_block(samples)
        self.new_angle = None
        if not len(samples):
            return []
        reference = samples[:, self.config.reference_channel]
        enhanced = reference
        self._native_samples += len(samples)
        if self._channels:
            selected = samples[:, self._channels]
            self._locate(selected, reference)
            if self._beam is not None:
                enhanced = self._beam.apply(selected, self.angle, reference)

        tracks = np.column_stack((reference, enhanced)).astype(np.float32, copy=False)
        if self._resampler is not None:
            tracks = self._resampler.resample_chunk(tracks)
        self._append(tracks)
        return self._frames(final=False)

    def finish(self) -> list[MonoFrame]:
        if self._closed:
            return []
        self._closed = True
        if self._resampler is not None:
            self._append(self._resampler.resample_chunk(np.empty((0, 2), np.float32), last=True))
        if self._denoiser is not None and self._native_samples:
            tail = self._denoiser.flush()
            if not np.isfinite(tail).all():
                raise RuntimeError("降噪尾块包含非有限采样")
            self._recognition.extend(pcm16(tail))
        if len(self._reference) != len(self._recognition):
            raise RuntimeError("增强轨与原始轨的采样长度不一致")
        return self._frames(final=True)

    def _append(self, tracks: np.ndarray) -> None:
        if not len(tracks):
            return
        self._reference.extend(pcm16(tracks[:, 0]))
        enhanced = np.ascontiguousarray(tracks[:, 1])
        if self._denoiser is not None:
            enhanced = self._denoiser.push(enhanced)
        if not np.isfinite(enhanced).all():
            raise RuntimeError("降噪结果包含非有限采样")
        self._recognition.extend(pcm16(enhanced))

    def _frames(self, *, final: bool) -> list[MonoFrame]:
        available = min(len(self._reference), len(self._recognition))
        ready = available if final else available - available % FRAME_BYTES
        frames = []
        for start in range(0, ready, FRAME_BYTES):
            end = min(start + FRAME_BYTES, ready)
            frames.append(MonoFrame(bytes(self._reference[start:end]), bytes(self._recognition[start:end])))
        del self._reference[:ready]
        del self._recognition[:ready]
        self._submitted_samples += ready // 2
        return frames
