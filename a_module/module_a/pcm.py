"""Shared stateless PCM conversion and frame-level speech activity."""

import numpy as np

SAMPLE_RATE = 16_000
BYTES_PER_SAMPLE = 2
FRAME_BYTES = 320 * BYTES_PER_SAMPLE
DEFAULT_VAD_DBFS = -45.0


def duration_ms(pcm: bytes) -> float:
    return len(pcm) * 1000 / BYTES_PER_SAMPLE / SAMPLE_RATE


def float_samples(pcm: bytes) -> np.ndarray:
    return np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768


def activity(pcm: bytes, threshold: float = DEFAULT_VAD_DBFS) -> tuple[float, bool]:
    samples = float_samples(pcm)
    rms = float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0
    dbfs = max(-120.0, 20 * float(np.log10(max(rms, 1e-6))))
    return round(dbfs, 2), dbfs >= threshold
