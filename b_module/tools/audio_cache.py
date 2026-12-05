"""批量回放用的音频准备：把重建的 wav 统一成 16 kHz，写成无头 PCM。

A 送进来的是 16 kHz 单声道 PCM；第一阶段的缓存 wav 是 22.05 kHz，所以批量回放前
要重采样并落一份 16 kHz 的 PCM（放 ``.cache/stage2_16k/``，不进仓库）。
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from b_module import audio, paths

SAMPLE_RATE_HZ = 16_000
CACHE_DIR = paths.CACHE_DIR / "stage2_16k"


def load_wav16k(path: str | Path) -> np.ndarray:
    samples, rate = audio.read_wav(path)
    if rate != SAMPLE_RATE_HZ:
        samples = audio.resample_linear(samples, rate, SAMPLE_RATE_HZ)
    return np.asarray(samples, dtype=np.float32)


def write_pcm16(path: str | Path, samples: np.ndarray) -> int:
    """写无头 16 bit PCM，返回采样点数。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0) * 32767).astype("<i2")
    path.write_bytes(pcm.tobytes())
    return int(pcm.size)


def duration_ms(num_samples: int) -> float:
    return num_samples * 1000.0 / SAMPLE_RATE_HZ


def prepare(case_id: str, wav_path: str | Path) -> tuple[Path, float]:
    """重采样并缓存成 ``<case>.pcm``，返回 ``(路径, 时长毫秒)``。"""
    samples = load_wav16k(wav_path)
    pcm_path = CACHE_DIR / f"{case_id}.pcm"
    count = write_pcm16(pcm_path, samples)
    return pcm_path, duration_ms(count)
