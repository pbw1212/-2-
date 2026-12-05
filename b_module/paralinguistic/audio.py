"""把 ``TURN_AUDIO_READY`` 落到采样数组上。

A 发布的 ``audio_ref`` 是无头 PCM，没有采样率与声道信息——这些来自事件本身。
本模块负责"读文件 + 校验长度 + 选原始/增强版本"，让分析代码只面对 float32 波形。
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import numpy as np

from .. import audio, paths
from .protocol import AudioReady, ParalinguisticError

VARIANTS = ("original", "enhanced")
# 允许的样本数偏差（A 的 end_audio_ms 是毫秒取整，换算回采样点会有 ±1 的零头）
SAMPLE_TOLERANCE = 8


def resolve_ref(path: str | Path) -> Path:
    """A 给的是绝对路径；仓库里的回放事件用相对路径（相对仓库根），两者都接受。"""
    resolved = Path(path)
    return resolved if resolved.is_absolute() else paths.REPO_ROOT / resolved


def choose_ref(ready: AudioReady, variant: str = "original") -> Dict[str, object]:
    """按需选择音频版本；没有增强版本时回落到原始版本并标明。"""
    if variant not in VARIANTS:
        raise ParalinguisticError(f"variant 只能是 {VARIANTS}：{variant!r}")
    if variant == "enhanced" and ready.has_enhanced:
        return {"variant": "enhanced", "path": ready.enhanced_audio_ref, "fallback": False}
    return {
        "variant": "original",
        "path": ready.audio_ref,
        "fallback": variant == "enhanced",
    }


def _read_samples(path: Path, ready: AudioReady) -> np.ndarray:
    """A 给的是无头 PCM；本地回放常常直接塞 wav——两种情况都吃。

    wav 会先校验采样率与事件一致，避免"文件是 44.1 kHz、事件写着 16 kHz"这类错配。
    """
    raw = path.read_bytes()
    if raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        samples, rate = audio.read_wav(path)
        if rate != ready.sample_rate_hz:
            raise ParalinguisticError(f"wav 采样率 {rate} 与事件 {ready.sample_rate_hz} 不一致")
        return samples
    return audio.decode_pcm16(raw, channels=ready.channels)


def load_audio(ready: AudioReady, *, variant: str = "original") -> np.ndarray:
    """读取该轮音频，校验采样数与该轮的时长一致，返回 float32 单声道波形。"""
    choice = choose_ref(ready, variant)
    path = resolve_ref(choice["path"])
    samples = _read_samples(path, ready)

    expected = int(round(ready.duration_ms / 1000.0 * ready.sample_rate_hz))
    if abs(len(samples) - expected) > SAMPLE_TOLERANCE:
        raise ParalinguisticError(
            f"{choice['variant']} 音频长度与事件不符：文件 {len(samples)} 点，"
            f"事件 {ready.duration_ms:.1f} ms 对应 {expected} 点"
        )
    return samples
