"""Torch-free shared TTS data structures and audio normalization helpers."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy import signal
from scipy.io import wavfile

from e_module.config import SAMPLE_RATE, TARGET_SEGMENT_RMS

FIXED_CACHEABLE_PROMPTS = {
    "您好，我是离线复诊登记助手，请问有什么可以帮您？",
    "请问您想约哪天？",
    "请问您想挂哪个科室？",
    "请问您是上午还是下午来就诊？",
    "请您再说一遍，我没听清。",
    "抱歉，系统遇到了一点小问题，请再试一次。",
    "好的，本次复诊登记已取消，如需重新预约请随时告诉我。",
    "好的，已为您登记完成，请按预约时间前往医院复诊。",
}


@dataclass
class SynthResult:
    """Structured synthesis metrics and audit metadata."""

    wav_path: str
    sample_rate: int
    num_samples: int
    audio_duration_s: float
    frontend_ms: float
    tacotron2_ms: float
    vocoder_ms: float
    postprocess_ms: float
    total_ms: float
    rtf: float
    cache_hit: bool
    hit_max_steps: bool
    quantized: bool
    quantize_mode: str
    vocoder_mode: str
    mode: str
    trace: Dict[str, Any]
    attention_focus: float = 0.0
    attention_monotonicity: float = 0.0
    entity_stretch_ratio: float = 1.0
    clarity_band_db: float = 0.0
    clear_speech: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class PipelinedPlaybackResult:
    """Metrics from chunk-pipelined synthesis + playback (minimizing TTFA)."""

    success: bool
    ttfa_ms: float
    total_synth_ms: float
    total_wall_ms: float
    audio_duration_s: float
    segment_count: int
    underrun_count: int
    cache_hit: bool
    hit_max_steps: bool
    playback_start_mono_ms: Optional[int]
    playback_end_mono_ms: Optional[int]
    error_code: Optional[str] = None
    backend: str = "unknown"
    segment_wavs: List[str] = field(default_factory=list)
    first_chunk_ready_mono_ms: Optional[int] = None
    planned_pause_total_ms: float = 0.0
    extra_wait_gap_ms: float = 0.0
    extra_wait_gaps_ms: List[float] = field(default_factory=list)
    rtf: float = 0.0
    proxy_timing_note: str = "process_invocation_proxy"


def dc_notch_filter(wav: np.ndarray) -> np.ndarray:
    """Remove DC offset using Speex second-order notch filter parameters."""
    notch_radius = 0.982
    den = notch_radius ** 2 + 0.7 * (1.0 - notch_radius) ** 2
    b = np.array([1.0, -2.0, 1.0], dtype=np.float64) * notch_radius
    a = np.array([1.0, -2.0 * notch_radius, den], dtype=np.float64)
    return signal.lfilter(b, a, wav)


def _fade_edges(audio: np.ndarray, sr: int = SAMPLE_RATE, fade_ms: float = 10.0) -> np.ndarray:
    """Apply smooth linear fade-in/fade-out at segment edges to avoid concatenation clicks."""
    out = audio.astype(np.float32, copy=True)
    n_fade = min(int(round(sr * fade_ms / 1000.0)), len(out) // 4)
    if n_fade > 1:
        ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
        out[:n_fade] *= ramp
        out[-n_fade:] *= ramp[::-1]
    return out


def _normalize_segment(audio: np.ndarray, target_rms: float = TARGET_SEGMENT_RMS) -> np.ndarray:
    """Remove DC offset, fade edges, and equalize segment RMS before concatenation."""
    cleaned = dc_notch_filter(audio.astype(np.float32))
    cleaned = _fade_edges(cleaned)
    rms = float(np.sqrt(np.mean(np.square(cleaned)))) if cleaned.size > 0 else 0.0
    if rms > 1e-4:
        cleaned = cleaned * (target_rms / rms)
    peak = float(np.max(np.abs(cleaned))) if cleaned.size > 0 else 0.0
    if peak > 0.95:
        cleaned = cleaned * (0.95 / peak)
    return cleaned.astype(np.float32)


def _save_normalized_int16_wav(
    wav: np.ndarray, path: Path, sr: int = SAMPLE_RATE, preserve_level: bool = False
) -> Tuple[int, int]:
    """Save 16-bit PCM WAV with DC notch and safe clipping."""
    path.parent.mkdir(parents=True, exist_ok=True)
    wav_clean = dc_notch_filter(wav.astype(np.float32))
    if preserve_level:
        scaled = wav_clean * 32767.0
    else:
        peak = float(np.max(np.abs(wav_clean))) if wav_clean.size > 0 else 0.0
        if peak > 1e-5:
            wav_clean = wav_clean * (0.8 * 32767.0 / peak)
        scaled = wav_clean
    pcm = np.clip(np.round(scaled), -32768, 32767).astype(np.int16)
    wavfile.write(str(path), sr, pcm)
    return sr, int(pcm.shape[0])
