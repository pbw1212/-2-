# -*- coding: utf-8 -*-
"""Kaldi 兼容的 80 维 log-Mel fbank，供 CAM++ ONNX 使用。

纯 numpy 实现（与组内 A 模块的 fallback 参数一致）：去直流、预加重 0.97、
Povey 窗、25 ms / 10 ms 分帧、20 Hz 起、80 mel。不依赖 torchaudio。
"""
from __future__ import annotations

import numpy as np

SAMPLE_RATE = 16000


def kaldi_fbank(samples, sample_rate=SAMPLE_RATE, num_mel_bins=80,
                frame_length_ms=25.0, frame_shift_ms=10.0,
                low_freq=20.0, preemphasis=0.97):
    waveform = np.asarray(samples, dtype=np.float32).reshape(-1)
    win_len = int(round(sample_rate * frame_length_ms / 1000.0))
    hop_len = int(round(sample_rate * frame_shift_ms / 1000.0))
    if waveform.size < win_len:
        return np.zeros((0, num_mel_bins), dtype=np.float32)

    n_frames = 1 + (waveform.size - win_len) // hop_len
    n_fft = 1 << (win_len - 1).bit_length()
    idx = np.arange(win_len)[None, :] + np.arange(n_frames)[:, None] * hop_len
    framed = waveform[idx].astype(np.float32, copy=True)

    framed -= framed.mean(axis=1, keepdims=True)
    framed[:, 1:] = framed[:, 1:] - preemphasis * framed[:, :-1]
    framed[:, 0] *= 1.0 - preemphasis
    povey = np.power(0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(win_len) /
                                        max(1, win_len - 1)), 0.85).astype(np.float32)
    framed *= povey[None, :]

    spec = np.fft.rfft(framed, n=n_fft, axis=1)
    power = (spec.real ** 2 + spec.imag ** 2).astype(np.float32)

    nyquist = 0.5 * sample_rate
    fft_freqs = np.linspace(0.0, nyquist, n_fft // 2 + 1, dtype=np.float32)

    def mel(f):
        return 1127.0 * np.log(1.0 + f / 700.0)

    mel_points = np.linspace(mel(low_freq), mel(nyquist), num_mel_bins + 2,
                             dtype=np.float32)
    left = mel_points[:-2, None]
    center = mel_points[1:-1, None]
    right = mel_points[2:, None]
    fft_mels = mel(fft_freqs)[None, :]
    up = (fft_mels - left) / np.maximum(center - left, 1e-6)
    down = (right - fft_mels) / np.maximum(right - center, 1e-6)
    fb = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)

    energies = np.maximum(
        np.einsum("fk,mk->fm", power.astype(np.float64), fb.astype(np.float64)), 1e-10)
    return np.log(energies).astype(np.float32)
