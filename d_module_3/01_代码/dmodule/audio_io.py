# -*- coding: utf-8 -*-
"""音频读取、重采样、分帧和能量统计。

声纹匹配与声音事件检测共用这里的底层函数，避免各自重复实现。
只依赖 numpy 和 scipy（工程里已安装），不引入 librosa / soundfile。
"""
from __future__ import annotations

import math
import wave

import numpy as np
from scipy.signal import resample_poly

TARGET_SR = 16000


def read_wav(path):
    """读取 WAV，返回 (float32 单声道样本, 采样率)。

    支持 16/24/32 位 PCM 和 8 位无符号；立体声取平均。
    """
    with wave.open(path, "rb") as f:
        channels = f.getnchannels()
        width = f.getsampwidth()
        rate = f.getframerate()
        raw = f.readframes(f.getnframes())
    if width == 1:
        data = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3).astype(np.int32)
        val = b[:, 0] | (b[:, 1] << 8) | (b[:, 2] << 16)
        val = np.where(val >= 1 << 23, val - (1 << 24), val)
        data = val.astype(np.float32) / float(1 << 23)
    elif width == 4:
        data = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    else:
        raise ValueError("不支持的采样位宽：%d" % width)
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return data.astype(np.float32), rate


def write_wav(path, samples, rate):
    data = np.clip(np.asarray(samples, dtype=np.float32), -1.0, 1.0)
    pcm = (data * 32767.0).astype("<i2")
    with wave.open(path, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm.tobytes())


def resample(samples, rate, target=TARGET_SR):
    if rate == target:
        return samples, target
    g = math.gcd(int(rate), int(target))
    up, down = int(target) // g, int(rate) // g
    return resample_poly(samples, up, down).astype(np.float32), target


def load_16k(path):
    """读入并统一到 16 kHz 单声道。"""
    samples, rate = read_wav(path)
    return resample(samples, rate, TARGET_SR)


def frame(samples, rate=TARGET_SR, win_ms=25, hop_ms=10):
    """分帧，返回 (帧数, 帧长) 的矩阵；不足一帧时补零。"""
    win = max(1, int(rate * win_ms / 1000.0))
    hop = max(1, int(rate * hop_ms / 1000.0))
    if len(samples) < win:
        samples = np.pad(samples, (0, win - len(samples)))
    n = 1 + max(0, (len(samples) - win) // hop)
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return samples[idx]


def energy_db(frames):
    power = np.mean(np.square(frames.astype(np.float64)), axis=1) + 1e-10
    return 10.0 * np.log10(power)


def voiced_stats(samples, rate=TARGET_SR, threshold_db=-45.0, hop_ms=10):
    """按能量判断有声部分，返回总时长、有声时长和有声段。"""
    frames = frame(samples, rate)
    db = energy_db(frames)
    voiced = db > threshold_db
    total_ms = int(round(len(samples) * 1000.0 / rate))
    voiced_ms = int(np.sum(voiced) * hop_ms)
    segments = []
    start = None
    for i, flag in enumerate(voiced):
        if flag and start is None:
            start = i
        elif not flag and start is not None:
            segments.append((int(start * hop_ms), int(i * hop_ms)))
            start = None
    if start is not None:
        segments.append((int(start * hop_ms), total_ms))
    return {"total_ms": total_ms, "voiced_ms": voiced_ms, "segments": segments}


def mel_filterbank(rate=TARGET_SR, n_fft=512, n_mels=40, fmin=20.0, fmax=None):
    """三角 mel 滤波器组，返回 (n_mels, n_fft//2+1)。"""
    fmax = fmax or rate / 2.0

    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz2mel(fmin), hz2mel(fmax), n_mels + 2)
    hz = mel2hz(mels)
    bins = np.floor((n_fft + 1) * hz / rate).astype(int)
    bins = np.clip(bins, 0, n_fft // 2)
    fb = np.zeros((n_mels, n_fft // 2 + 1), dtype=np.float64)
    for i in range(1, n_mels + 1):
        left, center, right = bins[i - 1], bins[i], bins[i + 1]
        if center == left:
            center = left + 1
        if right == center:
            right = center + 1
        for k in range(left, center):
            fb[i - 1, k] = (k - left) / float(center - left)
        for k in range(center, right):
            fb[i - 1, k] = (right - k) / float(right - center)
    return fb


def logmel(samples, rate=TARGET_SR, n_mels=40, n_fft=512):
    frames = frame(samples, rate)
    window = np.hamming(frames.shape[1])
    spec = np.abs(np.fft.rfft(frames * window, n=n_fft)) ** 2
    mel = spec @ mel_filterbank(rate, n_fft, n_mels).T
    return np.log(mel + 1e-10)


def spectral_features(samples, rate=TARGET_SR):
    """整段音频的粗特征：总能量、过零率、谱质心、谱平坦度。"""
    frames = frame(samples, rate)
    if len(frames) == 0:
        return {"rms_db": -100.0, "zcr": 0.0, "centroid": 0.0, "flatness": 0.0}
    rms = np.sqrt(np.mean(frames ** 2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-12)
    zcr = np.mean(np.abs(np.diff(np.sign(frames), axis=1)) > 0, axis=1)
    spec = np.abs(np.fft.rfft(frames * np.hamming(frames.shape[1]), n=512)) + 1e-12
    freqs = np.fft.rfftfreq(512, 1.0 / rate)
    centroid = (spec * freqs).sum(axis=1) / spec.sum(axis=1)
    flat = np.exp(np.mean(np.log(spec), axis=1)) / np.mean(spec, axis=1)
    return {
        "rms_db": float(np.mean(db)),
        "zcr": float(np.mean(zcr)),
        "centroid": float(np.mean(centroid)),
        "flatness": float(np.mean(flat)),
    }
