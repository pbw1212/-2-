"""GCC-PHAT steering in the native capture clock and causal delay-and-sum."""

from __future__ import annotations

from itertools import combinations

import numpy as np

SOUND_SPEED_M_S = 343.0


def geometry(positions) -> np.ndarray:
    points = np.asarray(positions, dtype=np.float64)
    if points.ndim != 2 or points.shape[0] < 3 or points.shape[1] != 2:
        raise ValueError("来向估计需要至少三个麦克风的平面坐标")
    if not np.isfinite(points).all() or len(np.unique(points, axis=0)) != len(points):
        raise ValueError("麦克风坐标须有限且互不相同")
    centered = points - points.mean(axis=0)
    offsets = points[1:] - points[0]
    squared_lengths = np.sum(offsets * offsets, axis=1)
    axis = offsets[np.argmax(squared_lengths)]
    cross = axis[0] * offsets[:, 1] - axis[1] * offsets[:, 0]
    if np.max(np.abs(cross)) <= 1e-8 * squared_lengths.max():
        raise ValueError("麦克风须在平面上非共线，才能估计 360° 来向")
    return centered


def unit_directions(degrees) -> np.ndarray:
    radians = np.deg2rad(degrees)
    return np.stack((np.cos(radians), np.sin(radians)), axis=-1)


class GccPhat:
    """Score a 5° grid using phase-normalized correlation of all microphone pairs."""

    def __init__(self, points: np.ndarray, sample_rate: int, block_samples: int):
        self._size = 1 << (2 * block_samples - 1).bit_length()
        self._first, self._second = np.asarray(list(combinations(range(len(points)), 2))).T
        separation = points[self._second] - points[self._first]
        self._angles = np.arange(-180, 180, 5)
        directions = unit_directions(self._angles)
        projected = np.sum(separation[:, None, :] * directions[None, :, :], axis=2)
        lags = -projected * sample_rate / SOUND_SPEED_M_S
        if np.abs(lags).max() >= block_samples // 2:
            raise ValueError("阵列跨距与 20 ms 定位块不匹配，请核对坐标单位是否为米")
        whole = np.floor(lags).astype(int)
        self._fraction = lags - whole
        self._left = whole % self._size
        self._right = (whole + 1) % self._size
        self._pairs = np.arange(len(self._first))[:, None]

    def estimate(self, samples: np.ndarray) -> int | None:
        if len(samples) < 8:
            return None
        windowed = (samples - samples.mean(axis=0)) * np.hanning(len(samples))[:, None]
        spectrum = np.fft.rfft(windowed, n=self._size, axis=0)
        cross = spectrum[:, self._second] * spectrum[:, self._first].conj()
        magnitude = np.abs(cross)
        if not np.any(magnitude > 1e-12):
            return None
        phat = cross / np.maximum(magnitude, 1e-12)
        corr = np.fft.irfft(phat, n=self._size, axis=0).T
        scores = (
            corr[self._pairs, self._left] * (1.0 - self._fraction)
            + corr[self._pairs, self._right] * self._fraction
        ).mean(axis=0)
        return int(self._angles[np.argmax(scores)])


class DelayAndSum:
    """Align a plane wave with per-channel fractional delays and a fixed common delay."""

    def __init__(self, points: np.ndarray, sample_rate: int):
        self._positions = points * sample_rate / SOUND_SPEED_M_S
        radius = np.sqrt(np.sum(self._positions ** 2, axis=1)).max()
        self.delay_samples = int(np.ceil(radius))
        self._history = np.zeros((2 * self.delay_samples + 1, len(points)), dtype=np.float32)

    def apply(self, samples: np.ndarray, angle: float | None, reference: np.ndarray) -> np.ndarray:
        joined = np.concatenate((self._history, samples), axis=0)
        offset = len(self._history)
        self._history = joined[-offset:]
        if angle is None:
            return reference

        delays = self.delay_samples + np.sum(self._positions * unit_directions(angle), axis=1)
        sample_indices = np.arange(offset, offset + len(samples))
        source_indices = np.arange(len(joined))
        aligned = [
            np.interp(sample_indices - delay, source_indices, joined[:, channel])
            for channel, delay in enumerate(delays)
        ]
        return np.mean(aligned, axis=0, dtype=np.float32)
