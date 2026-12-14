"""Adaptive elderly clear speech controller, personalized profiles, and multi-band/noise-aware enhancement."""

from __future__ import annotations

import datetime
import json
import re
import sqlite3
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal

from e_module.clear_speech import _peaking_eq_biquad, apply_elderly_clarity_eq
from e_module.config import DEFAULT_PAUSE_MS, DEFAULT_SHORT_PAUSE_MS, SAMPLE_RATE
from e_module.tts_frontend import (
    HintSegment,
    _group_for_prosody,
    build_hint_aware_segments,
    extract_clinic_entity_spans,
    normalize_text,
)

ENHANCEMENT_METHODS = (
    "raw",
    "fixed_hf_eq",
    "multiband_eq",
    "noise_aware_eq",
    "drc",
    "adaptive_clear_speech",
)

FREQ_BANDS_HZ: Tuple[Tuple[float, float], ...] = (
    (100.0, 300.0),
    (300.0, 800.0),
    (800.0, 1500.0),
    (1500.0, 2800.0),
    (2800.0, 4500.0),
    (4500.0, 7500.0),
)

BAND_CENTERS_HZ: Tuple[float, ...] = (200.0, 520.0, 1120.0, 2050.0, 3550.0, 5800.0)


@dataclass
class EnvironmentProfile:
    env_type: str = "quiet"
    estimated_snr_db: float = 35.0
    noise_rms_dbfs: float = -60.0
    spectral_centroid_hz: float = 1200.0
    band_shares: List[float] = field(default_factory=lambda: [0.2, 0.2, 0.2, 0.15, 0.15, 0.1])


@dataclass
class UserProfile:
    profile_id: str = "default"
    preferred_rate_scale: float = 1.0
    explicit_slow_request: bool = False
    repeat_count: int = 0
    preferred_style: str = "adaptive"
    preferred_sid: Optional[int] = None


@dataclass
class SemanticContext:
    reply_type: str = "multi_field_confirm"
    tier: int = 1
    key_fields: List[Dict[str, str]] = field(default_factory=list)
    corrected_fields: List[str] = field(default_factory=list)
    has_negation: bool = False
    char_count: int = 20


@dataclass
class SpeechPlan:
    strategy_mode: str  # "natural" | "clear" | "reinforced_restate"
    enhancement_method: str
    base_speed: float
    key_field_speed: float
    corrected_field_speed: float
    pause_ms: int
    short_pause_ms: int
    key_pause_ms: int
    max_segment_chars: int
    band_gains_db: List[float]
    drc_strength: float
    selected_strategy: str = "raw"
    decision_reasons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def estimate_environment_blind(
    noise_wav: Optional[np.ndarray],
    sr: int = 16000,
    target_speech_rms: float = 0.15,
    channel_hint: Optional[str] = None,
) -> EnvironmentProfile:
    """Blindly estimate background SNR and noise spectrum category from ambient noise RMS & PSD alone.

    Unlike oracle evaluation, neither known_snr_db nor ambient env_hint is provided; SNR is estimated
    strictly relative to the calibrated playback speech RMS (default 0.15). Only listener hearing profile
    (e.g., channel_hint='elderly_channel') may come from patient configuration rather than room sensing.
    """
    if noise_wav is None or noise_wav.size < 256:
        return EnvironmentProfile(
            env_type="elderly_channel" if channel_hint == "elderly_channel" else "quiet",
            estimated_snr_db=35.0,
        )

    x = noise_wav.astype(np.float64)
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    rms_dbfs = round(20.0 * float(np.log10(max(rms, 1e-9))), 2)
    est_snr = round(float(np.clip(20.0 * np.log10(max(target_speech_rms, 1e-6) / max(rms, 1e-7)), 0.0, 35.0)), 2)

    if rms < 1.5e-3 or est_snr >= 28.0:
        return EnvironmentProfile(
            env_type="elderly_channel" if channel_hint == "elderly_channel" else "quiet",
            estimated_snr_db=est_snr,
            noise_rms_dbfs=rms_dbfs,
        )

    freqs, psd = signal.welch(x, fs=sr, nperseg=min(2048, len(x)))
    nyq_safe = 0.48 * float(sr)
    valid_mask = np.logical_and(freqs >= 80.0, freqs <= min(7600.0, nyq_safe))
    total_e = float(np.sum(psd[valid_mask])) + 1e-18
    centroid = float(np.sum(freqs[valid_mask] * psd[valid_mask]) / total_e)

    shares: List[float] = []
    for lo, hi in FREQ_BANDS_HZ:
        hi_c = min(hi, nyq_safe)
        if lo >= hi_c:
            shares.append(0.0)
            continue
        m = np.logical_and(freqs >= lo, freqs < hi_c)
        shares.append(round(float(np.sum(psd[m])) / total_e, 4))

    if channel_hint == "elderly_channel":
        inferred = "elderly_channel"
    else:
        tot_all = float(np.sum(psd[freqs >= 15.0])) + 1e-18
        sub100 = float(np.sum(psd[np.logical_and(freqs >= 15.0, freqs < 100.0)]) / tot_all)
        b100 = float(np.sum(psd[np.logical_and(freqs >= 100.0, freqs < 300.0)]) / tot_all)
        b300 = float(np.sum(psd[np.logical_and(freqs >= 300.0, freqs < 1000.0)]) / tot_all)
        b1k = float(np.sum(psd[np.logical_and(freqs >= 1000.0, freqs < 3000.0)]) / tot_all)
        b3k = float(np.sum(psd[np.logical_and(freqs >= 3000.0, freqs < min(7600.0, nyq_safe))]) / tot_all)
        flatness = float(np.exp(np.mean(np.log(psd[valid_mask] + 1e-18))) / (np.mean(psd[valid_mask]) + 1e-18))

        # Calibrated strictly on Dev noise split (clip_split="dev"):
        # - White noise shows high spectral flatness and strong >=3 kHz share
        # - Device/HVAC hum concentrates sub-100 Hz energy with low 300-1000 Hz formant share
        # - Multi-talker concentrates speech formant energy in 300-1000 Hz
        if flatness >= 0.45 and b3k >= 0.30 and centroid >= 2200.0:
            inferred = "white_noise"
        elif (sub100 >= 0.56 and b300 < 0.20 and centroid < 800.0) or (
            b300 < 0.165 and (sub100 + b100) >= 0.72 and centroid < 700.0
        ):
            inferred = "device_lowfreq"
        elif b300 >= 0.27 or ((b300 + 0.5 * b1k) >= 0.31 and centroid <= 950.0 and sub100 < 0.50):
            inferred = "multi_talker"
        else:
            inferred = "public_indoor"

    return EnvironmentProfile(
        env_type=inferred,
        estimated_snr_db=est_snr,
        noise_rms_dbfs=rms_dbfs,
        spectral_centroid_hz=round(centroid, 1),
        band_shares=shares,
    )


def analyze_environment(
    noise_wav: Optional[np.ndarray],
    sr: int = 16000,
    known_snr_db: Optional[float] = None,
    env_hint: Optional[str] = None,
) -> EnvironmentProfile:
    """Analyze background acoustic spectrum into 6 sub-bands and infer noise profile."""
    if noise_wav is None or noise_wav.size < 256:
        return EnvironmentProfile(
            env_type=env_hint or "quiet",
            estimated_snr_db=35.0 if known_snr_db is None else float(known_snr_db),
        )

    x = noise_wav.astype(np.float64)
    rms = float(np.sqrt(np.mean(x * x) + 1e-12))
    rms_dbfs = round(20.0 * float(np.log10(max(rms, 1e-9))), 2)
    if rms < 1e-4 and (known_snr_db is None or known_snr_db >= 30.0):
        return EnvironmentProfile(
            env_type="quiet",
            estimated_snr_db=35.0 if known_snr_db is None else float(known_snr_db),
            noise_rms_dbfs=rms_dbfs,
        )

    freqs, psd = signal.welch(x, fs=sr, nperseg=min(1024, len(x)))
    nyq_safe = 0.48 * float(sr)
    valid_mask = np.logical_and(freqs >= 80.0, freqs <= min(7800.0, nyq_safe))
    total_e = float(np.sum(psd[valid_mask])) + 1e-18
    centroid = float(np.sum(freqs[valid_mask] * psd[valid_mask]) / total_e)

    shares: List[float] = []
    for lo, hi in FREQ_BANDS_HZ:
        hi_c = min(hi, nyq_safe)
        if lo >= hi_c:
            shares.append(0.0)
            continue
        m = np.logical_and(freqs >= lo, freqs < hi_c)
        shares.append(round(float(np.sum(psd[m])) / total_e, 4))

    if env_hint and env_hint != "auto":
        inferred = env_hint
    else:
        low_sum = shares[0] + shares[1]
        mid_sum = shares[2] + shares[3]
        if shares[0] >= 0.50:
            inferred = "device_lowfreq"
        elif mid_sum >= 0.42 and centroid < 2400.0:
            inferred = "multi_talker"
        elif shares[4] + shares[5] >= 0.36:
            inferred = "white_noise"
        else:
            inferred = "public_indoor"

    est_snr = float(known_snr_db) if known_snr_db is not None else max(0.0, min(35.0, -10.0 - rms_dbfs))
    return EnvironmentProfile(
        env_type=inferred,
        estimated_snr_db=round(est_snr, 2),
        noise_rms_dbfs=rms_dbfs,
        spectral_centroid_hz=round(centroid, 1),
        band_shares=shares,
    )


class PersonalizedVoiceStore:
    """SQLite persistence for patient-explicit speech rate, style, and voice preferences."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS user_voice_profiles (
                    profile_id TEXT PRIMARY KEY,
                    preferred_rate_scale REAL NOT NULL DEFAULT 1.0,
                    explicit_slow_request INTEGER NOT NULL DEFAULT 0,
                    repeat_count INTEGER NOT NULL DEFAULT 0,
                    preferred_style TEXT NOT NULL DEFAULT 'adaptive',
                    preferred_sid INTEGER,
                    updated_at TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def _now() -> str:
        return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()

    def get_profile(self, profile_id: str = "default") -> UserProfile:
        row = self._conn.execute(
            "SELECT * FROM user_voice_profiles WHERE profile_id = ?",
            (profile_id,),
        ).fetchone()
        if row is None:
            return UserProfile(profile_id=profile_id)
        return UserProfile(
            profile_id=str(row["profile_id"]),
            preferred_rate_scale=float(row["preferred_rate_scale"]),
            explicit_slow_request=bool(row["explicit_slow_request"]),
            repeat_count=int(row["repeat_count"]),
            preferred_style=str(row["preferred_style"]),
            preferred_sid=row["preferred_sid"],
        )

    def save_profile(self, profile: UserProfile) -> UserProfile:
        with self._conn:
            self._conn.execute(
                """
                INSERT INTO user_voice_profiles (
                    profile_id, preferred_rate_scale, explicit_slow_request, repeat_count,
                    preferred_style, preferred_sid, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(profile_id) DO UPDATE SET
                    preferred_rate_scale = excluded.preferred_rate_scale,
                    explicit_slow_request = excluded.explicit_slow_request,
                    repeat_count = excluded.repeat_count,
                    preferred_style = excluded.preferred_style,
                    preferred_sid = excluded.preferred_sid,
                    updated_at = excluded.updated_at
                """,
                (
                    profile.profile_id,
                    float(profile.preferred_rate_scale),
                    1 if profile.explicit_slow_request else 0,
                    int(profile.repeat_count),
                    profile.preferred_style,
                    profile.preferred_sid,
                    self._now(),
                ),
            )
        return profile

    def record_slow_down_request(self, profile_id: str = "default", step: float = 0.08) -> UserProfile:
        prof = self.get_profile(profile_id)
        prof.explicit_slow_request = True
        prof.preferred_rate_scale = round(max(0.72, prof.preferred_rate_scale - step), 2)
        return self.save_profile(prof)

    def record_relisten(self, profile_id: str = "default") -> UserProfile:
        prof = self.get_profile(profile_id)
        prof.repeat_count += 1
        return self.save_profile(prof)

    def reset_session_repeats(self, profile_id: str = "default") -> UserProfile:
        prof = self.get_profile(profile_id)
        prof.repeat_count = 0
        return self.save_profile(prof)

    def close(self) -> None:
        self._conn.close()


class AdaptiveSpeechController:
    """Multi-Strategy Selection Controller combining environment, user preferences, and semantic context."""

    @staticmethod
    def _compute_noise_aware_gains(env: EnvironmentProfile) -> List[float]:
        """Compute 6-band EQ gains compensating noise masking in 0.8-4.5 kHz while curbing <300 Hz boom."""
        if env.env_type == "quiet" and env.estimated_snr_db >= 25.0:
            return [0.0, 0.0, 0.5, 1.2, 1.0, 0.0]

        severity = float(np.clip((20.0 - env.estimated_snr_db) / 20.0, 0.15, 1.0))
        s0, s1, s2, s3, s4, s5 = (env.band_shares + [0.1] * 6)[:6]

        # Cut sub-300 Hz mud when low-frequency device/hallway noise is strong
        g0 = round(-1.8 * severity - (1.4 if s0 > 0.4 else 0.0), 2)
        g1 = round(0.4 * severity, 2)
        # Boost critical Mandarin vowel/formant & consonant clarity bands proportionally to local masking
        g2 = round(min(4.2, 1.6 * severity + 5.0 * s2 * severity), 2)
        g3 = round(min(5.2, 2.4 * severity + 6.5 * s3 * severity + (0.8 if env.env_type == "elderly_channel" else 0.0)), 2)
        g4 = round(min(5.0, 2.2 * severity + 5.5 * s4 * severity + (1.2 if env.env_type == "elderly_channel" else 0.0)), 2)
        g5 = round(min(2.8, 1.0 * severity + 2.5 * s5 * severity), 2)
        return [g0, g1, g2, g3, g4, g5]

    @staticmethod
    def _select_acoustic_method(env: EnvironmentProfile) -> str:
        """Select optimal acoustic enhancement family per regime without degrading quiet/mild clarity."""
        snr = float(env.estimated_snr_db)
        etype = env.env_type
        if etype == "elderly_channel":
            # Dev calibration: adaptive_clear_speech leads at <=6 dB; fixed_hf_eq leads across 10/20 dB & Clean
            return "adaptive_clear_speech" if snr <= 6.0 else "fixed_hf_eq"
        if snr >= 22.0:
            return "raw"
        if snr >= 14.0:
            return "multiband_eq"
        if snr > 6.0:
            return "noise_aware_eq"
        return "adaptive_clear_speech"

    def decide(
        self,
        env: EnvironmentProfile,
        user: UserProfile,
        semantic: SemanticContext,
    ) -> SpeechPlan:
        """Select strategy, enhancement method, speaking rate, pauses, and chunk granularity."""
        reasons: List[str] = []
        rate_mult = float(np.clip(user.preferred_rate_scale, 0.72, 1.15))
        has_corr = bool(semantic.corrected_fields)
        high_repeat = user.repeat_count >= 2
        explicit_slow = user.explicit_slow_request or user.preferred_rate_scale < 0.95

        acoustic_method = self._select_acoustic_method(env)
        is_noisy = acoustic_method != "raw"

        # 1. Multi-Strategy Routing (explicit user intent & clinical corrections override passive acoustics)
        if high_repeat or has_corr:
            mode = "reinforced_restate"
            selected_strategy = "reinforced_restate"
            enh_method = acoustic_method if is_noisy else "multiband_eq"
            if high_repeat:
                reasons.append(f"user_relisten_count={user.repeat_count}->reinforced_restate")
            if has_corr:
                reasons.append(f"corrected_fields={semantic.corrected_fields}->highlight_restate")
            base_spd = round(0.92 * rate_mult, 3)
            key_spd = round(0.82 * rate_mult, 3)
            corr_spd = round(0.76 * rate_mult, 3)
            pause_ms, short_pause_ms, key_pause_ms = 320, 210, 260
            max_seg_chars = 11
        elif explicit_slow:
            mode = "clear"
            selected_strategy = "personalized_slow"
            enh_method = acoustic_method
            reasons.append(f"explicit_user_rate={user.preferred_rate_scale}->personalized_slow+{enh_method}")
            base_spd = round(rate_mult, 3)
            key_spd = round(max(0.74, 0.90 * rate_mult), 3)
            corr_spd = round(max(0.72, 0.85 * rate_mult), 3)
            pause_ms, short_pause_ms, key_pause_ms = 240, 150, 200
            max_seg_chars = 16
        elif acoustic_method == "raw":
            mode = "natural"
            selected_strategy = "raw"
            enh_method = "raw"
            reasons.append("quiet_env->natural_raw")
            base_spd, key_spd, corr_spd = 1.0, 1.0, 0.92
            if semantic.reply_type == "short_confirm" or (semantic.char_count <= 14 and not semantic.key_fields):
                pause_ms, short_pause_ms, key_pause_ms = 120, 90, 120
                max_seg_chars = 18
                reasons.append("short_confirm->compact_pauses")
            else:
                pause_ms, short_pause_ms, key_pause_ms = 180, 120, 140
                max_seg_chars = 20
        elif acoustic_method in ("fixed_hf_eq", "multiband_eq", "noise_aware_eq"):
            mode = "clear"
            selected_strategy = acoustic_method
            enh_method = acoustic_method
            reasons.append(f"env={env.env_type}({env.estimated_snr_db}dB)->{enh_method}_intact_rhythm")
            # Preserve natural speech rate in mild/moderate noise so phrasing & ASR frame cadence stay optimal
            base_spd, key_spd, corr_spd = 1.0, 1.0, 0.90
            pause_ms, short_pause_ms, key_pause_ms = DEFAULT_PAUSE_MS, DEFAULT_SHORT_PAUSE_MS, 200
            max_seg_chars = 18
        else:
            # Severe masking (SNR <= 4-5 dB): combine noise-aware EQ + gentle DRC + moderate key slow-down
            mode = "clear"
            selected_strategy = "adaptive_clear_speech"
            enh_method = "adaptive_clear_speech"
            reasons.append(f"severe_masking={env.env_type}({env.estimated_snr_db}dB)->adaptive_clear_speech")
            base_spd, key_spd, corr_spd = 0.96, 0.86, 0.80
            pause_ms, short_pause_ms, key_pause_ms = 260, 160, 210
            max_seg_chars = 15

        base_spd = float(np.clip(base_spd, 0.68, 1.12))
        key_spd = float(np.clip(key_spd, 0.65, 1.00))
        corr_spd = float(np.clip(corr_spd, 0.65, 0.95))

        if enh_method == "raw":
            gains = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            drc_strength = 0.0
        elif enh_method == "fixed_hf_eq":
            gains = [0.0, 0.0, 0.4, 2.8, 2.2, 0.4]
            drc_strength = 0.0
        elif enh_method == "multiband_eq":
            gains = [-1.5, 0.5, 1.8, 3.0, 2.5, 1.0]
            drc_strength = 0.0
        elif enh_method == "noise_aware_eq":
            gains = self._compute_noise_aware_gains(env)
            drc_strength = 0.0
        else:
            gains = self._compute_noise_aware_gains(env)
            drc_strength = 0.55

        return SpeechPlan(
            strategy_mode=mode,
            enhancement_method=enh_method,
            base_speed=base_spd,
            key_field_speed=key_spd,
            corrected_field_speed=corr_spd,
            pause_ms=pause_ms,
            short_pause_ms=short_pause_ms,
            key_pause_ms=key_pause_ms,
            max_segment_chars=max_seg_chars,
            band_gains_db=gains,
            drc_strength=drc_strength,
            selected_strategy=selected_strategy,
            decision_reasons=reasons,
        )


def plan_dynamic_segments(
    text: str,
    semantic: SemanticContext,
    plan: SpeechPlan,
) -> Tuple[str, List[HintSegment]]:
    """Semantic-constrained dynamic segmentation respecting entity atomicity and TTFA chunk bounds."""
    speech_hints = {"rate": "slow" if plan.key_field_speed < 0.85 else "normal", "key_fields": semantic.key_fields}
    norm, base_segs = build_hint_aware_segments(
        text,
        action=semantic.reply_type,
        speech_hints=speech_hints,
        pause_ms=plan.pause_ms,
        short_pause_ms=plan.short_pause_ms,
        key_pause_ms=plan.key_pause_ms,
    )

    corrected_set = set(semantic.corrected_fields)
    refined: List[HintSegment] = []
    for seg in base_segs:
        seg_text = seg.text.strip()
        is_corr = any(lbl in corrected_set for lbl in seg.field_labels)
        if is_corr and "corrected" not in seg.field_labels:
            seg.field_labels = list(seg.field_labels) + ["corrected"]

        # Further split long non-entity segments only when exceeding max_segment_chars
        core_len = len(seg_text.rstrip(",.?! "))
        if core_len > plan.max_segment_chars and not seg.is_key_field:
            # Find natural midpoint avoiding breaking atomic spans
            spans = extract_clinic_entity_spans(seg_text, extra_key_fields=semantic.key_fields)
            mid = len(seg_text) // 2
            split_pos = None
            for offset in range(0, min(6, mid)):
                for cand in (mid - offset, mid + offset):
                    if 4 <= cand <= len(seg_text) - 4:
                        inside_ent = any(s < cand < e for s, e, _ in spans)
                        if not inside_ent:
                            split_pos = cand
                            break
                if split_pos is not None:
                    break
            if split_pos is not None:
                left = seg_text[:split_pos].strip()
                right = seg_text[split_pos:].strip()
                if len(left) >= 3 and len(right) >= 3:
                    refined.append(
                        HintSegment(
                            text=left,
                            pause_after_ms=plan.short_pause_ms,
                            is_key_field=False,
                            field_labels=[],
                        )
                    )
                    refined.append(
                        HintSegment(
                            text=right,
                            pause_after_ms=seg.pause_after_ms,
                            is_key_field=seg.is_key_field,
                            field_labels=list(seg.field_labels),
                        )
                    )
                    continue
        refined.append(seg)

    # Enforce minimum segment length (>=4 non-punct chars) for non-key trailing fragments to avoid choppy prosody
    merged: List[HintSegment] = []
    for seg in refined:
        clean_len = len(re.sub(r"[^\u4e00-\u9fff0-9A-Za-z]+", "", seg.text))
        if (
            merged
            and clean_len < 4
            and not seg.is_key_field
            and not merged[-1].is_key_field
        ):
            merged[-1].text = f"{merged[-1].text}{seg.text}"
            merged[-1].pause_after_ms = seg.pause_after_ms
        else:
            merged.append(seg)

    if merged:
        merged[-1].pause_after_ms = 0
    return norm, merged


def _normalize_active_rms_safe(wav: np.ndarray, target_rms: float = 0.15, ceiling: float = 0.92) -> np.ndarray:
    x = wav.astype(np.float64, copy=True)
    if x.size == 0:
        return wav.astype(np.float32)
    peak = float(np.max(np.abs(x)))
    if peak < 1e-6:
        return wav.astype(np.float32)
    active = x[np.abs(x) > 0.01 * peak]
    if active.size == 0:
        active = x
    rms = float(np.sqrt(np.mean(active * active) + 1e-12))
    if rms > 1e-6:
        x *= target_rms / rms
    new_peak = float(np.max(np.abs(x)))
    if new_peak > ceiling:
        x = ceiling * np.tanh(x / ceiling)
    return x.astype(np.float32)


def apply_syllable_drc(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    threshold_db: float = -20.0,
    ratio: float = 3.0,
    strength: float = 1.0,
) -> np.ndarray:
    """Apply smooth syllable-level dynamic range compression to lift weak consonants without clipping."""
    if wav.size < 64 or strength <= 0.01:
        return wav.astype(np.float32)

    x = wav.astype(np.float64)
    abs_x = np.abs(x) + 1e-9
    # Smooth RMS envelope (~8 ms attack/release approximation via zero-phase biquad)
    fc = min(35.0, 0.25 * sr)
    sos = signal.butter(1, fc, btype="lowpass", fs=sr, output="sos")
    env = np.maximum(signal.sosfiltfilt(sos, abs_x), 1e-6)
    env_db = 20.0 * np.log10(env)

    over = np.maximum(0.0, env_db - threshold_db)
    gain_reduction_db = -over * (1.0 - 1.0 / max(ratio, 1.0)) * float(np.clip(strength, 0.0, 1.0))
    # Gentle makeup boost for quiet consonant frames (-38 dB to -22 dB)
    quiet_lift_db = np.clip((-22.0 - env_db) * 0.25, 0.0, 3.0 * strength)
    total_gain_db = gain_reduction_db + quiet_lift_db
    y = x * (10.0 ** (total_gain_db / 20.0))
    return _normalize_active_rms_safe(y, target_rms=0.15)


def apply_band_eq_bank(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    band_gains_db: Sequence[float] = (0.0, 0.0, 1.5, 2.8, 2.2, 0.5),
) -> np.ndarray:
    """Apply zero-phase cascaded peaking EQ bank across 6 speech frequency bands."""
    if wav.size < 64 or sr <= 2000:
        return wav.astype(np.float32)
    y = wav.astype(np.float64, copy=True)
    nyq_safe = 0.42 * float(sr)
    for fc, gain_db in zip(BAND_CENTERS_HZ, band_gains_db):
        if abs(gain_db) < 0.05 or fc >= nyq_safe:
            continue
        b, a = _peaking_eq_biquad(float(sr), float(fc), q=1.4, gain_db=float(gain_db) * 0.5)
        sos = signal.tf2sos(b, a)
        y = signal.sosfiltfilt(sos, y)
    return _normalize_active_rms_safe(y, target_rms=0.15)


def compute_eq_frequency_response(
    band_gains_db: Sequence[float],
    sr: int = SAMPLE_RATE,
    n_points: int = 512,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute cumulative magnitude response (Hz, dB) of the 6-band peaking EQ bank."""
    freqs = np.linspace(50.0, min(8000.0, 0.48 * sr), n_points)
    w = 2.0 * np.pi * freqs / float(sr)
    total_mag = np.ones_like(freqs, dtype=np.float64)
    nyq_safe = 0.42 * float(sr)
    for fc, gain_db in zip(BAND_CENTERS_HZ, band_gains_db):
        if abs(gain_db) < 0.05 or fc >= nyq_safe:
            continue
        b, a = _peaking_eq_biquad(float(sr), float(fc), q=1.4, gain_db=float(gain_db) * 0.5)
        _, h = signal.freqz(b, a, worN=w)
        # Zero-phase sosfiltfilt squares magnitude
        total_mag *= np.abs(h) ** 2
    mag_db = 20.0 * np.log10(np.maximum(total_mag, 1e-6))
    return freqs, mag_db


def apply_acoustic_enhancement(
    wav: np.ndarray,
    sr: int = SAMPLE_RATE,
    method: str = "raw",
    env: Optional[EnvironmentProfile] = None,
    plan: Optional[SpeechPlan] = None,
) -> np.ndarray:
    """Apply one of the 6 controlled acoustic enhancement methods with loudness and peak protection."""
    if method not in ENHANCEMENT_METHODS:
        raise ValueError(f"Unknown enhancement method '{method}', expected one of {ENHANCEMENT_METHODS}")
    if wav.size < 32:
        return wav.astype(np.float32)

    if method == "raw":
        return _normalize_active_rms_safe(wav, target_rms=0.15)

    if method == "fixed_hf_eq":
        eq = apply_elderly_clarity_eq(wav, sr=sr, center_hz=2600.0, q=0.85, gain_db=2.8)
        return _normalize_active_rms_safe(eq, target_rms=0.15)

    if method == "multiband_eq":
        return apply_band_eq_bank(wav, sr=sr, band_gains_db=(-1.5, 0.5, 1.8, 3.0, 2.5, 1.0))

    if method == "noise_aware_eq":
        ctrl = AdaptiveSpeechController()
        gains = ctrl._compute_noise_aware_gains(env or EnvironmentProfile(env_type="public_indoor", estimated_snr_db=10.0))
        return apply_band_eq_bank(wav, sr=sr, band_gains_db=gains)

    if method == "drc":
        return apply_syllable_drc(wav, sr=sr, threshold_db=-20.0, ratio=3.0, strength=0.85)

    # adaptive_clear_speech: noise-aware multi-band EQ + moderate DRC + safety ceiling
    if plan is not None:
        gains = plan.band_gains_db
        drc_s = plan.drc_strength
    else:
        ctrl = AdaptiveSpeechController()
        eff_env = env or EnvironmentProfile(env_type="public_indoor", estimated_snr_db=10.0)
        gains = ctrl._compute_noise_aware_gains(eff_env)
        drc_s = 0.65

    eq_wav = apply_band_eq_bank(wav, sr=sr, band_gains_db=gains)
    return apply_syllable_drc(eq_wav, sr=sr, threshold_db=-20.0, ratio=2.8, strength=drc_s)
