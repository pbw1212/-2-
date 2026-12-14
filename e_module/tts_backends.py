"""Multi-backend offline Chinese TTS adapters (Tacotron2, Matcha+Vocos, VITS-AISHELL3)."""

from __future__ import annotations

import hashlib
import json
import queue
import shutil
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.io import wavfile

from e_module.audio_player import AudioPlayer, PlaybackOutcome
from e_module.clear_speech import (
    apply_elderly_clarity_eq,
    measure_clarity_band_ratio_db,
    trim_segment_silence,
)
from e_module.config import (
    CACHE_DIR,
    DEFAULT_FAST_GL_ITERS,
    DEFAULT_PAUSE_MS,
    DEFAULT_SHORT_PAUSE_MS,
)
from e_module.events import monotonic_ms
from e_module.fetch_models import SHERPA_MODELS_DIR
from e_module.tts_common import (
    FIXED_CACHEABLE_PROMPTS,
    PipelinedPlaybackResult,
    SynthResult,
    _normalize_segment,
    _save_normalized_int16_wav,
)
from e_module.tts_frontend import (
    HintSegment,
    _group_for_prosody,
    build_hint_aware_segments,
    normalize_text,
)


def _dir_onnx_size_mb(paths: List[Path]) -> float:
    total = sum(p.stat().st_size for p in paths if p.is_file())
    return round(total / (1024.0 * 1024.0), 2)


class SherpaOnnxTTSEngine:
    """Offline sherpa-onnx TTS engine wrapper for Matcha+Vocos, VITS, Piper, and MeloTTS."""

    def __init__(
        self,
        backend: str = "matcha_vocos",
        models_dir: Path = SHERPA_MODELS_DIR,
        num_threads: int = 2,
        sid: Optional[int] = None,
        cache_dir: Path = CACHE_DIR,
        use_rule_far: bool = False,
        acoustic_model_path: Optional[Path] = None,
        vocoder_path: Optional[Path] = None,
        ode_steps: Optional[int] = None,
        quantize_mode: Optional[str] = None,
    ) -> None:
        import sherpa_onnx

        self.backend_name = self._canonical_backend(backend)
        self.models_dir = Path(models_dir)
        self.num_threads = int(num_threads)
        self.cache_dir = Path(cache_dir)
        self.use_rule_far = bool(use_rule_far)
        self.ode_steps = int(ode_steps) if ode_steps is not None else 3

        t0 = time.perf_counter()
        if self.backend_name == "matcha_vocos":
            m_dir = self.models_dir / "matcha-icefall-zh-baker"
            vocos_path = Path(vocoder_path) if vocoder_path is not None else (self.models_dir / "vocos-22khz-univ.onnx")
            if acoustic_model_path is not None:
                acoustic_path = Path(acoustic_model_path)
            else:
                acoustic_path = m_dir / f"model-steps-{self.ode_steps}.onnx"
            if not acoustic_path.is_file() or not vocos_path.is_file():
                raise FileNotFoundError(
                    f"Missing Matcha+Vocos models ({acoustic_path}, {vocos_path}); run `python e_module/fetch_models.py --backend matcha`"
                )
            fsts = [str(p) for p in (m_dir / "phone.fst", m_dir / "date.fst", m_dir / "number.fst") if p.is_file()]
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(
                        acoustic_model=str(acoustic_path),
                        vocoder=str(vocos_path),
                        lexicon=str(m_dir / "lexicon.txt"),
                        tokens=str(m_dir / "tokens.txt"),
                        dict_dir=str(m_dir / "dict") if (m_dir / "dict").is_dir() else "",
                    ),
                    num_threads=self.num_threads,
                    provider="cpu",
                ),
                rule_fsts=",".join(fsts),
                max_num_sentences=1,
            )
            self.sid = 0 if sid is None else int(sid)
            self.training_source = "DataBaker zh-CN (single female speaker)"
            self.model_size_mb = _dir_onnx_size_mb([acoustic_path, vocos_path])
            self.vocoder_mode = f"{vocos_path.stem}"
        elif self.backend_name == "vits_aishell3":
            v_dir = self.models_dir / "vits-icefall-zh-aishell3"
            model_path = v_dir / "model.onnx"
            if not model_path.is_file():
                raise FileNotFoundError(
                    f"Missing VITS AISHELL-3 model under {self.models_dir}; run `python e_module/fetch_models.py --backend vits`"
                )
            fsts = [
                str(p)
                for p in (
                    v_dir / "phone.fst",
                    v_dir / "date.fst",
                    v_dir / "number.fst",
                    v_dir / "new_heteronym.fst",
                )
                if p.is_file()
            ]
            rule_far = str(v_dir / "rule.far") if (self.use_rule_far and (v_dir / "rule.far").is_file()) else ""
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                        model=str(model_path),
                        lexicon=str(v_dir / "lexicon.txt"),
                        tokens=str(v_dir / "tokens.txt"),
                    ),
                    num_threads=self.num_threads,
                    provider="cpu",
                ),
                rule_fsts=",".join(fsts),
                rule_fars=rule_far,
                max_num_sentences=1,
            )
            self.sid = 66 if sid is None else int(sid)
            self.training_source = "AISHELL-3 zh-CN multi-speaker (8 kHz; sid=66)"
            self.model_size_mb = _dir_onnx_size_mb([model_path])
            self.vocoder_mode = "vits_end2end"
        elif self.backend_name in ("piper_zh_xiaoya", "piper_zh_xiaoya_int8"):
            is_int8 = self.backend_name.endswith("_int8")
            p_dir = self.models_dir / (
                "vits-piper-zh_CN-xiao_ya-medium-int8" if is_int8 else "vits-piper-zh_CN-xiao_ya-medium"
            )
            model_path = p_dir / "zh_CN-xiao_ya-medium.onnx"
            if not model_path.is_file():
                raise FileNotFoundError(f"Missing Piper XiaoYa model under {p_dir}")
            fsts = [str(p_dir / f) for f in ("phone.fst", "date.fst", "number.fst") if (p_dir / f).is_file()]
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                        model=str(model_path),
                        lexicon=str(p_dir / "lexicon.txt"),
                        tokens=str(p_dir / "tokens.txt"),
                    ),
                    num_threads=self.num_threads,
                    provider="cpu",
                ),
                rule_fsts=",".join(fsts),
                max_num_sentences=1,
            )
            self.sid = 0 if sid is None else int(sid)
            self.training_source = f"Piper zh_CN-xiao_ya-medium (22.05 kHz; {'int8' if is_int8 else 'fp32'})"
            self.model_size_mb = _dir_onnx_size_mb([model_path])
            self.vocoder_mode = "piper_vits_end2end"
            if quantize_mode is None:
                quantize_mode = "onnx_int8" if is_int8 else "onnx_fp32"
        elif self.backend_name == "vits_zh_fanchen":
            v_dir = self.models_dir / "vits-zh-hf-fanchen-C"
            model_path = v_dir / "vits-zh-hf-fanchen-C.onnx"
            if not model_path.is_file():
                raise FileNotFoundError(f"Missing VITS Fanchen-C model under {v_dir}")
            fsts = [
                str(v_dir / f)
                for f in ("phone.fst", "date.fst", "number.fst", "new_heteronym.fst")
                if (v_dir / f).is_file()
            ]
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                        model=str(model_path),
                        lexicon=str(v_dir / "lexicon.txt"),
                        tokens=str(v_dir / "tokens.txt"),
                        dict_dir=str(v_dir / "dict") if (v_dir / "dict").is_dir() else "",
                    ),
                    num_threads=self.num_threads,
                    provider="cpu",
                ),
                rule_fsts=",".join(fsts),
                max_num_sentences=1,
            )
            self.sid = 0 if sid is None else int(sid)
            self.training_source = "VITS-ZH Fanchen-C (16 kHz; multi-speaker sid=0)"
            self.model_size_mb = _dir_onnx_size_mb([model_path])
            self.vocoder_mode = "vits_end2end"
        elif self.backend_name in ("melotts_zh_en", "melotts_zh_en_int8"):
            is_int8 = self.backend_name.endswith("_int8")
            m_dir = self.models_dir / "vits-melo-tts-zh_en"
            model_path = m_dir / ("model.int8.onnx" if is_int8 else "model.onnx")
            if not model_path.is_file():
                raise FileNotFoundError(f"Missing MeloTTS model {model_path}")
            fsts = [
                str(m_dir / f)
                for f in ("phone.fst", "date.fst", "number.fst", "new_heteronym.fst")
                if (m_dir / f).is_file()
            ]
            cfg = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                        model=str(model_path),
                        lexicon=str(m_dir / "lexicon.txt"),
                        tokens=str(m_dir / "tokens.txt"),
                        dict_dir=str(m_dir / "dict") if (m_dir / "dict").is_dir() else "",
                    ),
                    num_threads=self.num_threads,
                    provider="cpu",
                ),
                rule_fsts=",".join(fsts),
                max_num_sentences=1,
            )
            self.sid = 0 if sid is None else int(sid)
            self.training_source = f"MeloTTS zh-en (44.1 kHz; {'int8' if is_int8 else 'fp32'})"
            self.model_size_mb = _dir_onnx_size_mb([model_path])
            self.vocoder_mode = "melotts_vits_end2end"
            if quantize_mode is None:
                quantize_mode = "onnx_int8" if is_int8 else "onnx_fp32"
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        self.tts = sherpa_onnx.OfflineTts(cfg)
        self.sample_rate = int(self.tts.sample_rate)
        self.cold_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.quantize_mode = quantize_mode or "onnx_fp32"
        self.quantized = self.quantize_mode != "onnx_fp32"

    @staticmethod
    def _canonical_backend(name: str) -> str:
        low = name.strip().lower()
        aliases = {
            "matcha": "matcha_vocos",
            "matcha_vocos": "matcha_vocos",
            "matcha-vocos": "matcha_vocos",
            "vits": "vits_aishell3",
            "vits_aishell3": "vits_aishell3",
            "vits-aishell3": "vits_aishell3",
            "piper": "piper_zh_xiaoya",
            "piper_zh_xiaoya": "piper_zh_xiaoya",
            "piper_xiaoya": "piper_zh_xiaoya",
            "piper_zh_xiaoya_int8": "piper_zh_xiaoya_int8",
            "piper_int8": "piper_zh_xiaoya_int8",
            "vits_zh_fanchen": "vits_zh_fanchen",
            "vits_fanchen": "vits_zh_fanchen",
            "melotts": "melotts_zh_en",
            "melotts_zh_en": "melotts_zh_en",
            "melotts_zh_en_int8": "melotts_zh_en_int8",
            "melotts_int8": "melotts_zh_en_int8",
        }
        return aliases.get(low, low)

    def warmup(self) -> float:
        t0 = time.perf_counter()
        _ = self.tts.generate("你好。", sid=self.sid, speed=1.0)
        return round((time.perf_counter() - t0) * 1000.0, 2)

    @staticmethod
    def _resolve_style(
        speaking_style: Optional[str],
        clear_speech: bool,
        trim_silence: bool,
        clarity_eq_gain_db: float,
        speech_hints: Optional[Dict[str, Any]],
    ) -> Tuple[str, bool, float, bool]:
        hints = speech_hints if isinstance(speech_hints, dict) else {}
        rate = hints.get("rate", "normal")
        has_keys = bool(hints.get("key_fields"))

        if speaking_style == "default":
            return "default", False, 0.0, trim_silence
        if speaking_style == "slow_uniform":
            return "slow_uniform", False, 0.0, trim_silence
        if speaking_style == "field_protected" or clear_speech or has_keys:
            return "field_protected", True, clarity_eq_gain_db, True
        if rate == "slow":
            return "slow_uniform", False, 0.0, trim_silence
        return "default", False, 0.0, trim_silence

    def _plan_segments(
        self,
        text: str,
        action: Optional[str],
        style: str,
        pause_ms: int,
        short_pause_ms: int,
        speech_hints: Optional[Dict[str, Any]],
        split_clauses: bool,
        use_hint_segmentation: Optional[bool] = None,
        key_pause_ms: Optional[int] = None,
    ) -> Tuple[str, List[HintSegment]]:
        normalized, _, _ = normalize_text(text)
        use_hint = (style == "field_protected") if use_hint_segmentation is None else bool(use_hint_segmentation)
        if use_hint:
            eff_key_pause = (
                (0 if pause_ms == 0 and short_pause_ms == 0 else 200)
                if key_pause_ms is None
                else int(key_pause_ms)
            )
            return build_hint_aware_segments(
                text,
                action=action,
                speech_hints=speech_hints,
                pause_ms=pause_ms,
                short_pause_ms=short_pause_ms,
                key_pause_ms=eff_key_pause,
            )
        if split_clauses:
            grouped = _group_for_prosody(normalized, action=action)
            segs: List[HintSegment] = []
            for idx, (clause, is_major) in enumerate(grouped):
                p = 0 if idx == len(grouped) - 1 else (pause_ms if is_major else short_pause_ms)
                segs.append(HintSegment(text=clause.strip(), pause_after_ms=p, is_key_field=False))
            return normalized, segs
        return normalized, [HintSegment(text=normalized, pause_after_ms=0, is_key_field=False)]

    def _speed_for_segment(self, style: str, seg: HintSegment, speech_hints: Optional[Dict[str, Any]]) -> float:
        hint_rate = (speech_hints or {}).get("rate", "normal") if isinstance(speech_hints, dict) else "normal"
        if style == "slow_uniform":
            return 0.82
        if style == "field_protected":
            if seg.is_key_field:
                return 0.78 if hint_rate == "slow" else 0.82
            return 0.90 if hint_rate == "slow" else 1.0
        return 0.88 if hint_rate == "slow" else 1.0

    def _cache_key(
        self,
        normalized_text: str,
        style: str,
        pause_ms: int,
        short_pause_ms: int,
        trim_silence: bool,
        eq_gain_db: float,
        speech_hints: Optional[Dict[str, Any]],
    ) -> str:
        payload = json.dumps(
            {
                "backend": self.backend_name,
                "sid": self.sid,
                "num_threads": self.num_threads,
                "normalized_text": normalized_text,
                "style": style,
                "pause_ms": pause_ms,
                "short_pause_ms": short_pause_ms,
                "trim_silence": trim_silence,
                "eq_gain_db": eq_gain_db,
                "speech_hints": speech_hints,
            },
            ensure_ascii=False,
            sort_keys=True,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]

    def _generate_chunk_audio(self, seg_text: str, speed: float, trim: bool) -> Tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        audio = self.tts.generate(seg_text, sid=self.sid, speed=float(speed))
        synth_ms = (time.perf_counter() - t0) * 1000.0
        wav = np.asarray(audio.samples, dtype=np.float32)
        if trim and wav.size > int(0.05 * self.sample_rate):
            wav = trim_segment_silence(wav, sr=self.sample_rate)
        wav = _normalize_segment(wav)
        return wav, synth_ms

    def synthesize(
        self,
        text: str,
        output_wav: Path,
        mode: str = "tn_psp_ec",
        action: Optional[str] = None,
        pause_ms: int = DEFAULT_PAUSE_MS,
        short_pause_ms: int = DEFAULT_SHORT_PAUSE_MS,
        cacheable: Optional[bool] = None,
        use_cache: bool = True,
        clear_speech: bool = False,
        trim_silence: bool = False,
        clarity_eq_gain_db: float = 2.8,
        speech_hints: Optional[Dict[str, Any]] = None,
        speaking_style: Optional[str] = None,
        override_speed: Optional[float] = None,
        override_key_speed: Optional[float] = None,
        override_non_key_speed: Optional[float] = None,
        use_hint_segmentation: Optional[bool] = None,
        apply_eq: Optional[bool] = None,
        key_pause_ms: Optional[int] = None,
    ) -> SynthResult:
        """Synthesize Chinese text offline via sherpa-onnx and save a normalized 16-bit PCM WAV."""
        t_total_0 = time.perf_counter()
        eff_style, eff_clear, eff_eq, eff_trim = self._resolve_style(
            speaking_style, clear_speech, trim_silence, clarity_eq_gain_db, speech_hints
        )
        if apply_eq is not None:
            eff_clear = bool(apply_eq)
            eff_eq = (clarity_eq_gain_db if clarity_eq_gain_db > 0 else 2.8) if eff_clear else 0.0
        if trim_silence is not None and (
            override_speed is not None
            or override_key_speed is not None
            or override_non_key_speed is not None
            or use_hint_segmentation is not None
            or apply_eq is not None
        ):
            eff_trim = bool(trim_silence)

        t_fe_0 = time.perf_counter()
        normalized, segments = self._plan_segments(
            text,
            action=action,
            style=eff_style,
            pause_ms=pause_ms,
            short_pause_ms=short_pause_ms,
            speech_hints=speech_hints,
            split_clauses=False,
            use_hint_segmentation=use_hint_segmentation,
            key_pause_ms=key_pause_ms,
        )
        frontend_ms = (time.perf_counter() - t_fe_0) * 1000.0

        is_cacheable = bool(cacheable) if cacheable is not None else (text.strip() in FIXED_CACHEABLE_PROMPTS)
        cache_key = self._cache_key(normalized, eff_style, pause_ms, short_pause_ms, eff_trim, eff_eq, speech_hints)
        cache_wav = self.cache_dir / f"{cache_key}.wav"
        cache_meta = self.cache_dir / f"{cache_key}.json"

        if use_cache and is_cacheable and cache_wav.exists() and cache_meta.exists():
            output_wav.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(cache_wav, output_wav)
            sr, data = wavfile.read(str(output_wav))
            num_samples = int(data.shape[0])
            dur_s = float(num_samples / sr)
            total_ms = (time.perf_counter() - t_total_0) * 1000.0
            meta = json.loads(cache_meta.read_text(encoding="utf-8"))
            return SynthResult(
                wav_path=str(output_wav),
                sample_rate=int(sr),
                num_samples=num_samples,
                audio_duration_s=round(dur_s, 4),
                frontend_ms=round(frontend_ms, 2),
                tacotron2_ms=0.0,
                vocoder_ms=0.0,
                postprocess_ms=round(total_ms - frontend_ms, 2),
                total_ms=round(total_ms, 2),
                rtf=round((total_ms / 1000.0) / max(dur_s, 1e-6), 4),
                cache_hit=True,
                hit_max_steps=False,
                quantized=False,
                quantize_mode=self.quantize_mode,
                vocoder_mode=self.vocoder_mode,
                mode=f"{self.backend_name}:{eff_style}",
                trace=meta.get("trace", {}),
                clarity_band_db=float(meta.get("clarity_band_db", 0.0)),
                clear_speech=eff_clear,
            )

        synth_total_ms = 0.0
        chunks: List[np.ndarray] = []
        seg_trace: List[Dict[str, Any]] = []
        for idx, seg in enumerate(segments):
            if override_speed is not None:
                spd = float(override_speed)
            elif seg.is_key_field and override_key_speed is not None:
                spd = float(override_key_speed)
            elif (not seg.is_key_field) and override_non_key_speed is not None:
                spd = float(override_non_key_speed)
            else:
                spd = self._speed_for_segment(eff_style, seg, speech_hints)
            wav_chunk, seg_ms = self._generate_chunk_audio(seg.text, spd, eff_trim)
            synth_total_ms += seg_ms
            chunks.append(wav_chunk)
            seg_trace.append(
                {
                    "text": seg.text,
                    "speed": spd,
                    "is_key_field": seg.is_key_field,
                    "field_labels": seg.field_labels,
                    "pause_after_ms": seg.pause_after_ms,
                }
            )
            if seg.pause_after_ms > 0 and idx < len(segments) - 1:
                sil_samples = int(round(seg.pause_after_ms * self.sample_rate / 1000.0))
                if sil_samples > 0:
                    chunks.append(np.zeros(sil_samples, dtype=np.float32))

        t_post_0 = time.perf_counter()
        full_wav = np.concatenate(chunks) if chunks else np.zeros(int(0.1 * self.sample_rate), dtype=np.float32)
        if eff_clear and eff_eq > 0:
            full_wav = apply_elderly_clarity_eq(full_wav, sr=self.sample_rate, gain_db=eff_eq)

        clarity_band_db = measure_clarity_band_ratio_db(full_wav, sr=self.sample_rate)
        sr, num_samples = _save_normalized_int16_wav(full_wav, output_wav, self.sample_rate)
        postprocess_ms = (time.perf_counter() - t_post_0) * 1000.0

        trace = {
            "backend": self.backend_name,
            "sample_rate": self.sample_rate,
            "sid": self.sid,
            "training_source": self.training_source,
            "speaking_style": eff_style,
            "normalized_text": normalized,
            "segments": seg_trace,
        }

        if use_cache and is_cacheable:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(output_wav, cache_wav)
            cache_meta.write_text(
                json.dumps({"clarity_band_db": clarity_band_db, "trace": trace}, ensure_ascii=False),
                encoding="utf-8",
            )

        dur_s = float(num_samples / sr)
        total_ms = (time.perf_counter() - t_total_0) * 1000.0
        return SynthResult(
            wav_path=str(output_wav),
            sample_rate=sr,
            num_samples=num_samples,
            audio_duration_s=round(dur_s, 4),
            frontend_ms=round(frontend_ms, 2),
            tacotron2_ms=round(synth_total_ms, 2),
            vocoder_ms=0.0,
            postprocess_ms=round(postprocess_ms, 2),
            total_ms=round(total_ms, 2),
            rtf=round((total_ms / 1000.0) / max(dur_s, 1e-6), 4),
            cache_hit=False,
            hit_max_steps=False,
            quantized=False,
            quantize_mode=self.quantize_mode,
            vocoder_mode=self.vocoder_mode,
            mode=f"{self.backend_name}:{eff_style}",
            trace=trace,
            clarity_band_db=clarity_band_db,
            clear_speech=eff_clear,
        )

    def synthesize_and_play_pipelined(
        self,
        text: str,
        output_dir: Path,
        stem: str,
        player: AudioPlayer,
        mode: str = "tn_psp_ec",
        action: Optional[str] = None,
        pause_ms: int = DEFAULT_PAUSE_MS,
        short_pause_ms: int = DEFAULT_SHORT_PAUSE_MS,
        cacheable: Optional[bool] = None,
        use_cache: bool = True,
        clear_speech: bool = True,
        trim_silence: bool = True,
        clarity_eq_gain_db: float = 2.8,
        speech_hints: Optional[Dict[str, Any]] = None,
        speaking_style: Optional[str] = None,
    ) -> PipelinedPlaybackResult:
        """Synthesize segment 0 and start playback immediately while synthesizing remaining segments."""
        t_wall_0 = time.perf_counter()
        eff_style, eff_clear, eff_eq, eff_trim = self._resolve_style(
            speaking_style, clear_speech, trim_silence, clarity_eq_gain_db, speech_hints
        )
        _, segments = self._plan_segments(
            text,
            action=action,
            style=eff_style,
            pause_ms=pause_ms,
            short_pause_ms=short_pause_ms,
            speech_hints=speech_hints,
            split_clauses=True,
        )

        is_cacheable = bool(cacheable) if cacheable is not None else (text.strip() in FIXED_CACHEABLE_PROMPTS)
        if use_cache and is_cacheable:
            whole_wav = output_dir / f"{stem}.wav"
            res = self.synthesize(
                text=text,
                output_wav=whole_wav,
                mode=mode,
                action=action,
                pause_ms=pause_ms,
                short_pause_ms=short_pause_ms,
                cacheable=True,
                use_cache=True,
                clear_speech=eff_clear,
                trim_silence=eff_trim,
                clarity_eq_gain_db=eff_eq,
                speech_hints=speech_hints,
                speaking_style=eff_style,
            )
            if res.cache_hit:
                ttfa_ms = (time.perf_counter() - t_wall_0) * 1000.0
                ready_mono = monotonic_ms()
                outcome = player.play(whole_wav)
                player.stop()
                return PipelinedPlaybackResult(
                    success=outcome.success,
                    ttfa_ms=round(ttfa_ms, 2),
                    total_synth_ms=res.total_ms,
                    total_wall_ms=round((time.perf_counter() - t_wall_0) * 1000.0, 2),
                    audio_duration_s=res.audio_duration_s,
                    segment_count=len(segments),
                    underrun_count=0,
                    cache_hit=True,
                    hit_max_steps=False,
                    playback_start_mono_ms=outcome.playback_start_mono_ms,
                    playback_end_mono_ms=outcome.playback_end_mono_ms,
                    error_code=outcome.error_code,
                    backend=outcome.backend,
                    segment_wavs=[str(whole_wav)],
                    first_chunk_ready_mono_ms=ready_mono,
                    planned_pause_total_ms=0.0,
                    extra_wait_gap_ms=0.0,
                    extra_wait_gaps_ms=[],
                    rtf=res.rtf,
                    proxy_timing_note=outcome.proxy_timing_note,
                )

        output_dir.mkdir(parents=True, exist_ok=True)
        seg_queue: queue.Queue[Optional[Dict[str, Any]]] = queue.Queue(maxsize=8)
        producer_errors: List[Exception] = []
        planned_pause_total_ms = float(
            sum(seg.pause_after_ms for idx, seg in enumerate(segments) if idx < len(segments) - 1 and seg.pause_after_ms > 0)
        )

        def _producer() -> None:
            try:
                for idx, seg in enumerate(segments):
                    spd = self._speed_for_segment(eff_style, seg, speech_hints)
                    seg_wav, seg_synth_ms = self._generate_chunk_audio(seg.text, spd, eff_trim)
                    if eff_clear and eff_eq > 0:
                        seg_wav = apply_elderly_clarity_eq(seg_wav, sr=self.sample_rate, gain_db=eff_eq)
                    if seg.pause_after_ms > 0 and idx < len(segments) - 1:
                        sil = np.zeros(int(round(seg.pause_after_ms * self.sample_rate / 1000.0)), dtype=np.float32)
                        seg_wav = np.concatenate([seg_wav, sil])
                    seg_path = output_dir / f"{stem}_seg{idx}.wav"
                    sr, n_samp = _save_normalized_int16_wav(seg_wav, seg_path, self.sample_rate, preserve_level=True)
                    seg_queue.put(
                        {
                            "idx": idx,
                            "wav_path": seg_path,
                            "synth_ms": seg_synth_ms,
                            "duration_s": n_samp / sr,
                            "ready_mono_ms": monotonic_ms(),
                        }
                    )
            except Exception as exc:
                producer_errors.append(exc)
            finally:
                seg_queue.put(None)

        thread = threading.Thread(target=_producer, daemon=True)
        thread.start()

        ttfa_ms = 0.0
        total_synth_ms = 0.0
        total_dur_s = 0.0
        underrun_count = 0
        extra_wait_gaps_ms: List[float] = []
        seg_paths: List[str] = []
        first_chunk_ready_mono: Optional[int] = None
        first_play_start: Optional[int] = None
        last_play_end: Optional[int] = None
        last_backend = "unknown"
        last_proxy_note = "process_invocation_proxy"
        err_code: Optional[str] = None
        success = True

        while True:
            t_wait0 = time.perf_counter()
            was_empty = seg_queue.empty()
            item = seg_queue.get()
            wait_ms = (time.perf_counter() - t_wait0) * 1000.0
            if item is None:
                break

            idx = item["idx"]
            if idx == 0:
                ttfa_ms = (time.perf_counter() - t_wall_0) * 1000.0
                first_chunk_ready_mono = item.get("ready_mono_ms")
            elif was_empty and wait_ms > 5.0:
                underrun_count += 1
                extra_wait_gaps_ms.append(round(wait_ms, 2))

            total_synth_ms += item["synth_ms"]
            total_dur_s += item["duration_s"]
            seg_paths.append(str(item["wav_path"]))

            outcome: PlaybackOutcome = player.play(item["wav_path"])
            last_backend = outcome.backend
            last_proxy_note = outcome.proxy_timing_note
            if first_play_start is None:
                first_play_start = outcome.playback_start_mono_ms
            last_play_end = outcome.playback_end_mono_ms
            if not outcome.success:
                success = False
                err_code = outcome.error_code or "device_error"
                player.stop()
                break

        thread.join(timeout=30.0)
        player.stop()

        if producer_errors and success:
            success = False
            err_code = f"synth_error:{type(producer_errors[0]).__name__}"

        extra_wait_total = round(sum(extra_wait_gaps_ms), 2)
        pipe_rtf = round((total_synth_ms / 1000.0) / max(total_dur_s, 1e-6), 4)
        return PipelinedPlaybackResult(
            success=success,
            ttfa_ms=round(ttfa_ms, 2),
            total_synth_ms=round(total_synth_ms, 2),
            total_wall_ms=round((time.perf_counter() - t_wall_0) * 1000.0, 2),
            audio_duration_s=round(total_dur_s, 4),
            segment_count=len(segments),
            underrun_count=underrun_count,
            cache_hit=False,
            hit_max_steps=False,
            playback_start_mono_ms=first_play_start,
            playback_end_mono_ms=last_play_end,
            error_code=err_code,
            backend=last_backend,
            segment_wavs=seg_paths,
            first_chunk_ready_mono_ms=first_chunk_ready_mono,
            planned_pause_total_ms=round(planned_pause_total_ms, 2),
            extra_wait_gap_ms=extra_wait_total,
            extra_wait_gaps_ms=extra_wait_gaps_ms,
            rtf=pipe_rtf,
            proxy_timing_note=last_proxy_note,
        )


def create_tts_engine(
    backend: str = "tacotron2",
    *,
    num_threads: int = 2,
    cache_dir: Path = CACHE_DIR,
    models_dir: Path = SHERPA_MODELS_DIR,
    sid: Optional[int] = None,
    acoustic_model_path: Optional[Path] = None,
    vocoder_path: Optional[Path] = None,
    ode_steps: Optional[int] = None,
    quantize_mode: Optional[str] = None,
) -> Any:
    """Factory returning a ready TTS engine for Tacotron2, Matcha+Vocos, VITS, Piper, or MeloTTS."""
    key = backend.strip().lower()
    if key in ("real", "tacotron2"):
        from e_module.tts_engine import Tacotron2Engine

        return Tacotron2Engine(
            quantize_mode="lstm_converted",
            vocoder_mode="fast_griffin_lim",
            gl_iters=DEFAULT_FAST_GL_ITERS,
            max_decoder_steps=1000,
            cache_dir=cache_dir,
        )
    canon = SherpaOnnxTTSEngine._canonical_backend(key)
    supported_sherpa = (
        "matcha_vocos",
        "vits_aishell3",
        "piper_zh_xiaoya",
        "piper_zh_xiaoya_int8",
        "vits_zh_fanchen",
        "melotts_zh_en",
        "melotts_zh_en_int8",
    )
    if canon in supported_sherpa:
        return SherpaOnnxTTSEngine(
            backend=canon,
            models_dir=models_dir,
            num_threads=num_threads,
            sid=sid,
            cache_dir=cache_dir,
            acoustic_model_path=acoustic_model_path,
            vocoder_path=vocoder_path,
            ode_steps=ode_steps,
            quantize_mode=quantize_mode,
        )
    raise ValueError(f"Unsupported TTS backend '{backend}'")


class AdaptivePromptCache:
    """Frequency- and recency-aware prompt cache manager for offline clinic speech."""

    def __init__(self, max_entries: int = 64, prewarm_min_hits: int = 2) -> None:
        self.max_entries = max(4, int(max_entries))
        self.prewarm_min_hits = int(prewarm_min_hits)
        self._counts: Dict[str, int] = {}
        self._last_used: Dict[str, float] = {}
        self._cached_keys: set[str] = set()
        self.hits = 0
        self.misses = 0
        self.evictions = 0

    def record_access(self, key: str, was_hit: bool) -> Dict[str, Any]:
        self._counts[key] = self._counts.get(key, 0) + 1
        self._last_used[key] = time.monotonic()
        if was_hit:
            self.hits += 1
        else:
            self.misses += 1
            self._cached_keys.add(key)
        evicted: List[str] = []
        while len(self._cached_keys) > self.max_entries:
            # Evict lowest frequency, breaking ties by oldest access time
            victim = min(self._cached_keys, key=lambda k: (self._counts.get(k, 0), self._last_used.get(k, 0.0)))
            self._cached_keys.remove(victim)
            evicted.append(victim)
            self.evictions += 1
        return {
            "key": key,
            "count": self._counts[key],
            "should_prewarm": self._counts[key] >= self.prewarm_min_hits,
            "evicted": evicted,
        }

    def stats(self) -> Dict[str, Any]:
        total = self.hits + self.misses
        return {
            "entries": len(self._cached_keys),
            "max_entries": self.max_entries,
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": round(self.hits / total, 4) if total else 0.0,
            "evictions": self.evictions,
            "top_prompts": sorted(self._counts.items(), key=lambda x: -x[1])[:8],
        }


class AdaptiveBackendRouter:
    """Dynamic TTS backend selector balancing latency under CPU load vs medical accuracy."""

    def __init__(
        self,
        primary_backend: str = "matcha_vocos",
        lightweight_backend: str = "piper_zh_xiaoya_int8",
        cpu_threshold_pct: float = 75.0,
    ) -> None:
        self.primary_backend = primary_backend
        self.lightweight_backend = lightweight_backend
        self.cpu_threshold_pct = float(cpu_threshold_pct)

    def select(
        self,
        *,
        tier: int = 1,
        cpu_load_pct: float = 20.0,
        has_key_fields: bool = False,
    ) -> Tuple[str, str]:
        """Select backend based on clinical criticality and current CPU utilization."""
        if tier >= 2 or has_key_fields:
            return self.primary_backend, "clinical_tier2_high_intelligibility"
        if cpu_load_pct >= self.cpu_threshold_pct and tier == 0:
            return self.lightweight_backend, f"high_cpu_{cpu_load_pct:.0f}pct_tier0_offload"
        if tier == 0 and cpu_load_pct >= 55.0:
            return self.lightweight_backend, "moderate_cpu_greeting_fast_path"
        return self.primary_backend, "default_primary_backend"
