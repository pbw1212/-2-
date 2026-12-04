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
from e_module.tts_engine import (
    FIXED_CACHEABLE_PROMPTS,
    PipelinedPlaybackResult,
    SynthResult,
    Tacotron2Engine,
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
    """Offline sherpa-onnx TTS engine wrapper for Matcha+Vocos and VITS-AISHELL3."""

    def __init__(
        self,
        backend: str = "matcha_vocos",
        models_dir: Path = SHERPA_MODELS_DIR,
        num_threads: int = 2,
        sid: Optional[int] = None,
        cache_dir: Path = CACHE_DIR,
        use_rule_far: bool = False,
    ) -> None:
        import sherpa_onnx

        self.backend_name = self._canonical_backend(backend)
        self.models_dir = Path(models_dir)
        self.num_threads = int(num_threads)
        self.cache_dir = Path(cache_dir)
        self.use_rule_far = bool(use_rule_far)

        t0 = time.perf_counter()
        if self.backend_name == "matcha_vocos":
            m_dir = self.models_dir / "matcha-icefall-zh-baker"
            vocos_path = self.models_dir / "vocos-22khz-univ.onnx"
            acoustic_path = m_dir / "model-steps-3.onnx"
            if not acoustic_path.is_file() or not vocos_path.is_file():
                raise FileNotFoundError(
                    f"Missing Matcha+Vocos models under {self.models_dir}; run `python e_module/fetch_models.py --backend matcha`"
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
            # Fixed clear speaker ID from AISHELL-3 (174 speakers)
            self.sid = 66 if sid is None else int(sid)
            self.training_source = "AISHELL-3 zh-CN multi-speaker (8 kHz; sid=66)"
            self.model_size_mb = _dir_onnx_size_mb([model_path])
        else:
            raise ValueError(f"Unsupported backend: {backend}")

        self.tts = sherpa_onnx.OfflineTts(cfg)
        self.sample_rate = int(self.tts.sample_rate)
        self.cold_load_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        self.quantized = False
        self.quantize_mode = "onnx_fp32"
        self.vocoder_mode = "vocos_22khz" if self.backend_name == "matcha_vocos" else "vits_end2end"

    @staticmethod
    def _canonical_backend(name: str) -> str:
        low = name.strip().lower()
        if low in ("matcha", "matcha_vocos", "matcha-vocos"):
            return "matcha_vocos"
        if low in ("vits", "vits_aishell3", "vits-aishell3"):
            return "vits_aishell3"
        return low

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
    ) -> Tuple[str, List[HintSegment]]:
        normalized, _, _ = normalize_text(text)
        if style == "field_protected":
            return build_hint_aware_segments(
                text,
                action=action,
                speech_hints=speech_hints,
                pause_ms=pause_ms,
                short_pause_ms=short_pause_ms,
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
    ) -> SynthResult:
        """Synthesize Chinese text offline via sherpa-onnx and save a normalized 16-bit PCM WAV."""
        t_total_0 = time.perf_counter()
        eff_style, eff_clear, eff_eq, eff_trim = self._resolve_style(
            speaking_style, clear_speech, trim_silence, clarity_eq_gain_db, speech_hints
        )

        t_fe_0 = time.perf_counter()
        normalized, segments = self._plan_segments(
            text,
            action=action,
            style=eff_style,
            pause_ms=pause_ms,
            short_pause_ms=short_pause_ms,
            speech_hints=speech_hints,
            split_clauses=False,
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
) -> Any:
    """Factory returning a ready TTS engine for Tacotron2, Matcha+Vocos, or VITS-AISHELL3."""
    key = backend.strip().lower()
    if key in ("real", "tacotron2"):
        return Tacotron2Engine(
            quantize_mode="lstm_converted",
            vocoder_mode="fast_griffin_lim",
            gl_iters=DEFAULT_FAST_GL_ITERS,
            max_decoder_steps=1000,
            cache_dir=cache_dir,
        )
    if key in ("matcha", "matcha_vocos", "matcha-vocos", "vits", "vits_aishell3", "vits-aishell3"):
        return SherpaOnnxTTSEngine(
            backend=key,
            models_dir=models_dir,
            num_threads=num_threads,
            sid=sid,
            cache_dir=cache_dir,
        )
    raise ValueError(f"Unsupported TTS backend '{backend}'")
