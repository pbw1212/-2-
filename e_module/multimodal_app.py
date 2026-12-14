"""Localhost offline 4-in-1 Multimodal Elderly Speech Interaction & Visualization Platform."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
import platform
import sqlite3
import sys
import tempfile
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import psutil
from scipy import signal
from scipy.io import wavfile

from c_module.dialog import DialogService
from e_module.adaptive_speech import (
    AdaptiveSpeechController,
    EnvironmentProfile,
    PersonalizedVoiceStore,
    SemanticContext,
    apply_acoustic_enhancement,
    plan_dynamic_segments,
)
from e_module.audio_player import MockAudioPlayer
from e_module.config import OUTPUTS_DIR, SAMPLE_RATE
from e_module.dual_asr_eval import DualASREvaluator, compute_cer, compute_field_recall_and_ker
from e_module.e_service import EModuleService
from e_module.events import make_event
from e_module.fetch_models import SHERPA_MODELS_DIR
from e_module.handoff_store import (
    HANDOFF_FIELD_KEYS,
    HANDOFF_FIELD_LABELS,
    VALID_HANDOFF_SOURCES,
    HandoffStore,
)
from e_module.latency_analyzer import analyze_trace_file
from e_module.phase3_datasets import load_noise_manifest, mix_noise_from_pool
from e_module.quality_guard import SpeechQualityGuard
from e_module.tts_backends import create_tts_engine
from e_module.tts_common import SynthResult, _normalize_segment, _save_normalized_int16_wav

PHASE3_OUT_DIR = OUTPUTS_DIR / "phase3"
QUANT_MODELS_DIR = SHERPA_MODELS_DIR / "quantized_phase3"
DEFAULT_MULTIMODAL_DB = PHASE3_OUT_DIR / "multimodal_runtime.sqlite3"
DEFAULT_MONITOR_TRACE = PHASE3_OUT_DIR / "live_monitor_trace.jsonl"


def _wav_bytes_b64(wav: np.ndarray, sr: int) -> str:
    buf = io.BytesIO()
    pcm16 = np.clip(np.round(wav.astype(np.float64) * 32767.0), -32768, 32767).astype(np.int16)
    wavfile.write(buf, sr, pcm16)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _compute_viz_arrays(wav_raw: np.ndarray, wav_proc: np.ndarray, sr: int) -> Dict[str, Any]:
    """Compute lightweight real waveform envelope & power spectrum arrays for HTML Canvas visualization."""
    def _env(w: np.ndarray, bins: int = 80) -> List[float]:
        if w.size == 0:
            return [0.0] * bins
        step = max(1, len(w) // bins)
        vals = [float(np.max(np.abs(w[i : i + step]))) for i in range(0, min(len(w), bins * step), step)]
        while len(vals) < bins:
            vals.append(0.0)
        return [round(v, 4) for v in vals[:bins]]

    def _psd(w: np.ndarray) -> Tuple[List[float], List[float]]:
        if w.size < 256:
            return [0.0, 4000.0], [-60.0, -60.0]
        f, p = signal.welch(w.astype(np.float64), fs=sr, nperseg=min(512, len(w)))
        mask = np.logical_and(f >= 100.0, f <= min(7500.0, 0.45 * sr))
        f_sub = f[mask][::2]
        p_sub = 10.0 * np.log10(np.maximum(p[mask][::2], 1e-12))
        return [round(float(x), 1) for x in f_sub], [round(float(y), 2) for y in p_sub]

    freqs, psd_raw = _psd(wav_raw)
    _, psd_proc = _psd(wav_proc)
    return {
        "waveform_raw": _env(wav_raw),
        "waveform_proc": _env(wav_proc),
        "freqs_hz": freqs,
        "psd_raw_db": psd_raw[: len(freqs)],
        "psd_proc_db": psd_proc[: len(freqs)],
    }


class _LazyUiSynth:
    """Fast lightweight tone synthesizer used only when lazy_models=True in unit tests."""

    sample_rate = SAMPLE_RATE

    def synthesize(self, text: str, output_wav: Path, **kwargs: Any) -> SynthResult:
        sr = SAMPLE_RATE
        dur = max(0.75, min(4.0, len(text) * 0.08))
        t = np.arange(int(dur * sr)) / float(sr)
        wav = (0.22 * np.sin(2.0 * np.pi * 320.0 * t)).astype(np.float32)
        fade = min(len(wav) // 4, int(0.06 * sr))
        if fade > 0:
            wav[-fade:] *= np.linspace(1.0, 0.05, fade, dtype=np.float32)
        _save_normalized_int16_wav(wav, output_wav, sr)
        return SynthResult(
            wav_path=str(output_wav),
            sample_rate=sr,
            num_samples=len(wav),
            audio_duration_s=round(dur, 3),
            frontend_ms=0.5,
            tacotron2_ms=4.0,
            vocoder_ms=4.0,
            postprocess_ms=0.5,
            total_ms=9.0,
            rtf=round(0.009 / max(dur, 0.1), 4),
            cache_hit=False,
            hit_max_steps=False,
            quantized=False,
            quantize_mode="lazy_mock",
            vocoder_mode="lazy_mock",
            mode="lazy_mock",
            trace={},
        )


class MultimodalRuntime:
    """Thread-safe offline runtime backing /patient, /doctor, /monitor, and /workbench via live C+E pipeline."""

    def __init__(
        self,
        db_path: Path = DEFAULT_MULTIMODAL_DB,
        monitor_trace_path: Path = DEFAULT_MONITOR_TRACE,
        lazy_models: bool = False,
        enable_quality_guard: bool = False,
    ) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.handoff_store = HandoffStore(self.db_path)
        self.voice_store = PersonalizedVoiceStore(self.db_path)
        self.monitor_trace_path = Path(monitor_trace_path)
        self.lock = threading.RLock()
        self.lazy_models = lazy_models
        self.enable_quality_guard = enable_quality_guard

        self._engines: Dict[str, Any] = {}
        self._evaluator: Optional[DualASREvaluator] = None
        self._guard: Optional[SpeechQualityGuard] = None
        self.ctrl = AdaptiveSpeechController()

        dialog_db = self.db_path.parent / f"{self.db_path.stem}_dialog.sqlite3"
        self.dialog = DialogService(db_path=dialog_db, phase3=True, reference_date="2026-12-14")
        self.dialog.phase3.publish_handoff = self._on_c_publish_handoff

        self._ui_work_dir = self.db_path.parent / "ui_e_work"
        self._e_service: Optional[EModuleService] = None
        self._session_counter = 0
        self.active_session_id = "sess-live-001"
        self.active_profile_id = "p001"
        self._current_context: Optional[Dict[str, Any]] = None
        self._prev_slot_values: Dict[str, str] = {}
        self._corrected_fields: List[str] = []
        self._awaiting_handoff_consent: bool = False
        self._last_playback_result: Optional[Dict[str, Any]] = None

        self.patient_state: Dict[str, Any] = {
            "session_id": self.active_session_id,
            "profile_id": self.active_profile_id,
            "turn_id": 1,
            "dialog_phase": "idle",
            "expected_slot": None,
            "gate_state": "IDLE",
            "awaiting_handoff": False,
            "session_closed": False,
            "needs_clarification": False,
            "quality_issues": [],
            "reply_text": "请说明您本次复诊主要哪里不舒服？",
            "segments": [
                {"text": "请说明您本次复诊主要哪里不舒服？", "is_key_field": False, "speed": 1.0, "pause_after_ms": 0, "duration_ms": 1400, "field_labels": []},
            ],
            "cards": [],
            "audio_b64": "",
            "sample_rate": SAMPLE_RATE,
            "rate_scale": 1.0,
            "repeat_count": 0,
            "authorized_summary_id": "",
            "last_plan_reasons": ["ready_for_patient_utterance"],
            "playback_control": "idle",
            "c_connected": True,
        }
        self._playback_buffer_depth = 0
        self._underrun_count = 0

        if not self.lazy_models:
            self._ensure_primary_engine()

    def _get_e_service(self) -> EModuleService:
        with self.lock:
            if self._e_service is None:
                synth = _LazyUiSynth() if self.lazy_models else self._ensure_primary_engine()
                guard_obj = self._get_guard() if (self.enable_quality_guard and not self.lazy_models) else None
                self._e_service = EModuleService(
                    synthesizer=synth,
                    player=MockAudioPlayer(speed_factor=0.0),
                    work_dir=self._ui_work_dir,
                    log_path=self.monitor_trace_path,
                    mode="tn_psp_ec",
                    clear_speech=True,
                    trim_silence=True,
                    enable_pipelined=False,
                    auto_open_on_complete=False,
                    quality_guard=guard_obj,
                    quality_policy="selective" if guard_obj is not None else "none",
                )
            return self._e_service

    def _on_c_publish_handoff(self, session_id: str, authorize: bool) -> None:
        """Bridge verified C-module summary + confirmation proof directly into HandoffStore."""
        c_summary = self.dialog.store.get(session_id)
        if not c_summary:
            return
        confirmation = self.dialog.store.confirmation(session_id) or {}
        if authorize and (
            confirmation.get("consent") != 1 or confirmation.get("revision") != c_summary["revision"]
        ):
            raise ValueError("医生端授权必须绑定 C 已保存且获患者明确同意的版本")

        fields_in = c_summary.get("fields") or {}
        handoff_fields: Dict[str, Dict[str, str]] = {}
        unconfirmed: List[str] = []
        for key in HANDOFF_FIELD_KEYS:
            item = fields_in.get(key)
            if not isinstance(item, dict):
                continue
            status = item.get("status")
            raw = (item.get("raw") or item.get("value") or "").strip()
            val = (item.get("value") or raw).strip()
            display = raw if (key == "current_medication" and raw) else val
            if status in ("unknown", "skipped") or not display:
                unconfirmed.append(key)
                continue
            src = item.get("source") or "self_report"
            if src not in VALID_HANDOFF_SOURCES:
                src = "self_report"
            handoff_fields[key] = {"value": display, "source": src}

        saved = self.handoff_store.save_summary(
            summary_id=str(c_summary["summary_id"]),
            session_id=str(c_summary["session_id"]),
            revision=int(c_summary["revision"]),
            fields=handoff_fields,
            unconfirmed_fields=unconfirmed,
            shared=bool(authorize),
            confirmed_reply_id=confirmation.get("reply_id"),
            confirmed_turn_id=confirmation.get("reply_turn"),
            spoken_confirm_text=confirmation.get("spoken_text"),
        )
        self.patient_state["authorized_summary_id"] = str(saved["summary_id"])

    def _refresh_cards_from_c(self, session_id: str) -> None:
        """Read real slot state from active C session or saved SummaryStore."""
        c_state = self.dialog.sessions.get(session_id)
        raw_fields: Dict[str, Any] = {}
        if c_state is not None and c_state.fields:
            for k, v in c_state.fields.items():
                raw_fields[k] = {"value": getattr(v, "raw", "") if k == "current_medication" else getattr(v, "value", ""), "status": getattr(v, "status", "reported"), "source": getattr(v, "source", "self_report")}
        else:
            stored = self.dialog.store.get(session_id)
            if stored:
                raw_fields = stored.get("fields") or {}

        cards: List[Dict[str, Any]] = []
        for k in HANDOFF_FIELD_KEYS:
            item = raw_fields.get(k)
            if not isinstance(item, dict):
                continue
            val = str(item.get("value") or "").strip()
            if not val:
                continue
            prev_v = self._prev_slot_values.get(k)
            if prev_v is not None and prev_v != val and k not in self._corrected_fields:
                self._corrected_fields.append(k)
            self._prev_slot_values[k] = val
            is_corr = k in self._corrected_fields
            cards.append(
                {
                    "field": k,
                    "label": HANDOFF_FIELD_LABELS.get(k, k),
                    "value": val,
                    "status": "patient_corrected" if is_corr else str(item.get("source") or "self_report"),
                    "corrected": is_corr,
                }
            )
        self.patient_state["cards"] = cards

    def start_live_session(self, session_id: Optional[str] = None, seed_turns: Optional[List[str]] = None) -> Dict[str, Any]:
        """Start a fresh genuine C+E session and optionally replay real utterances."""
        with self.lock:
            self._session_counter += 1
            sid = session_id or f"sess-ui-{int(time.time())}-{self._session_counter}"
            self.active_session_id = sid
            self._prev_slot_values = {}
            self._corrected_fields = []
            self._awaiting_handoff_consent = False
            self._last_playback_result = None

            svc = self._get_e_service()
            svc.start_session(sid)
            events = self.dialog.start_session(sid)
            ctx = next((ev for ev in events if ev.get("event") == "TURN_CONTEXT"), None)
            if ctx is not None:
                self._current_context = ctx
                svc.handle_turn_context(ctx)

            self.patient_state.update({
                "session_id": sid,
                "turn_id": int(ctx["turn_id"]) if ctx else 1,
                "dialog_phase": (ctx or {}).get("payload", {}).get("dialog_phase", "idle"),
                "expected_slot": (ctx or {}).get("payload", {}).get("expected_slot"),
                "gate_state": "COLLECTING",
                "awaiting_handoff": False,
                "session_closed": False,
                "needs_clarification": False,
                "quality_issues": [],
                "reply_text": "您好，请说说您这次主要哪里不舒服？",
                "cards": [],
                "c_connected": True,
            })
            self.synthesize_patient_turn(self.patient_state["reply_text"], key_fields=[], corrected_fields=[], action="greeting")

            if seed_turns:
                for utt in seed_turns:
                    self.handle_patient_action("user_utterance", utt)
            return dict(self.patient_state)

    def _drive_c_turn(self, user_text: str) -> Dict[str, Any]:
        """Feed one real patient utterance into DialogService -> EModuleService -> DialogService playback loop."""
        with self.lock:
            sid = self.active_session_id
            if sid not in self.dialog.sessions or self.dialog.is_closed(sid):
                self.start_live_session()
                sid = self.active_session_id
            c_state = self.dialog.sessions[sid]
            ctx = c_state.context
            turn_id = int(ctx["turn_id"])
            svc = self._get_e_service()

            asr_ev = make_event(
                "ASR_FINAL",
                sid,
                turn_id,
                {"status": "ok", "final_text": user_text, "start_audio_ms": 0, "end_audio_ms": 1200},
            )
            out_events = self.dialog.handle(asr_ev)
            self._refresh_cards_from_c(sid)

            reply_ev = next((ev for ev in out_events if ev.get("event") == "REPLY_REQUEST"), None)
            if reply_ev is None:
                return dict(self.patient_state)

            payload = reply_ev["payload"]
            reply_text = str(payload.get("reply_text") or "")
            action = str(payload.get("action") or "ask_slot")
            hints = payload.get("speech_hints") or {}
            kf = list(hints.get("key_fields") or [])

            # Execute real EModuleService synthesis + quality guard + playback gating loop
            pb_res, _ = svc.handle_reply_request(reply_ev)
            if pb_res is None:
                return dict(self.patient_state)
            self._last_playback_result = pb_res

            # Feed real PLAYBACK_RESULT back to C DialogService (handles confirmation proof & retries!)
            after_pb = self.dialog.handle(pb_res)
            next_ctx = next((ev for ev in after_pb if ev.get("event") == "TURN_CONTEXT"), None)
            retry_reply = next((ev for ev in after_pb if ev.get("event") == "REPLY_REQUEST"), None)

            if pb_res["payload"].get("status") != "completed":
                # Handle fail-closed quality_guard_rejected cleanly (bounded retry or safe text fallback)
                while retry_reply is not None:
                    pb_retry, _ = svc.handle_reply_request(retry_reply)
                    if pb_retry is None:
                        break
                    after_pb = self.dialog.handle(pb_retry)
                    pb_res = pb_retry
                    if pb_res["payload"].get("status") == "completed":
                        next_ctx = next((ev for ev in after_pb if ev.get("event") == "TURN_CONTEXT"), None)
                        break
                    retry_reply = next((ev for ev in after_pb if ev.get("event") == "REPLY_REQUEST"), None)

            if pb_res["payload"].get("status") != "completed":
                t_info = pb_res["payload"].get("timing") or {}
                qg = t_info.get("quality_guard") or {}
                self.patient_state.update({
                    "gate_state": "QUALITY_BLOCKED",
                    "needs_clarification": True,
                    "quality_issues": list(qg.get("issues") or [pb_res["payload"].get("error_code", "quality_guard_rejected")]),
                    "reply_text": str(t_info.get("display_text_fallback") or reply_text),
                    "audio_b64": "",
                    "session_closed": self.dialog.is_closed(sid),
                    "playback_control": "blocked",
                })
                return dict(self.patient_state)

            if next_ctx is not None:
                self._current_context = next_ctx
                svc.handle_turn_context(next_ctx)

            closed = self.dialog.is_closed(sid)
            c_state_after = self.dialog.sessions.get(sid)
            q_obj = c_state_after.phase3.question if (c_state_after and c_state_after.phase3) else None
            awaiting_handoff = bool(q_obj is not None and getattr(q_obj, "kind", None) == "handoff")
            self._awaiting_handoff_consent = awaiting_handoff

            if next_ctx is not None:
                d_phase = str((next_ctx.get("payload") or {}).get("dialog_phase") or "collecting")
                exp_slot = (next_ctx.get("payload") or {}).get("expected_slot")
                new_turn = int(next_ctx["turn_id"])
            else:
                d_phase = "closed"
                exp_slot = None
                new_turn = turn_id

            self.patient_state["turn_id"] = new_turn
            self.patient_state["dialog_phase"] = d_phase
            self.patient_state["expected_slot"] = exp_slot
            self.patient_state["awaiting_handoff"] = awaiting_handoff
            self.patient_state["session_closed"] = closed
            self.patient_state["needs_clarification"] = False
            self.patient_state["quality_issues"] = []

            if closed and action == "handoff_authorized":
                self.patient_state["gate_state"] = "CONFIRMED_SHARED"
            elif awaiting_handoff:
                self.patient_state["gate_state"] = "AWAITING_HANDOFF_CONSENT"
            elif d_phase == "confirming":
                self.patient_state["gate_state"] = "WAIT_CONFIRM"
            elif closed:
                self.patient_state["gate_state"] = "SESSION_CLOSED"
            else:
                self.patient_state["gate_state"] = "COLLECTING"

            self.synthesize_patient_turn(
                reply_text,
                key_fields=kf,
                corrected_fields=list(self._corrected_fields),
                action=action,
            )
            return dict(self.patient_state)

    def close(self) -> None:
        """Cleanly release SQLite connections."""
        for obj in (self.handoff_store, self.voice_store):
            try:
                obj.close()
            except Exception:
                pass
        try:
            self.dialog.store.conn.close()
        except Exception:
            pass

    def _ensure_primary_engine(self) -> Any:
        return self._get_engine("matcha_vocos")

    def _get_engine(self, model_key: str) -> Any:
        with self.lock:
            if model_key in self._engines:
                return self._engines[model_key]
            if model_key == "matcha_fp32":
                eng = create_tts_engine("matcha_vocos", num_threads=2, ode_steps=3)
            elif model_key == "matcha_steps2":
                eng = create_tts_engine("matcha_vocos", num_threads=2, ode_steps=2)
            elif model_key == "matcha_static_int8":
                ac = QUANT_MODELS_DIR / "matcha_steps3_static_int8.onnx"
                if ac.is_file():
                    eng = create_tts_engine("matcha_vocos", num_threads=2, acoustic_model_path=ac, quantize_mode="static_int8")
                else:
                    eng = create_tts_engine("matcha_vocos", num_threads=2)
            elif model_key == "matcha_joint_opt":
                ac = QUANT_MODELS_DIR / "matcha_steps3_static_int8.onnx"
                voc = QUANT_MODELS_DIR / "vocos_22khz_static_int8.onnx"
                eng = create_tts_engine(
                    "matcha_vocos",
                    num_threads=2,
                    acoustic_model_path=ac if ac.is_file() else None,
                    vocoder_path=voc if voc.is_file() else None,
                    quantize_mode="static_int8_joint",
                )
            else:
                eng = create_tts_engine(model_key, num_threads=2)
            eng.warmup()
            self._engines[model_key] = eng
            return eng

    def _get_evaluator(self) -> DualASREvaluator:
        with self.lock:
            if self._evaluator is None:
                self._evaluator = DualASREvaluator(threads=2, enable_zipformer=True, enable_sensevoice=True)
            return self._evaluator

    def _get_guard(self) -> SpeechQualityGuard:
        ev = self._get_evaluator()
        with self.lock:
            if self._guard is None:
                self._guard = SpeechQualityGuard(evaluator=ev, sample_rate_tier1=0.25, max_retries=2)
            return self._guard

    def synthesize_patient_turn(
        self,
        text: str,
        *,
        key_fields: Optional[List[Dict[str, str]]] = None,
        corrected_fields: Optional[List[str]] = None,
        action: str = "restate_confirm",
    ) -> Dict[str, Any]:
        """Synthesize current patient prompt with adaptive parameters and per-segment timings."""
        user_p = self.voice_store.get_profile(self.active_profile_id)
        env_p = EnvironmentProfile(env_type="quiet", estimated_snr_db=28.0)
        kf = key_fields if key_fields is not None else [
            {"field": "chief_complaint", "spoken_text": "头疼"},
            {"field": "duration", "spoken_text": "三天"},
            {"field": "current_medication", "spoken_text": "没有吃药"},
        ]
        corr = corrected_fields if corrected_fields is not None else ["duration"]
        sem = SemanticContext(
            reply_type="correction_restate" if corr else action,
            tier=2,
            key_fields=kf,
            corrected_fields=corr,
            has_negation=("没有" in text or "未" in text),
            char_count=len(text),
        )
        plan = self.ctrl.decide(env_p, user_p, sem)
        _, segs = plan_dynamic_segments(text, sem, plan)

        eng = _LazyUiSynth() if self.lazy_models else self._ensure_primary_engine()
        sr = int(getattr(eng, "sample_rate", SAMPLE_RATE))
        chunks: List[np.ndarray] = []
        seg_meta: List[Dict[str, Any]] = []

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            t0 = time.perf_counter()
            for idx, seg in enumerate(segs):
                if any(lbl in corr or lbl == "corrected" for lbl in seg.field_labels):
                    spd = plan.corrected_field_speed
                elif seg.is_key_field:
                    spd = plan.key_field_speed
                else:
                    spd = plan.base_speed
                out_w = td_p / f"seg_{idx}.wav"
                eng.synthesize(
                    seg.text,
                    out_w,
                    mode="tn_psp_ec",
                    action=action,
                    pause_ms=0,
                    short_pause_ms=0,
                    use_cache=False,
                    cacheable=False,
                    clear_speech=False,
                    trim_silence=True,
                    speaking_style="default",
                    override_speed=spd,
                    use_hint_segmentation=False,
                    apply_eq=False,
                )
                _, pcm = wavfile.read(str(out_w))
                w_seg = _normalize_segment(pcm.astype(np.float32) / 32768.0)
                dur_ms = int(round(len(w_seg) / sr * 1000.0)) + int(seg.pause_after_ms)
                chunks.append(w_seg)
                if seg.pause_after_ms > 0 and idx < len(segs) - 1:
                    chunks.append(np.zeros(int(round(seg.pause_after_ms * sr / 1000.0)), dtype=np.float32))
                seg_meta.append(
                    {
                        "text": seg.text,
                        "is_key_field": seg.is_key_field,
                        "field_labels": list(seg.field_labels),
                        "speed": round(spd, 2),
                        "pause_after_ms": int(seg.pause_after_ms),
                        "duration_ms": dur_ms,
                    }
                )
            full_wav = np.concatenate(chunks) if chunks else np.zeros(int(0.1 * sr), dtype=np.float32)
            full_wav = apply_acoustic_enhancement(full_wav, sr=sr, method="adaptive_clear_speech", env=env_p, plan=plan)
            synth_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        self.patient_state["reply_text"] = text
        self.patient_state["segments"] = seg_meta
        self.patient_state["audio_b64"] = _wav_bytes_b64(full_wav, sr)
        self.patient_state["sample_rate"] = sr
        self.patient_state["rate_scale"] = user_p.preferred_rate_scale
        self.patient_state["repeat_count"] = user_p.repeat_count
        self.patient_state["last_plan_reasons"] = plan.decision_reasons
        self.patient_state["last_synth_ms"] = synth_ms
        return self.patient_state

    def handle_patient_action(self, action: str, user_text: str = "") -> Dict[str, Any]:
        """Execute patient UI actions via live C+E pipeline: reset_session, relisten, slow_down, confirm, interrupt, user_utterance."""
        if action == "reset_session":
            return self.start_live_session()

        if action == "slow_down":
            self.voice_store.record_slow_down_request(self.active_profile_id, step=0.08)
            self.patient_state["gate_state"] = "SPEAKING"
            self.patient_state["playback_control"] = "playing"
            return self.synthesize_patient_turn(self.patient_state["reply_text"])

        if action == "relisten":
            self.voice_store.record_relisten(self.active_profile_id)
            self.patient_state["gate_state"] = "SPEAKING"
            self.patient_state["playback_control"] = "playing"
            return self.synthesize_patient_turn(self.patient_state["reply_text"])

        if action == "confirm":
            # Drive real C state machine confirmation & privacy handoff consent instead of local JS mock state
            if self.patient_state.get("gate_state") == "QUALITY_BLOCKED":
                return dict(self.patient_state)
            sid = self.active_session_id
            if sid in self.dialog.sessions and not self.dialog.is_closed(sid):
                c_state = self.dialog.sessions[sid]
                q_obj = c_state.phase3.question if c_state.phase3 else None
                if q_obj is not None and getattr(q_obj, "kind", None) == "handoff":
                    return self._drive_c_turn("我同意把摘要给医生看")
                if (c_state.context.get("payload") or {}).get("dialog_phase") == "confirming":
                    st_after = self._drive_c_turn("对")
                    if user_text == "auto_share" and st_after.get("awaiting_handoff"):
                        return self._drive_c_turn("我同意把摘要给医生看")
                    return st_after
            return dict(self.patient_state)

        if action == "interrupt":
            self.patient_state["gate_state"] = "PAUSED_BY_PATIENT"
            self.patient_state["playback_control"] = "stopped"
            return dict(self.patient_state)

        if action == "user_utterance" and user_text.strip():
            return self._drive_c_turn(user_text.strip())

        return dict(self.patient_state)

    def run_workbench(self, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Run real offline synthesis, noise mixing, dual ASR evaluation, and quality guard."""
        text = str(payload.get("text") or "您刚才确认的主要不适是头疼，持续三天，目前没有吃药。").strip()
        model_key = str(payload.get("model") or "matcha_fp32")
        strategy = str(payload.get("strategy") or "adaptive_clear_speech")
        env_type = str(payload.get("noise_env") or "clean")
        snr_raw = payload.get("snr_db")
        snr_db: Optional[float] = None if (env_type == "clean" or snr_raw in (None, "", "clean")) else float(snr_raw)
        key_speed = float(payload.get("key_speed") or 0.82)
        run_guard = bool(payload.get("run_guard", True))

        eng = self._get_engine(model_key)
        sr = int(getattr(eng, "sample_rate", SAMPLE_RATE))

        with tempfile.TemporaryDirectory() as td:
            out_w = Path(td) / "wb_out.wav"
            t0 = time.perf_counter()
            if strategy == "adaptive_clear_speech":
                res = eng.synthesize(
                    text,
                    out_w,
                    mode="tn_psp_ec",
                    action="restate_confirm",
                    use_cache=False,
                    cacheable=False,
                    clear_speech=True,
                    trim_silence=True,
                    speaking_style="field_protected",
                    override_key_speed=key_speed,
                )
            elif strategy == "fixed_clear_speech":
                res = eng.synthesize(
                    text,
                    out_w,
                    mode="tn_psp_ec",
                    action="restate_confirm",
                    use_cache=False,
                    cacheable=False,
                    clear_speech=True,
                    trim_silence=True,
                    speaking_style="field_protected",
                )
            else:
                res = eng.synthesize(
                    text,
                    out_w,
                    mode="tn_psp_ec",
                    action="restate_confirm",
                    use_cache=False,
                    cacheable=False,
                    clear_speech=False,
                    trim_silence=False,
                    speaking_style="default",
                    use_hint_segmentation=False,
                    apply_eq=False,
                )
            _, pcm = wavfile.read(str(out_w))
            wav_clean = pcm.astype(np.float32) / 32768.0
            if strategy == "adaptive_clear_speech":
                wav_clean = apply_acoustic_enhancement(
                    wav_clean,
                    sr=sr,
                    method="adaptive_clear_speech",
                    env=EnvironmentProfile(env_type=env_type if env_type != "clean" else "quiet", estimated_snr_db=snr_db or 30.0),
                )
            synth_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        if snr_db is not None and env_type != "clean":
            nm = load_noise_manifest(auto_prepare=False) if (PHASE3_OUT_DIR.parent.parent / "data" / "phase3" / "noise_manifest.json").is_file() else None
            wav_test = mix_noise_from_pool(wav_clean, sr, env_type, snr_db, seed=2026, noise_manifest=nm)
        else:
            wav_test = wav_clean

        evaluator = self._get_evaluator()
        ev = evaluator.evaluate_utterance(wav_test, sr, text, use_both=True)
        # Heuristic key terms from text for live workbench display
        wb_targets = [tok for tok in ("头疼", "三天", "没有吃药", "康复科", "张医生", "阿司匹林", "十二天", "两点半") if tok in text]
        hyp_sv = (ev.get("sensevoice") or {}).get("text") or ""
        hyp_zf = (ev.get("zipformer") or {}).get("text") or ""
        rec_sv, _ = compute_field_recall_and_ker(hyp_sv, wb_targets) if wb_targets else (round(1.0 - min(1.0, compute_cer(text, hyp_sv)), 4), 0.0)
        rec_zf, _ = compute_field_recall_and_ker(hyp_zf, wb_targets) if wb_targets else (round(1.0 - min(1.0, compute_cer(text, hyp_zf)), 4), 0.0)
        mean_rec = round((rec_sv + rec_zf) / 2.0, 4)

        guard_info = None
        if run_guard:
            guard = self._get_guard()
            g_rep = guard.check_wav(wav_clean, sr, text, policy="full", action="restate_confirm", target_fields=wb_targets, use_dual_asr=True)
            guard_info = g_rep.to_dict()

        rss_mb = round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 1)
        viz = _compute_viz_arrays(wav_clean, wav_test, sr)

        return {
            "model": model_key,
            "strategy": strategy,
            "noise_env": env_type,
            "snr_db": snr_db,
            "sample_rate": sr,
            "duration_s": round(len(wav_clean) / sr, 3),
            "synth_ms": synth_ms,
            "rtf": round((synth_ms / 1000.0) / max(len(wav_clean) / sr, 1e-6), 4),
            "key_field_recall": mean_rec,
            "dual_cer": ev["dual_cer"],
            "sensevoice_text": hyp_sv,
            "zipformer_text": hyp_zf,
            "process_rss_mb": rss_mb,
            "quality_guard": guard_info,
            "clean_audio_b64": _wav_bytes_b64(wav_clean, sr),
            "test_audio_b64": _wav_bytes_b64(wav_test, sr),
            "viz": viz,
        }

    def get_monitor_snapshot(self) -> Dict[str, Any]:
        """Return live psutil telemetry plus real parsed timeline from JSONL trace."""
        cpu_pct = round(float(psutil.cpu_percent(interval=None)), 1)
        vm = psutil.virtual_memory()
        proc_rss = round(psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0), 1)

        turns: List[Dict[str, Any]] = []
        summary: Dict[str, Any] = {}
        raw_events: List[Dict[str, Any]] = []
        if self.monitor_trace_path.is_file():
            try:
                rep = analyze_trace_file(self.monitor_trace_path)
                summary = rep.get("summary", {})
                turns = rep.get("turns", [])[-16:]
                with self.monitor_trace_path.open("r", encoding="utf-8") as f:
                    for ln in f:
                        if ln.strip():
                            raw_events.append(json.loads(ln))
                raw_events = raw_events[-40:]
            except Exception:
                pass

        return {
            "system": {
                "platform": f"{platform.system()} {platform.machine()}",
                "cpu_percent": cpu_pct,
                "system_mem_percent": round(float(vm.percent), 1),
                "process_rss_mb": proc_rss,
                "buffer_depth": self._playback_buffer_depth,
                "underrun_count": self._underrun_count,
            },
            "modules": [
                {"id": "A", "name": "识别", "status": "ready", "detail": "Zipformer 流式"},
                {"id": "B", "name": "语流", "status": "ready", "detail": "端点 + 情感旁路"},
                {"id": "C", "name": "对话", "status": "ready", "detail": "FAQ + 预问诊"},
                {"id": "D", "name": "声纹", "status": "ready", "detail": "CAM++ + 事件"},
                {"id": "E", "name": "播报", "status": "active", "detail": "Matcha + 自检门控"},
            ],
            "summary": summary,
            "turns": turns,
            "recent_events": raw_events,
        }


def seed_multimodal_demo_data(runtime: MultimodalRuntime) -> None:
    """Seed doctor comparison records and drive a genuine multi-turn live C+E previsit session."""
    st = runtime.handoff_store
    st.save_summary(
        summary_id="sum-p001-demo",
        session_id="sess-p001",
        revision=1,
        fields={
            "chief_complaint": {"value": "头疼", "source": "self_report"},
            "duration": {"value": "两天", "source": "self_report"},
        },
        unconfirmed_fields=["current_medication", "associated_symptoms"],
        shared=False,
    )
    st.save_summary(
        summary_id="sum-p001-demo",
        session_id="sess-p001",
        revision=2,
        fields={
            "chief_complaint": {"value": "头疼", "source": "self_report"},
            "duration": {"value": "三天", "source": "self_report"},
            "current_medication": {"value": "没有吃药", "source": "self_report"},
        },
        unconfirmed_fields=["associated_symptoms"],
        shared=False,
    )
    st.save_summary(
        summary_id="sum-p001-demo",
        session_id="sess-p001",
        revision=3,
        fields={
            "chief_complaint": {"value": "头疼", "source": "self_report"},
            "duration": {"value": "三天", "source": "self_report"},
            "current_medication": {"value": "没有吃药", "source": "self_report"},
            "triggers": {"value": "受凉后起病", "source": "confirmed_history"},
        },
        unconfirmed_fields=["associated_symptoms"],
        shared=True,
        confirmed_reply_id="r3-1",
        confirmed_turn_id=3,
        spoken_confirm_text="您说的是头疼，已经持续三天，目前没有吃药，对吗？",
    )
    st.save_summary(
        summary_id="sum-p002-pending",
        session_id="sess-p002",
        revision=1,
        fields={
            "chief_complaint": {"value": "右膝关节疼痛", "source": "self_report"},
            "duration": {"value": "五天", "source": "self_report"},
        },
        unconfirmed_fields=["current_medication"],
        shared=False,
    )
    # Initialize genuine live C+E previsit session at the confirmation step (with real revision correction!)
    runtime.start_live_session(
        session_id="sess-live-demo",
        seed_turns=["头疼", "两天", "没有吃药", "不对，不是两天，是三天"],
    )


_SHARED_CSS = """
  :root {
    --bg: #f3f6fa; --card: #ffffff; --ink: #132230; --muted: #5b6d7f;
    --line: #dce4ed; --blue: #1659c7; --blue-soft: #eaf2ff;
    --green: #0f7645; --green-soft: #e7f7ee;
    --amber: #995400; --amber-soft: #fff4e4;
    --red: #a61b1b; --red-soft: #fdecec;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--ink); line-height: 1.5;
  }
  .topbar {
    background: #fff; border-bottom: 1px solid var(--line); padding: 12px 24px;
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 12px;
  }
  .brand { font-size: 18px; font-weight: 700; color: var(--ink); display: flex; align-items: center; gap: 8px; }
  .nav { display: flex; gap: 8px; flex-wrap: wrap; }
  .nav a {
    text-decoration: none; padding: 7px 14px; border-radius: 8px; font-size: 14px; font-weight: 600;
    color: var(--muted); background: #f5f8fc; border: 1px solid var(--line);
  }
  .nav a.active { background: var(--blue); color: #fff; border-color: var(--blue); }
  .wrap { max-width: 1120px; margin: 20px auto; padding: 0 20px 32px; }
  .card {
    background: var(--card); border: 1px solid var(--line); border-radius: 14px;
    padding: 20px; box-shadow: 0 2px 12px rgba(15,35,60,0.04); margin-bottom: 16px;
  }
  .badge { display: inline-block; padding: 4px 12px; border-radius: 999px; font-size: 13px; font-weight: 700; }
  .badge.ok { background: var(--green-soft); color: var(--green); }
  .badge.warn { background: var(--amber-soft); color: var(--amber); }
  .badge.err { background: var(--red-soft); color: var(--red); }
  .badge.blue { background: var(--blue-soft); color: var(--blue); }
  button { cursor: pointer; border-radius: 10px; border: 1px solid var(--line); font-weight: 700; font-family: inherit; }
"""


def _render_nav(active: str) -> str:
    links = [
        ("/patient", "患者交互端"),
        ("/doctor", "医生端工作台"),
        ("/monitor", "整机性能监控"),
        ("/workbench", "TTS 实验工作台"),
    ]
    nav_html = "".join(
        f'<a href="{href}" class="{"active" if href == active else ""}">{label}</a>'
        for href, label in links
    )
    return f"""
    <div class="topbar">
      <div class="brand">离线适老医疗语音交互系统 · E 模块多模态平台</div>
      <div class="nav">{nav_html}</div>
    </div>
    """


def _build_patient_html() -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>复诊语音助手 · 适老化患者交互端</title>
<style>{_SHARED_CSS}
  .elder-hero {{ text-align: center; padding: 28px 20px; background: linear-gradient(180deg, #ffffff 0%, #f7faff 100%); }}
  .wave-circle {{ width: 76px; height: 76px; margin: 0 auto 12px; border-radius: 50%; background: var(--blue-soft);
    display: flex; align-items: center; justify-content: center; font-size: 30px; color: var(--blue); }}
  .status-title {{ font-size: 24px; font-weight: 800; color: var(--blue); margin-bottom: 14px; }}
  .subtitle-box {{ font-size: 28px; font-weight: 700; line-height: 1.65; margin: 14px auto; max-width: 820px; }}
  .seg {{ padding: 4px 6px; border-radius: 8px; transition: all 0.2s; color: #536475; }}
  .seg.key {{ color: #0e4da4; background: #eef4ff; }}
  .seg.active {{ background: #1659c7; color: #fff; box-shadow: 0 2px 10px rgba(22,89,199,0.28); }}
  .cards-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 14px; margin-bottom: 16px; }}
  .slot-card {{ background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 16px 18px; }}
  .slot-card.corrected {{ border-color: #9dc2ff; background: #f6faff; }}
  .slot-lbl {{ font-size: 15px; color: var(--muted); font-weight: 600; margin-bottom: 6px; }}
  .slot-val {{ font-size: 28px; font-weight: 800; color: var(--ink); }}
  .slot-card.corrected .slot-val {{ color: var(--blue); }}
  .btn-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 14px; }}
  .big-btn {{ padding: 20px 14px; font-size: 21px; border-radius: 14px; border: none; }}
  .btn-repeat {{ background: var(--blue-soft); color: var(--blue); }}
  .btn-slow {{ background: #fff; color: var(--ink); border: 2px solid var(--line); }}
  .btn-confirm {{ background: var(--green-soft); color: var(--green); }}
  .ctrl-bar {{ display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between; }}
  .ctrl-bar input {{ flex: 1; min-width: 260px; padding: 11px 14px; font-size: 16px; border: 1px solid var(--line); border-radius: 10px; }}
  .small-btn {{ padding: 10px 16px; font-size: 14px; background: #fff; }}
  .small-btn.primary {{ background: var(--blue); color: #fff; border-color: var(--blue); }}
  .small-btn.danger {{ color: var(--red); border-color: #e4b5b5; }}
</style></head>
<body>
  {_render_nav('/patient')}
  <div class="wrap">
    <div class="card" style="display:flex;justify-content:space-between;align-items:center;padding:14px 20px;">
      <div>
        <strong style="font-size:19px;">复诊语音助手</strong>
        <span id="turnLine" style="margin-left:10px;color:var(--muted);font-size:15px;">离线预问诊 · 第 3 轮</span>
      </div>
      <div>
        <span class="badge ok">离线运行</span>
        <span class="badge blue" id="rateBadge" style="margin-left:6px;">语速 1.00×</span>
      </div>
    </div>

    <div class="card elder-hero">
      <div class="wave-circle" id="waveIcon">)))</div>
      <div class="status-title" id="statusTitle">正在为您播报</div>
      <div class="subtitle-box" id="subtitleBox"></div>
      <audio id="player" controls style="width:100%;max-width:540px;margin-top:10px;"></audio>
    </div>

    <div class="cards-grid" id="cardsGrid"></div>

    <div class="btn-row">
      <button class="big-btn btn-repeat" onclick="doAction('relisten')">↻ 再听一遍</button>
      <button class="big-btn btn-slow" onclick="doAction('slow_down')">◔ 说慢一点</button>
      <button class="big-btn btn-confirm" id="confirmBtn" onclick="doAction('confirm')">✓ 确认无误</button>
    </div>

    <div class="card ctrl-bar">
      <input id="uttInput" type="text" placeholder="真实 C+E 对话输入，例如：我头疼 / 不是两天是三天 / 我同意把摘要给医生看" />
      <button class="small-btn primary" onclick="sendUtterance()">发送语音回合</button>
      <button class="small-btn" onclick="doAction('reset_session')">↺ 新建真实会话</button>
      <button class="small-btn danger" onclick="doAction('interrupt')">■ 停止播报</button>
      <button class="small-btn" onclick="playSynced()">▶ 分段同步试听</button>
    </div>
  </div>

<script>
  let curState = null;
  let syncTimers = [];

  function clearSync() {{
    syncTimers.forEach(t => clearTimeout(t));
    syncTimers = [];
  }}

  function renderState(st) {{
    curState = st;
    document.getElementById("turnLine").textContent = `C+E 真实闭环 · 会话 ${{st.session_id || ''}} · 第 ${{st.turn_id}} 轮`;
    document.getElementById("rateBadge").textContent = `语速 ${{Number(st.rate_scale || 1.0).toFixed(2)}}× | 重听 ${{st.repeat_count || 0}} 次`;
    const mapTitle = {{
      "IDLE": "等待患者语音输入",
      "COLLECTING": "C 对话槽位采集中",
      "WAIT_CONFIRM": "待您核对记录无误",
      "AWAITING_HANDOFF_CONSENT": "请确认是否授权医生查看",
      "SPEAKING": "正在为您播报",
      "CONFIRMED_SHARED": "已确认并经 C+E 授权同步至医生端",
      "SESSION_CLOSED": "本轮预问诊已安全结束",
      "QUALITY_BLOCKED": "质量门控拦截：语音核验未通过，请以文字核对",
      "PAUSED_BY_PATIENT": "已暂停当前播报"
    }};
    const titleEl = document.getElementById("statusTitle");
    titleEl.textContent = mapTitle[st.gate_state] || st.gate_state;
    titleEl.style.color = st.gate_state === "QUALITY_BLOCKED" ? "var(--red)" : "var(--blue)";
    const cBtn = document.getElementById("confirmBtn");
    if (st.awaiting_handoff) {{
      cBtn.textContent = "✓ 同意授权医生查看";
    }} else if (st.gate_state === "CONFIRMED_SHARED") {{
      cBtn.textContent = "✓ 已授权交接";
    }} else {{
      cBtn.textContent = "✓ 确认信息无误";
    }}

    const sub = document.getElementById("subtitleBox");
    sub.innerHTML = "";
    (st.segments || []).forEach((s, idx) => {{
      const sp = document.createElement("span");
      sp.className = "seg" + (s.is_key_field ? " key" : "");
      sp.id = "seg_" + idx;
      sp.textContent = s.text;
      sub.appendChild(sp);
    }});

    const cg = document.getElementById("cardsGrid");
    cg.innerHTML = "";
    (st.cards || []).forEach(c => {{
      const div = document.createElement("div");
      div.className = "slot-card" + (c.corrected ? " corrected" : "");
      const subTag = c.corrected ? " · 已更正" : "";
      div.innerHTML = `<div class="slot-lbl">${{c.label}}${{subTag}}</div><div class="slot-val">${{c.value}}</div>`;
      cg.appendChild(div);
    }});

    if (st.audio_b64) {{
      const aud = document.getElementById("player");
      aud.src = "data:audio/wav;base64," + st.audio_b64;
    }}
  }}

  function playSynced() {{
    if (!curState) return;
    clearSync();
    const aud = document.getElementById("player");
    if (curState.audio_b64) {{
      aud.currentTime = 0;
      aud.play().catch(() => {{}});
    }}
    let elapsed = 0;
    const segs = curState.segments || [];
    segs.forEach((s, idx) => {{
      syncTimers.push(setTimeout(() => {{
        segs.forEach((_, j) => {{
          const el = document.getElementById("seg_" + j);
          if (el) el.classList.toggle("active", j === idx);
        }});
      }}, elapsed));
      elapsed += Number(s.duration_ms || 800);
    }});
    syncTimers.push(setTimeout(() => {{
      segs.forEach((_, j) => {{
        const el = document.getElementById("seg_" + j);
        if (el) el.classList.remove("active");
      }});
    }}, elapsed));
  }}

  async function loadInitial() {{
    const r = await fetch("/api/patient/state");
    const st = await r.json();
    renderState(st);
  }}

  async function doAction(action) {{
    clearSync();
    const aud = document.getElementById("player");
    if (action === "interrupt") {{ aud.pause(); }}
    const r = await fetch("/api/patient/action", {{
      method: "POST",
      headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{action}})
    }});
    const st = await r.json();
    renderState(st);
    if (action === "relisten" || action === "slow_down") playSynced();
  }}

  async function sendUtterance() {{
    const txt = document.getElementById("uttInput").value.trim();
    if (!txt) return;
    const r = await fetch("/api/patient/action", {{
      method: "POST",
      headers: {{"Content-Type": "application/json"}},
      body: JSON.stringify({{action: "user_utterance", text: txt}})
    }});
    const st = await r.json();
    renderState(st);
    playSynced();
  }}

  loadInitial();
</script>
</body></html>"""


def _build_doctor_html() -> str:
    labels_json = json.dumps(HANDOFF_FIELD_LABELS, ensure_ascii=False)
    keys_json = json.dumps(list(HANDOFF_FIELD_KEYS), ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>医生端预问诊工作台 · 只读授权视图</title>
<style>{_SHARED_CSS}
  .kpi-row {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin-bottom: 16px; }}
  .kpi {{ background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 16px; }}
  .kpi-lbl {{ font-size: 13px; color: var(--muted); font-weight: 600; }}
  .kpi-val {{ font-size: 26px; font-weight: 800; margin-top: 4px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1.2fr 1fr; gap: 16px; }}
  table {{ width: 100%; border-collapse: collapse; }}
  th, td {{ text-align: left; padding: 11px 10px; border-bottom: 1px solid var(--line); font-size: 15px; }}
  th {{ color: var(--muted); width: 120px; }}
  .src-pill {{ font-size: 12px; padding: 2px 9px; border-radius: 999px; background: #eef3fb; color: var(--blue); font-weight: 600; }}
  .src-pill.corr {{ background: var(--amber-soft); color: var(--amber); }}
  .timeline-item {{ border-left: 3px solid var(--blue); padding: 4px 0 12px 14px; margin-left: 8px; position: relative; }}
  .timeline-item::before {{ content: ""; width: 10px; height: 10px; border-radius: 50%; background: var(--blue); position: absolute; left: -6.5px; top: 8px; }}
  select, button.act {{ padding: 8px 13px; font-size: 14px; background: #fff; border: 1px solid var(--line); border-radius: 8px; }}
  button.act.primary {{ background: var(--blue); color: #fff; border-color: var(--blue); }}
  button.act.danger {{ color: var(--red); border-color: #e4b5b5; }}
</style></head>
<body>
  {_render_nav('/doctor')}
  <div class="wrap">
    <div class="card" style="display:flex;flex-wrap:wrap;justify-content:space-between;align-items:center;gap:12px;">
      <div>
        <div style="font-size:20px;font-weight:800;">医生端预问诊工作台</div>
        <div style="font-size:13px;color:var(--muted);">仅展示经患者明确授权交接的结构化版本；B/D 原始情感与声纹分值严格隔离</div>
      </div>
      <div style="display:flex;gap:8px;align-items:center;">
        <select id="sumSelect"></select>
        <button class="act primary" onclick="refreshDoc()">刷新</button>
        <button class="act danger" onclick="revokeCurrent()">撤销/清屏</button>
        <span class="badge ok" id="authBadge">加载中</span>
      </div>
    </div>

    <div class="kpi-row">
      <div class="kpi"><div class="kpi-lbl">已确认字段</div><div class="kpi-val" style="color:var(--green);" id="kpiConfirmed">-</div></div>
      <div class="kpi"><div class="kpi-lbl">记录条数 / 变更</div><div class="kpi-val" id="kpiChanges">-</div></div>
      <div class="kpi"><div class="kpi-lbl">摘要版本</div><div class="kpi-val" id="kpiRev">-</div></div>
    </div>

    <div class="grid-2">
      <div class="card">
        <div style="font-size:17px;font-weight:700;margin-bottom:10px;">本次预问诊摘要</div>
        <div id="summaryBody">加载中...</div>
      </div>
      <div class="card">
        <div style="font-size:17px;font-weight:700;margin-bottom:10px;">经授权的字段变更记录</div>
        <div id="historyBody">加载中...</div>
      </div>
    </div>
  </div>
<script>
  const FIELD_KEYS = {keys_json};
  const FIELD_LABELS = {labels_json};
  let selectedId = "";

  async function refreshDoc() {{
    const listR = await fetch("/api/handoffs").then(r => r.json());
    const sel = document.getElementById("sumSelect");
    const prev = selectedId;
    sel.innerHTML = '<option value="">-- 最新已授权记录 --</option>';
    (listR.handoffs || []).forEach(h => {{
      const opt = document.createElement("option");
      opt.value = h.summary_id;
      opt.textContent = `${{h.summary_id}} (v${{h.revision}} · ${{h.status === "shared" ? "已授权" : "未授权"}})`;
      if (h.summary_id === prev) opt.selected = true;
      sel.appendChild(opt);
    }});

    const url = selectedId ? `/api/handoff/${{encodeURIComponent(selectedId)}}` : "/api/latest";
    const data = await fetch(url).then(r => r.json());
    const badge = document.getElementById("authBadge");
    if (data.status === "shared") {{
      badge.className = "badge ok"; badge.textContent = "已授权";
      const flds = data.fields || {{}};
      const keysPresent = FIELD_KEYS.filter(k => flds[k]);
      const unconf = data.unconfirmed_fields || [];
      document.getElementById("kpiConfirmed").textContent = `${{keysPresent.length}}/${{keysPresent.length + unconf.length}}`;
      document.getElementById("kpiRev").textContent = `V${{data.revision}}`;

      const histR = await fetch(`/api/handoff_history/${{encodeURIComponent(data.summary_id)}}`).then(r => r.json());
      const hist = histR.history || [];
      const correctedKeys = new Set();
      hist.forEach(h => (h.changes || []).forEach(ch => {{ if (ch.action === "corrected") correctedKeys.add(ch.field); }}));
      document.getElementById("kpiChanges").textContent = String(hist.length);

      let html = "<table><tbody>";
      FIELD_KEYS.forEach(k => {{
        if (flds[k]) {{
          const isCorr = correctedKeys.has(k);
          const srcMap = {{"confirmed_history": "已确认既往史", "confirmed_acoustic": "本人核实的声音"}};
          const tag = isCorr ? "患者更正" : (srcMap[flds[k].source] || "患者自述");
          html += `<tr><th>${{FIELD_LABELS[k] || k}}</th><td><strong>${{flds[k].value}}</strong></td><td style="text-align:right;"><span class="src-pill ${{isCorr ? 'corr' : ''}}">${{tag}}</span></td></tr>`;
        }}
      }});
      if (unconf.length > 0) {{
        html += `<tr><th>待核实</th><td>${{unconf.map(k => FIELD_LABELS[k] || k).join("、")}}</td><td style="text-align:right;"><span class="src-pill" style="background:#f1f4f8;color:#667;">未确认</span></td></tr>`;
      }}
      html += "</tbody></table>";
      document.getElementById("summaryBody").innerHTML = html;

      let hHtml = "";
      hist.forEach(item => {{
        const desc = (item.changes || []).map(c => c.old_value ? `${{c.label}}: ${{c.old_value}} → ${{c.new_value}}` : `${{c.label}}: ${{c.new_value}}`).join("；");
        hHtml += `<div class="timeline-item"><div style="font-size:13px;color:var(--muted);">V${{item.revision}} · ${{item.event_type}}</div><div style="font-weight:600;">${{desc || "版本授权确认"}}</div></div>`;
      }});
      document.getElementById("historyBody").innerHTML = hHtml || '<div style="color:var(--muted);">暂无变更轨迹</div>';
    }} else {{
      badge.className = "badge warn"; badge.textContent = data.status === "not_shared" ? "未授权" : "无记录";
      document.getElementById("kpiConfirmed").textContent = "-";
      document.getElementById("kpiRev").textContent = "-";
      document.getElementById("kpiChanges").textContent = "-";
      document.getElementById("summaryBody").innerHTML = '<div style="padding:24px;color:var(--muted);text-align:center;">患者尚未授权或已撤销交接，摘要内容已安全隔离隐藏。</div>';
      document.getElementById("historyBody").innerHTML = '<div style="padding:24px;color:var(--muted);text-align:center;">授权历史已隐藏</div>';
    }}
  }}

  async function revokeCurrent() {{
    const target = selectedId || (await fetch("/api/latest").then(r => r.json())).summary_id;
    if (target) {{
      await fetch(`/api/handoff_revoke/${{encodeURIComponent(target)}}`, {{method: "POST"}});
    }}
    refreshDoc();
  }}

  document.getElementById("sumSelect").addEventListener("change", (ev) => {{ selectedId = ev.target.value; refreshDoc(); }});
  refreshDoc();
</script>
</body></html>"""


def _build_monitor_html() -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>端侧语音系统实时运行与性能监控端</title>
<style>{_SHARED_CSS}
  .mod-grid {{ display: grid; grid-template-columns: repeat(5, 1fr); gap: 12px; margin-bottom: 16px; }}
  .mod-card {{ background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 14px; text-align: center; }}
  .mod-id {{ font-size: 20px; font-weight: 800; color: var(--ink); }}
  .mod-card.active .mod-id {{ color: var(--blue); }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; background: #19a95b; display: inline-block; margin-top: 6px; }}
  .gauge-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
  .gauge-card {{ background: #fff; border: 1px solid var(--line); border-radius: 12px; padding: 16px; text-align: center; }}
  .gauge-val {{ font-size: 26px; font-weight: 800; color: var(--blue); margin-top: 6px; }}
  canvas {{ width: 100%; height: 240px; display: block; }}
  .ev-log {{ max-height: 180px; overflow-y: auto; font-family: monospace; font-size: 12px; background: #f8fafd; padding: 10px; border-radius: 8px; border: 1px solid var(--line); }}
</style></head>
<body>
  {_render_nav('/monitor')}
  <div class="wrap">
    <div class="card" style="display:flex;justify-content:space-between;align-items:center;padding:14px 20px;">
      <div><strong>端侧五模块实时运行监控</strong> <span id="platLbl" style="color:var(--muted);font-size:13px;margin-left:8px;"></span></div>
      <div>
        <span class="badge ok">运行中</span>
        <button onclick="loadMonitor()" style="margin-left:10px;padding:6px 12px;background:#fff;">刷新遥测</button>
      </div>
    </div>

    <div class="mod-grid" id="modGrid"></div>

    <div class="card">
      <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:8px;">
        <strong>实时交互事件时间轴（最近轮次合成 / 核验 / 播报门控耗时）</strong>
        <span id="summaryLbl" style="font-size:13px;color:var(--muted);"></span>
      </div>
      <canvas id="ganttCanvas" width="1020" height="240"></canvas>
    </div>

    <div class="gauge-grid" style="margin-bottom:16px;">
      <div class="gauge-card"><div style="color:var(--muted);font-size:13px;">CPU 占用</div><div class="gauge-val" id="gCpu">-</div></div>
      <div class="gauge-card"><div style="color:var(--muted);font-size:13px;">本机进程内存 RSS</div><div class="gauge-val" id="gRam">-</div></div>
      <div class="gauge-card"><div style="color:var(--muted);font-size:13px;">播报欠载 / 缓冲</div><div class="gauge-val" id="gBuf">-</div></div>
    </div>

    <div class="card">
      <strong style="display:block;margin-bottom:8px;">JSONL 协议事件与质量自检流水</strong>
      <div class="ev-log" id="evLog">加载中...</div>
    </div>
  </div>
<script>
  function drawTimeline(turns) {{
    const cv = document.getElementById("ganttCanvas");
    const ctx = cv.getContext("2d");
    ctx.clearRect(0, 0, cv.width, cv.height);
    if (!turns || turns.length === 0) {{
      ctx.fillStyle = "#667"; ctx.font = "14px sans-serif";
      ctx.fillText("暂无交互轨迹日志，请先运行系统实验或患者端交互", 24, 40);
      return;
    }}
    const show = turns.slice(-6);
    const leftPad = 120, rightPad = 24, rowH = 34;
    const maxMs = Math.max(1200, ...show.map(t => (t.tts_total_ms || 300) + (t.playback_wall_ms || 900) + 400));
    const scale = (cv.width - leftPad - rightPad) / maxMs;

    show.forEach((t, i) => {{
      const y = 18 + i * rowH;
      ctx.fillStyle = "#2b3d4f"; ctx.font = "12px sans-serif";
      ctx.fillText(`Turn #${{t.turn_id}} (${{t.session_id}})`, 8, y + 16);
      ctx.strokeStyle = "#e3ebf3"; ctx.beginPath(); ctx.moveTo(leftPad, y + 12); ctx.lineTo(cv.width - rightPad, y + 12); ctx.stroke();

      let x = leftPad;
      const wSynth = Math.max(14, (t.tts_total_ms || 200) * scale);
      ctx.fillStyle = "#2161d8"; ctx.fillRect(x, y + 4, wSynth, 16);
      x += wSynth + 4;
      const wPlay = Math.max(24, ((t.audio_duration_s || 1.5) * 1000) * scale * 0.45);
      ctx.fillStyle = "#109468"; ctx.fillRect(x, y + 4, wPlay, 16);
      ctx.fillStyle = "#4b5e70"; ctx.font = "11px sans-serif";
      ctx.fillText(`TTS=${{t.tts_total_ms || 0}}ms  RTF=${{t.rtf || '-'}}`, x + wPlay + 8, y + 16);
    }});
    ctx.fillStyle = "#2161d8"; ctx.fillRect(leftPad, cv.height - 18, 12, 10);
    ctx.fillStyle = "#334"; ctx.fillText("语音合成与质量核验", leftPad + 18, cv.height - 9);
    ctx.fillStyle = "#109468"; ctx.fillRect(leftPad + 160, cv.height - 18, 12, 10);
    ctx.fillStyle = "#334"; ctx.fillText("半双工播报门控", leftPad + 178, cv.height - 9);
  }}

  async function loadMonitor() {{
    const d = await fetch("/api/monitor/snapshot").then(r => r.json());
    document.getElementById("platLbl").textContent = d.system.platform;
    document.getElementById("gCpu").textContent = d.system.cpu_percent + "%";
    document.getElementById("gRam").textContent = d.system.process_rss_mb + " MB";
    document.getElementById("gBuf").textContent = `${{d.system.underrun_count}} 欠载`;

    const mg = document.getElementById("modGrid");
    mg.innerHTML = (d.modules || []).map(m =>
      `<div class="mod-card ${{m.status === 'active' ? 'active' : ''}}"><div class="mod-id">${{m.id}}</div><div style="font-weight:700;margin-top:2px;">${{m.name}}</div><div style="font-size:12px;color:var(--muted);">${{m.detail}}</div><div class="dot"></div></div>`
    ).join("");

    const sm = d.summary || {{}};
    document.getElementById("summaryLbl").textContent = sm.tts_total_ms_median ? `TTS P50=${{sm.tts_total_ms_median}}ms · P90=${{sm.tts_total_ms_p90}}ms · RTF=${{sm.uncached_rtf_median}}` : "";
    drawTimeline(d.turns || []);

    const logs = (d.recent_events || []).slice().reverse().map(e => JSON.stringify(e)).join("\\n");
    document.getElementById("evLog").textContent = logs || "暂无事件日志";
  }}
  loadMonitor();
  setInterval(loadMonitor, 3500);
</script>
</body></html>"""


def _build_workbench_html() -> str:
    return f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="utf-8" /><meta name="viewport" content="width=device-width, initial-scale=1" />
<title>离线 TTS 实时实验与客观评测工作台</title>
<style>{_SHARED_CSS}
  textarea {{ width: 100%; padding: 12px; font-size: 16px; border: 1px solid var(--line); border-radius: 10px; font-family: inherit; }}
  .form-grid {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; margin: 14px 0; }}
  label {{ font-size: 13px; color: var(--muted); font-weight: 700; display: block; margin-bottom: 6px; }}
  select {{ width: 100%; padding: 10px 12px; font-size: 15px; border: 1px solid var(--line); border-radius: 10px; background: #fff; }}
  .kpi-row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin: 14px 0; }}
  .kpi-box {{ background: #f8fafd; border: 1px solid var(--line); border-radius: 10px; padding: 12px 14px; }}
  .kpi-val {{ font-size: 22px; font-weight: 800; color: var(--ink); margin-top: 4px; }}
  .btn-run {{ width: 100%; padding: 12px; font-size: 16px; background: var(--blue); color: #fff; border: none; }}
  .btn-copy {{ width: 100%; padding: 10px; font-size: 14px; background: #fff; margin-top: 8px; }}
  .viz-grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; margin-top: 14px; }}
  canvas {{ width: 100%; height: 180px; border: 1px solid var(--line); border-radius: 10px; background: #fff; }}
</style></head>
<body>
  {_render_nav('/workbench')}
  <div class="wrap">
    <div class="card">
      <div style="font-size:20px;font-weight:800;margin-bottom:4px;">离线 TTS 实时实验与多维度评测工作台</div>
      <div style="font-size:13px;color:var(--muted);margin-bottom:12px;">连接本地真实离线 TTS 后端、量化权重、DEMAND/MUSAN 噪声池、双 ASR 评测与 TTS-ASR 质量闭环自检</div>

      <textarea id="wbText" rows="2">您刚才确认的主要不适是头疼，持续三天，目前没有吃药。</textarea>
      <div class="form-grid">
        <div>
          <label>合成模型与量化版本</label>
          <select id="wbModel">
            <option value="matcha_fp32">Matcha + Vocos (FP32, 22kHz)</option>
            <option value="matcha_static_int8">Matcha Static-INT8 + Vocos (3.19× 压缩)</option>
            <option value="matcha_joint_opt">Matcha Static-INT8 + Vocos Static-INT8</option>
            <option value="matcha_steps2">Matcha 2-Step ODE + Vocos</option>
            <option value="piper_zh_xiaoya">Piper XiaoYa (FP32, 22kHz)</option>
            <option value="piper_zh_xiaoya_int8">Piper XiaoYa (INT8, 22kHz)</option>
            <option value="vits_zh_fanchen">VITS-ZH Fanchen (16kHz)</option>
            <option value="vits_aishell3">VITS-AISHELL3 (8kHz)</option>
            <option value="melotts_zh_en_int8">MeloTTS (INT8, 44.1kHz)</option>
          </select>
        </div>
        <div>
          <label>适老播报策略</label>
          <select id="wbStrategy">
            <option value="adaptive_clear_speech">自适应清晰语 (Adaptive Clear Speech)</option>
            <option value="fixed_clear_speech">固定清晰语 (第二阶段基线)</option>
            <option value="default">默认播报 (Default)</option>
          </select>
        </div>
        <div>
          <label>真实背景噪声环境</label>
          <select id="wbNoise">
            <option value="clean">安静环境 (Clean)</option>
            <option value="multi_talker">多人交谈背景 (DEMAND/MUSAN)</option>
            <option value="public_indoor">公共室内大厅 (DEMAND/MUSAN)</option>
            <option value="device_lowfreq">设备低频干扰 (DEMAND)</option>
            <option value="elderly_channel">模拟老年听力衰减信道</option>
          </select>
        </div>
        <div>
          <label>信噪比 (SNR)</label>
          <select id="wbSnr">
            <option value="10">10 dB</option>
            <option value="20">20 dB</option>
            <option value="5">5 dB</option>
            <option value="0">0 dB</option>
          </select>
        </div>
      </div>

      <div style="margin:10px 0 14px;">
        <div style="display:flex;justify-content:space-between;font-size:14px;font-weight:700;">
          <span>关键字段语速</span><span id="spdVal">0.82×</span>
        </div>
        <input id="wbSpeed" type="range" min="0.60" max="1.20" step="0.02" value="0.82" style="width:100%;"
               oninput="document.getElementById('spdVal').textContent=Number(this.value).toFixed(2)+'×'" />
      </div>

      <button class="btn-run" id="runBtn" onclick="runExperiment()">执行真实离线合成与双 ASR 评测</button>
      <button class="btn-copy" onclick="copyConfig()">复制当前实验配置 JSON</button>

      <div class="kpi-row">
        <div class="kpi-box"><div style="font-size:12px;color:var(--muted);">实时率 RTF</div><div class="kpi-val" id="kRtf">—</div></div>
        <div class="kpi-box"><div style="font-size:12px;color:var(--muted);">关键字段召回</div><div class="kpi-val" id="kRec">—</div></div>
        <div class="kpi-box"><div style="font-size:12px;color:var(--muted);">双 ASR CER / 核验</div><div class="kpi-val" id="kCer">—</div></div>
        <div class="kpi-box"><div style="font-size:12px;color:var(--muted);">进程 RSS 内存</div><div class="kpi-val" id="kMem">—</div></div>
      </div>

      <div id="asrDetail" style="font-size:13px;color:var(--muted);margin-bottom:10px;"></div>
      <div style="display:grid;grid-template-columns:1fr 1fr;gap:12px;">
        <div><label>增强后干净音频试听</label><audio id="audClean" controls style="width:100%;"></audio></div>
        <div><label>加噪信道音频试听</label><audio id="audTest" controls style="width:100%;"></audio></div>
      </div>

      <div class="viz-grid">
        <div><label>时域振幅包络对比 (蓝=干净 / 橙=测试信道)</label><canvas id="cvWave" width="500" height="180"></canvas></div>
        <div><label>Welch 功率谱密度对比 (100–7500 Hz, dB)</label><canvas id="cvPsd" width="500" height="180"></canvas></div>
      </div>
    </div>
  </div>
<script>
  function drawViz(viz) {{
    const cw = document.getElementById("cvWave"), cx = cw.getContext("2d");
    cx.clearRect(0, 0, cw.width, cw.height);
    const plotArr = (arr, color) => {{
      cx.strokeStyle = color; cx.lineWidth = 1.6; cx.beginPath();
      arr.forEach((v, i) => {{
        const x = (i / Math.max(1, arr.length - 1)) * cw.width;
        const y = cw.height - 15 - Math.min(1.0, v) * (cw.height - 30);
        if (i === 0) cx.moveTo(x, y); else cx.lineTo(x, y);
      }});
      cx.stroke();
    }};
    plotArr(viz.waveform_proc || [], "#d97706");
    plotArr(viz.waveform_raw || [], "#1659c7");

    const cp = document.getElementById("cvPsd"), px = cp.getContext("2d");
    px.clearRect(0, 0, cp.width, cp.height);
    const freqs = viz.freqs_hz || [];
    const mapY = db => cp.height - 15 - (Math.max(-90, Math.min(-10, db)) + 90) / 80 * (cp.height - 30);
    const plotPsd = (arr, color) => {{
      px.strokeStyle = color; px.lineWidth = 1.6; px.beginPath();
      arr.forEach((db, i) => {{
        const x = (i / Math.max(1, freqs.length - 1)) * cp.width;
        const y = mapY(db);
        if (i === 0) px.moveTo(x, y); else px.lineTo(x, y);
      }});
      px.stroke();
    }};
    plotPsd(viz.psd_proc_db || [], "#d97706");
    plotPsd(viz.psd_raw_db || [], "#1659c7");
  }}

  async function runExperiment() {{
    const btn = document.getElementById("runBtn");
    btn.disabled = true; btn.textContent = "正在运行离线推理与双 ASR 核验...";
    try {{
      const payload = {{
        text: document.getElementById("wbText").value,
        model: document.getElementById("wbModel").value,
        strategy: document.getElementById("wbStrategy").value,
        noise_env: document.getElementById("wbNoise").value,
        snr_db: document.getElementById("wbSnr").value,
        key_speed: Number(document.getElementById("wbSpeed").value),
        run_guard: true,
      }};
      const d = await fetch("/api/workbench/run", {{
        method: "POST", headers: {{"Content-Type": "application/json"}}, body: JSON.stringify(payload)
      }}).then(r => r.json());
      document.getElementById("kRtf").textContent = `${{d.rtf}} (${{d.synth_ms}}ms)`;
      document.getElementById("kRec").textContent = `${{(d.key_field_recall * 100).toFixed(1)}}%`;
      const gOk = d.quality_guard ? (d.quality_guard.passed ? "核验通过" : "标疑") : "-";
      document.getElementById("kCer").textContent = `${{d.dual_cer}} · ${{gOk}}`;
      document.getElementById("kMem").textContent = `${{d.process_rss_mb}} MB`;
      document.getElementById("asrDetail").textContent = `SenseVoice: "${{d.sensevoice_text}}" | Zipformer: "${{d.zipformer_text}}"`;
      document.getElementById("audClean").src = "data:audio/wav;base64," + d.clean_audio_b64;
      document.getElementById("audTest").src = "data:audio/wav;base64," + d.test_audio_b64;
      if (d.viz) drawViz(d.viz);
    }} finally {{
      btn.disabled = false; btn.textContent = "执行真实离线合成与双 ASR 评测";
    }}
  }}

  function copyConfig() {{
    const cfg = {{
      text: document.getElementById("wbText").value,
      model: document.getElementById("wbModel").value,
      strategy: document.getElementById("wbStrategy").value,
      noise_env: document.getElementById("wbNoise").value,
      snr_db: Number(document.getElementById("wbSnr").value),
      key_speed: Number(document.getElementById("wbSpeed").value),
    }};
    navigator.clipboard?.writeText(JSON.stringify(cfg, null, 2));
    alert("已复制实验配置：\\n" + JSON.stringify(cfg, null, 2));
  }}
</script>
</body></html>"""


def create_multimodal_server(
    runtime: MultimodalRuntime,
    host: str = "127.0.0.1",
    port: int = 8766,
) -> ThreadingHTTPServer:
    """Create localhost-only HTTP server serving all 4 Phase 3 multimodal UIs and APIs."""
    pages = {
        "/": _build_patient_html().encode("utf-8"),
        "/patient": _build_patient_html().encode("utf-8"),
        "/doctor": _build_doctor_html().encode("utf-8"),
        "/monitor": _build_monitor_html().encode("utf-8"),
        "/workbench": _build_workbench_html().encode("utf-8"),
    }

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, body: bytes, content_type: str, status: int = HTTPStatus.OK) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            self._send_bytes(json.dumps(payload, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", status)

        def do_GET(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            if path in pages:
                self._send_bytes(pages[path], "text/html; charset=utf-8")
                return
            if path == "/api/patient/state":
                self._send_json(runtime.patient_state)
                return
            if path == "/api/handoffs":
                self._send_json({"handoffs": runtime.handoff_store.list_handoffs()})
                return
            if path == "/api/latest":
                self._send_json(runtime.handoff_store.latest_shared_handoff())
                return
            if path.startswith("/api/handoff/"):
                sid = unquote(path[len("/api/handoff/") :]).strip()
                self._send_json(runtime.handoff_store.read_handoff_meta(sid))
                return
            if path.startswith("/api/handoff_history/"):
                sid = unquote(path[len("/api/handoff_history/") :]).strip()
                self._send_json(runtime.handoff_store.read_authorized_history(sid))
                return
            if path == "/api/monitor/snapshot":
                self._send_json(runtime.get_monitor_snapshot())
                return
            self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)

        def do_POST(self) -> None:  # noqa: N802
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0") or "0")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            payload = json.loads(raw.decode("utf-8")) if raw else {}

            if path == "/api/patient/action":
                try:
                    st = runtime.handle_patient_action(str(payload.get("action") or ""), str(payload.get("text") or ""))
                    self._send_json(st)
                except Exception as exc:
                    self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            if path.startswith("/api/handoff_revoke/"):
                sid = unquote(path[len("/api/handoff_revoke/") :]).strip()
                ok = runtime.handoff_store.revoke_handoff(sid)
                self._send_json({"revoked": ok, "summary_id": sid})
                return
            if path == "/api/workbench/run":
                try:
                    res = runtime.run_workbench(payload)
                    self._send_json(res)
                except Exception as exc:
                    self._send_json({"error": f"{type(exc).__name__}: {exc}"}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                return
            self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), _Handler)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run local 4-in-1 Phase 3 multimodal UI server.")
    parser.add_argument("--db", type=Path, default=DEFAULT_MULTIMODAL_DB)
    parser.add_argument("--trace", type=Path, default=DEFAULT_MONITOR_TRACE)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--demo-seed", action="store_true")
    parser.add_argument("--lazy-models", action="store_true")
    args = parser.parse_args(argv)

    rt = MultimodalRuntime(db_path=args.db, monitor_trace_path=args.trace, lazy_models=args.lazy_models)
    if args.demo_seed:
        seed_multimodal_demo_data(rt)

    server = create_multimodal_server(rt, host=args.host, port=args.port)
    print(f"多模态离线平台已启动：http://{args.host}:{args.port}/patient | /doctor | /monitor | /workbench", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        rt.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
