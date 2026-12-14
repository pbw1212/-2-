"""E-module coordinator implementing half-duplex audio gating, dedup, and playback control."""

from __future__ import annotations

import inspect
import json
import os
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Protocol, Tuple

from e_module.audio_player import AudioPlayer
from e_module.config import DEFAULT_PAUSE_MS, OUTPUTS_DIR
from e_module.events import (
    make_listen_start,
    make_playback_result,
    monotonic_ms,
    parse_speech_hints,
    to_json_line,
    validate_event,
)


class SynthesizerProtocol(Protocol):
    def synthesize(
        self,
        text: str,
        output_wav: Path,
        mode: str = "tn_prosody",
        action: Optional[str] = None,
        pause_ms: int = DEFAULT_PAUSE_MS,
        cacheable: Optional[bool] = None,
        use_cache: bool = True,
    ) -> Any: ...


class GateState(str, Enum):
    IDLE = "IDLE"
    SPEAKING = "SPEAKING"
    WAIT_CONTEXT = "WAIT_CONTEXT"
    LISTENING = "LISTENING"


class EModuleService:
    """Manages synthesis, playback, microphone half-duplex gating, and event logging."""

    def __init__(
        self,
        synthesizer: SynthesizerProtocol,
        player: AudioPlayer,
        work_dir: Path = OUTPUTS_DIR / "service_runtime",
        log_path: Optional[Path] = None,
        pause_ms: int = DEFAULT_PAUSE_MS,
        mode: str = "tn_prosody",
        clear_speech: bool = False,
        trim_silence: bool = False,
        enable_pipelined: bool = False,
        speaking_style: Optional[str] = None,
        auto_open_on_complete: bool = True,
        on_mic_pause: Optional[Callable[[int], None]] = None,
        on_mic_flush_and_open: Optional[Callable[[int], None]] = None,
        quality_guard: Optional[Any] = None,
        quality_policy: str = "none",
    ) -> None:
        self.synthesizer = synthesizer
        self.player = player
        self.work_dir = Path(work_dir)
        self.wav_dir = self.work_dir / "wavs"
        self.wav_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = Path(log_path) if log_path else (self.work_dir / "e_events.jsonl")
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

        self.pause_ms = pause_ms
        self.mode = mode
        self.clear_speech = clear_speech
        self.trim_silence = trim_silence
        self.enable_pipelined = enable_pipelined
        self.speaking_style = speaking_style
        self.auto_open_on_complete = auto_open_on_complete
        self.on_mic_pause = on_mic_pause
        self.on_mic_flush_and_open = on_mic_flush_and_open
        self.quality_guard = quality_guard
        self.quality_policy = quality_policy

        self.state: GateState = GateState.IDLE
        self.mic_open: bool = False
        self.session_id: Optional[str] = None
        self.active_turn_id: int = -1
        self.current_playback_turn_id: int = -1
        self.last_completed_turn_id: int = -1
        self.active_reply_id: Optional[str] = None
        self.playback_in_progress: bool = False
        self.playback_finished_for_turn: bool = True
        self.awaiting_retry: bool = False

        # Ready TURN_CONTEXT waiting to open mic after playback finishes
        self._pending_context: Optional[Dict[str, Any]] = None
        # Track emitted LISTEN_START per (session_id, turn_id) to guarantee single open
        self._opened_turns: set[Tuple[str, int]] = set()
        # Dedup cache & signature check keyed by (session_id, reply_id)
        self._reply_results: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._reply_signatures: Dict[Tuple[str, str], Tuple[int, str]] = {}
        self._seen_sessions: set[str] = set()
        self.trace_records: List[Dict[str, Any]] = []

    @staticmethod
    def _filter_supported_kwargs(fn: Any, kwargs: Dict[str, Any]) -> Dict[str, Any]:
        """Pass only keyword arguments accepted by the target synthesizer callable."""
        try:
            sig = inspect.signature(fn)
        except (TypeError, ValueError):
            return kwargs
        params = sig.parameters
        if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return kwargs
        return {k: v for k, v in kwargs.items() if k in params}

    def _record_log(self, kind: str, data: Dict[str, Any]) -> None:
        entry = {"kind": kind, "mono_ms": monotonic_ms(), **data}
        self.trace_records.append(entry)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def _close_mic(self, turn_id: int) -> None:
        if self.mic_open:
            self.mic_open = False
            if self.on_mic_pause:
                self.on_mic_pause(turn_id)
            self._record_log("MIC_PAUSED", {"session_id": self.session_id, "turn_id": turn_id})

    def start_session(self, session_id: str) -> None:
        """Reset turn/gating state cleanly when switching to a fresh session_id."""
        if self.session_id is not None and self.session_id != session_id:
            self._seen_sessions.add(self.session_id)
        self._close_mic(self.active_turn_id)
        self.player.stop()
        self.session_id = session_id
        self.active_turn_id = -1
        self.current_playback_turn_id = -1
        self.last_completed_turn_id = -1
        self.active_reply_id = None
        self.playback_in_progress = False
        self.playback_finished_for_turn = True
        self.awaiting_retry = False
        self._pending_context = None
        self.state = GateState.IDLE
        self._record_log("SESSION_STARTED", {"session_id": session_id})

    def end_session(self, reason: str = "closed") -> None:
        """Stop playback, discard any pending listen context, and return gate to IDLE."""
        ended_sid = self.session_id
        self.player.stop()
        self._close_mic(self.active_turn_id)
        self._pending_context = None
        self.active_reply_id = None
        self.playback_in_progress = False
        self.playback_finished_for_turn = True
        self.awaiting_retry = False
        self.state = GateState.IDLE
        if ended_sid is not None:
            self._seen_sessions.add(ended_sid)
        self.session_id = None
        self._record_log("SESSION_ENDED", {"session_id": ended_sid, "reason": reason})

    def _accept_or_switch_session(self, sid: str, tid: int, reply_id: Optional[str] = None) -> bool:
        """Reject ended sessions, allow active session, or cleanly start a new session."""
        if sid in self._seen_sessions:
            detail: Dict[str, Any] = {
                "reason": "stale_session",
                "session_id": sid,
                "turn_id": tid,
                "active_session_id": self.session_id,
            }
            if reply_id is not None:
                detail["reply_id"] = reply_id
            self._record_log("STALE_IGNORED", detail)
            return False
        if self.session_id is None:
            self.start_session(sid)
        elif sid != self.session_id:
            if self.playback_in_progress:
                detail = {
                    "reason": "session_switch_during_playback",
                    "session_id": sid,
                    "turn_id": tid,
                    "active_session_id": self.session_id,
                }
                if reply_id is not None:
                    detail["reply_id"] = reply_id
                self._record_log("STALE_IGNORED", detail)
                return False
            self.start_session(sid)
        return True

    def _maybe_open_listening(self) -> Optional[Dict[str, Any]]:
        """Emit LISTEN_START once when playback is finished, no retry pending, and TURN_CONTEXT is ready."""
        if (
            self.playback_in_progress
            or self.awaiting_retry
            or not self.playback_finished_for_turn
            or self._pending_context is None
        ):
            return None

        ctx = self._pending_context
        sid = ctx["session_id"]
        tid = ctx["turn_id"]
        if sid != self.session_id:
            return None
        if tid == 0:
            # turn_id=0 is reserved for opening announcement with mic kept closed
            return None
        if (sid, tid) in self._opened_turns:
            return None

        if self.on_mic_flush_and_open:
            self.on_mic_flush_and_open(tid)
        self.mic_open = True
        self.state = GateState.LISTENING
        self.active_turn_id = max(self.active_turn_id, tid)
        self._opened_turns.add((sid, tid))
        self._pending_context = None

        ev = make_listen_start(session_id=sid, turn_id=tid, mic_buffer_flushed=True)
        self._record_log("EVENT_OUT", {"envelope": ev})
        return ev

    def release_pending_listen(self) -> Optional[Dict[str, Any]]:
        """Release staged TURN_CONTEXT after upstream C has processed PLAYBACK_RESULT."""
        return self._maybe_open_listening()

    def handle_turn_context(self, event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Process TURN_CONTEXT from C/D; stage without advancing playback turn if speaking or awaiting retry."""
        validate_event(event)
        if event["event"] != "TURN_CONTEXT":
            raise ValueError(f"Expected TURN_CONTEXT, got {event['event']}")

        sid = event["session_id"]
        tid = event["turn_id"]
        self._record_log("EVENT_IN", {"envelope": event})

        if not self._accept_or_switch_session(sid, tid):
            return None

        pending_tid = self._pending_context["turn_id"] if self._pending_context is not None else -1
        if tid < self.active_turn_id or tid <= self.last_completed_turn_id or tid < pending_tid:
            self._record_log(
                "STALE_IGNORED",
                {
                    "reason": "stale_turn_context",
                    "session_id": sid,
                    "turn_id": tid,
                    "active_turn_id": self.active_turn_id,
                    "last_completed_turn_id": self.last_completed_turn_id,
                },
            )
            return None

        self._pending_context = event
        if self.playback_in_progress or self.awaiting_retry or not self.playback_finished_for_turn:
            # Stage next turn context without advancing current_playback_turn_id or opening mic
            self._record_log(
                "CONTEXT_STAGED_PENDING_PLAYBACK",
                {
                    "session_id": sid,
                    "pending_turn_id": tid,
                    "current_playback_turn_id": self.current_playback_turn_id,
                    "awaiting_retry": self.awaiting_retry,
                },
            )
            return None

        self.active_turn_id = max(self.active_turn_id, tid)
        return self._maybe_open_listening()

    def handle_reply_request(self, event: Dict[str, Any]) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
        """Process REPLY_REQUEST from C/D.

        Returns (playback_result_event, optional_listen_start_event).
        """
        validate_event(event)
        if event["event"] != "REPLY_REQUEST":
            raise ValueError(f"Expected REPLY_REQUEST, got {event['event']}")

        sid = event["session_id"]
        tid = event["turn_id"]
        payload = event["payload"]
        reply_id = payload["reply_id"]
        reply_text = payload["reply_text"]
        action = payload.get("action")
        cacheable = payload.get("cacheable")
        speech_hints = parse_speech_hints(payload, reply_text)

        self._record_log("EVENT_IN", {"envelope": event})

        if not self._accept_or_switch_session(sid, tid, reply_id=reply_id):
            return None, None

        # 1. Verify reply_id consistency & deduplicate identical repeated reply_id
        dedup_key = (sid, reply_id)
        if dedup_key in self._reply_signatures:
            prev_tid, prev_text = self._reply_signatures[dedup_key]
            if (tid, reply_text) != (prev_tid, prev_text):
                self._record_log(
                    "PROTOCOL_ERROR",
                    {
                        "reason": "reply_id_mutated",
                        "session_id": sid,
                        "reply_id": reply_id,
                        "expected_turn_id": prev_tid,
                        "got_turn_id": tid,
                    },
                )
                raise ValueError(
                    f"Protocol error: reply_id '{reply_id}' reused with mismatched turn_id/reply_text"
                )
            if dedup_key in self._reply_results:
                cached_res = self._reply_results[dedup_key]
                self._record_log("DUPLICATE_REPLY_REUSED", {"session_id": sid, "turn_id": tid, "reply_id": reply_id})
                return cached_res, None

        # 2. Drop stale turn messages while allowing retries for current_playback_turn_id
        is_same_turn_retry = self.awaiting_retry and tid == self.current_playback_turn_id
        if not is_same_turn_retry and (tid < self.active_turn_id or tid <= self.last_completed_turn_id):
            self._record_log(
                "STALE_IGNORED",
                {
                    "reason": "stale_reply_request",
                    "session_id": sid,
                    "turn_id": tid,
                    "active_turn_id": self.active_turn_id,
                    "last_completed_turn_id": self.last_completed_turn_id,
                    "reply_id": reply_id,
                },
            )
            return None, None

        # 3. Close mic and enter SPEAKING state (single active reply)
        self._reply_signatures[dedup_key] = (tid, reply_text)
        self.current_playback_turn_id = tid
        self.active_turn_id = max(self.active_turn_id, tid)
        self.active_reply_id = reply_id
        self.playback_in_progress = True
        self.playback_finished_for_turn = False
        self.awaiting_retry = False
        self.state = GateState.SPEAKING
        self._close_mic(tid)

        wav_path = self.wav_dir / f"{sid}_t{tid}_{reply_id}.wav"
        t_req_mono_ms = event["emitted_mono_ms"]
        effective_style = self.speaking_style or ("field_protected" if self.clear_speech else None)

        def _mark_failed(error_code: str, timing: Dict[str, Any]) -> Tuple[Dict[str, Any], None]:
            self.player.stop()
            self.playback_in_progress = False
            self.playback_finished_for_turn = False
            self.awaiting_retry = True
            self.active_reply_id = None
            self.state = GateState.WAIT_CONTEXT
            timing_with_receipt = {**timing, "receipt_emitted_mono_ms": monotonic_ms()}
            err_res = make_playback_result(
                session_id=sid,
                turn_id=tid,
                reply_id=reply_id,
                status="failed",
                error_code=error_code,
                timing=timing_with_receipt,
            )
            self._reply_results[dedup_key] = err_res
            self._record_log("EVENT_OUT", {"envelope": err_res})
            return err_res, None

        # Check verification tier before deciding whether pipelined shortcut is allowed:
        # high-risk medical confirmation turns (Tier 2 or full policy) must pass guard BEFORE playback.
        guard_required_pre_play = False
        if self.quality_guard is not None and self.quality_policy != "none":
            from e_module.quality_guard import VerificationTier

            g_tier = self.quality_guard.classify_tier(reply_text, action=action, speech_hints=speech_hints)
            guard_required_pre_play = (self.quality_policy == "full" or g_tier == VerificationTier.TIER_2_FULL_ASR)

        # Optional chunk-pipelined synthesis + playback path to minimize TTFA on unguarded / low-risk replies
        if self.enable_pipelined and not guard_required_pre_play and hasattr(self.synthesizer, "synthesize_and_play_pipelined"):
            try:
                self._record_log("PLAYBACK_QUEUED", {"session_id": sid, "turn_id": tid, "reply_id": reply_id, "pipelined": True})
                pipe_kwargs = self._filter_supported_kwargs(
                    self.synthesizer.synthesize_and_play_pipelined,
                    {
                        "text": reply_text,
                        "output_dir": self.wav_dir,
                        "stem": f"{sid}_t{tid}_{reply_id}",
                        "player": self.player,
                        "mode": self.mode,
                        "action": action,
                        "pause_ms": self.pause_ms,
                        "cacheable": cacheable,
                        "use_cache": True,
                        "clear_speech": self.clear_speech,
                        "trim_silence": self.trim_silence or self.clear_speech,
                        "speech_hints": speech_hints,
                        "speaking_style": effective_style,
                    },
                )
                pipe_res = self.synthesizer.synthesize_and_play_pipelined(**pipe_kwargs)
            except Exception as exc:
                return _mark_failed(f"synth_error:{type(exc).__name__}", {"reply_request_mono_ms": t_req_mono_ms})

            if not pipe_res.success:
                return _mark_failed(
                    pipe_res.error_code or "device_error",
                    {
                        "reply_request_mono_ms": t_req_mono_ms,
                        "first_chunk_ready_mono_ms": getattr(pipe_res, "first_chunk_ready_mono_ms", None),
                        "ttfa_ms": pipe_res.ttfa_ms,
                    },
                )

            self.player.stop()
            self.playback_in_progress = False
            self.playback_finished_for_turn = True
            self.awaiting_retry = False
            self.last_completed_turn_id = max(self.last_completed_turn_id, tid)
            self.active_reply_id = None
            self.state = GateState.WAIT_CONTEXT

            self._record_log("PLAYBACK_START", {"session_id": sid, "turn_id": tid, "reply_id": reply_id, "mono_ms": pipe_res.playback_start_mono_ms})
            self._record_log("PLAYBACK_END", {"session_id": sid, "turn_id": tid, "reply_id": reply_id, "mono_ms": pipe_res.playback_end_mono_ms})
            dur_s = float(getattr(pipe_res, "audio_duration_s", 0.0) or 0.0)
            pipe_rtf = getattr(pipe_res, "rtf", None)
            if not pipe_rtf:
                pipe_rtf = round((pipe_res.total_synth_ms / 1000.0) / max(dur_s, 1e-6), 4)
            ok_res = make_playback_result(
                session_id=sid,
                turn_id=tid,
                reply_id=reply_id,
                status="completed",
                timing={
                    "reply_request_mono_ms": t_req_mono_ms,
                    "first_chunk_ready_mono_ms": getattr(pipe_res, "first_chunk_ready_mono_ms", None),
                    "tts_ready_mono_ms": getattr(pipe_res, "first_chunk_ready_mono_ms", None),
                    "playback_start_mono_ms": pipe_res.playback_start_mono_ms,
                    "playback_end_mono_ms": pipe_res.playback_end_mono_ms,
                    "receipt_emitted_mono_ms": monotonic_ms(),
                    "ttfa_ms": pipe_res.ttfa_ms,
                    "tts_total_ms": pipe_res.total_synth_ms,
                    "audio_duration_s": dur_s,
                    "rtf": pipe_rtf,
                    "planned_pause_total_ms": getattr(pipe_res, "planned_pause_total_ms", 0.0),
                    "extra_wait_gap_ms": getattr(pipe_res, "extra_wait_gap_ms", 0.0),
                    "underrun_count": pipe_res.underrun_count,
                    "cache_hit": pipe_res.cache_hit,
                    "backend": pipe_res.backend,
                    "proxy_timing_note": getattr(pipe_res, "proxy_timing_note", "process_invocation_proxy"),
                    "pipelined": True,
                },
            )
            self._reply_results[dedup_key] = ok_res
            self._record_log("EVENT_OUT", {"envelope": ok_res})
            listen_ev = self._maybe_open_listening() if self.auto_open_on_complete else None
            return ok_res, listen_ev

        # 4. Synthesize speech offline (whole-reply path)
        try:
            synth_kwargs = self._filter_supported_kwargs(
                self.synthesizer.synthesize,
                {
                    "text": reply_text,
                    "output_wav": wav_path,
                    "mode": self.mode,
                    "action": action,
                    "pause_ms": self.pause_ms,
                    "cacheable": cacheable,
                    "use_cache": True,
                    "clear_speech": self.clear_speech,
                    "trim_silence": self.trim_silence,
                    "speech_hints": speech_hints,
                    "speaking_style": effective_style,
                },
            )
            synth_res = self.synthesizer.synthesize(**synth_kwargs)
            guard_meta: Optional[Dict[str, Any]] = None
            if self.quality_guard is not None and self.quality_policy != "none" and wav_path.is_file():
                from scipy.io import wavfile

                max_retries = max(0, int(getattr(self.quality_guard, "max_retries", 2)))
                sr_q, pcm_q = wavfile.read(str(wav_path))
                wav_q = pcm_q.astype("float32") / 32768.0
                g_rep = self.quality_guard.check_wav(
                    wav_q,
                    sr_q,
                    reply_text,
                    policy=self.quality_policy,
                    action=action,
                    speech_hints=speech_hints,
                    use_dual_asr=True,
                )
                attempt = 0
                while not g_rep.passed and attempt < max_retries:
                    attempt += 1
                    retry_kwargs = dict(synth_kwargs)
                    retry_kwargs["use_cache"] = False
                    retry_kwargs["clear_speech"] = True
                    retry_kwargs["speaking_style"] = "field_protected"
                    retry_spd = 0.84 if attempt == 1 else 0.76
                    if "override_speed" in self._filter_supported_kwargs(
                        self.synthesizer.synthesize, {"override_speed": retry_spd}
                    ):
                        retry_kwargs["override_speed"] = retry_spd
                    synth_res = self.synthesizer.synthesize(**retry_kwargs)
                    sr_q, pcm_q = wavfile.read(str(wav_path))
                    g_rep = self.quality_guard.check_wav(
                        pcm_q.astype("float32") / 32768.0,
                        sr_q,
                        reply_text,
                        policy=self.quality_policy,
                        action=action,
                        speech_hints=speech_hints,
                        use_dual_asr=True,
                    )
                    g_rep.retry_count = attempt
                if attempt > 0:
                    g_rep.recovered = g_rep.passed
                g_rep.needs_clarification = not g_rep.passed
                g_rep.record_mutated = False
                guard_meta = g_rep.to_dict()
                self._record_log(
                    "QUALITY_GUARD",
                    {
                        "session_id": sid,
                        "turn_id": tid,
                        "reply_id": reply_id,
                        "passed": g_rep.passed,
                        "tier": g_rep.tier.value,
                        "ran_asr": g_rep.ran_asr,
                        "retry_count": g_rep.retry_count,
                        "recovered": g_rep.recovered,
                        "needs_clarification": g_rep.needs_clarification,
                        "check_ms": g_rep.check_ms,
                        "issues": g_rep.issues,
                    },
                )
            tts_ready_ms = monotonic_ms()
            self._record_log(
                "TTS_READY",
                {
                    "session_id": sid,
                    "turn_id": tid,
                    "reply_id": reply_id,
                    "wav_path": str(wav_path),
                    "cache_hit": synth_res.cache_hit,
                    "audio_duration_s": synth_res.audio_duration_s,
                    "tts_ms": synth_res.total_ms,
                    "rtf": synth_res.rtf,
                },
            )
        except Exception as exc:
            return _mark_failed(f"synth_error:{type(exc).__name__}", {"reply_request_mono_ms": t_req_mono_ms})

        # Validate generated WAV file before playing
        if not wav_path.exists() or os.path.getsize(wav_path) <= 44:
            return _mark_failed(
                "file_error:empty_or_missing",
                {"reply_request_mono_ms": t_req_mono_ms, "tts_ready_mono_ms": tts_ready_ms},
            )

        # Fail-closed safety gate: block unverified audio from reaching speaker & prevent C confirmation
        if guard_meta is not None and not guard_meta.get("passed", True):
            self._record_log(
                "QUALITY_GUARD_BLOCKED",
                {
                    "session_id": sid,
                    "turn_id": tid,
                    "reply_id": reply_id,
                    "tier": guard_meta.get("tier"),
                    "retry_count": guard_meta.get("retry_count"),
                    "issues": guard_meta.get("issues"),
                    "needs_clarification": True,
                    "record_mutated": False,
                },
            )
            return _mark_failed(
                "quality_guard_rejected",
                {
                    "reply_request_mono_ms": t_req_mono_ms,
                    "tts_ready_mono_ms": tts_ready_ms,
                    "quality_guard": guard_meta,
                    "needs_clarification": True,
                    "record_mutated": False,
                    "display_text_fallback": reply_text,
                },
            )

        # 5. Play audio synchronously while mic stays closed
        self._record_log("PLAYBACK_QUEUED", {"session_id": sid, "turn_id": tid, "reply_id": reply_id})
        outcome = self.player.play(wav_path)
        if not outcome.success:
            return _mark_failed(
                outcome.error_code or "device_error",
                {
                    "reply_request_mono_ms": t_req_mono_ms,
                    "tts_ready_mono_ms": tts_ready_ms,
                    "playback_start_mono_ms": outcome.playback_start_mono_ms,
                    "playback_end_mono_ms": outcome.playback_end_mono_ms,
                    "proxy_timing_note": outcome.proxy_timing_note,
                },
            )

        # 6. Confirm player stopped and emit PLAYBACK_RESULT(completed)
        self.player.stop()
        self.playback_in_progress = False
        self.playback_finished_for_turn = True
        self.awaiting_retry = False
        self.last_completed_turn_id = max(self.last_completed_turn_id, tid)
        self.active_reply_id = None
        self.state = GateState.WAIT_CONTEXT

        timing_info = {
            "reply_request_mono_ms": t_req_mono_ms,
            "first_chunk_ready_mono_ms": tts_ready_ms,
            "tts_ready_mono_ms": tts_ready_ms,
            "playback_start_mono_ms": outcome.playback_start_mono_ms,
            "playback_end_mono_ms": outcome.playback_end_mono_ms,
            "receipt_emitted_mono_ms": monotonic_ms(),
            "tts_total_ms": synth_res.total_ms,
            "audio_duration_s": synth_res.audio_duration_s,
            "rtf": synth_res.rtf,
            "cache_hit": synth_res.cache_hit,
            "backend": outcome.backend,
            "proxy_timing_note": outcome.proxy_timing_note,
        }
        if guard_meta is not None:
            timing_info["quality_guard"] = {
                "passed": guard_meta["passed"],
                "tier": guard_meta["tier"],
                "ran_asr": guard_meta["ran_asr"],
                "retry_count": guard_meta["retry_count"],
                "recovered": guard_meta["recovered"],
                "needs_clarification": guard_meta["needs_clarification"],
                "check_ms": guard_meta["check_ms"],
                "issues": guard_meta["issues"],
            }
        self._record_log("PLAYBACK_START", {"session_id": sid, "turn_id": tid, "reply_id": reply_id, "mono_ms": outcome.playback_start_mono_ms})
        self._record_log("PLAYBACK_END", {"session_id": sid, "turn_id": tid, "reply_id": reply_id, "mono_ms": outcome.playback_end_mono_ms})

        ok_res = make_playback_result(
            session_id=sid,
            turn_id=tid,
            reply_id=reply_id,
            status="completed",
            timing=timing_info,
        )
        self._reply_results[dedup_key] = ok_res
        self._record_log("EVENT_OUT", {"envelope": ok_res})

        listen_ev = self._maybe_open_listening() if self.auto_open_on_complete else None
        return ok_res, listen_ev

    def dispatch_event(self, event: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Dispatch an incoming JSON event and return list of emitted events."""
        validate_event(event)
        ev_name = event["event"]
        emitted: List[Dict[str, Any]] = []
        if ev_name == "TURN_CONTEXT":
            listen_ev = self.handle_turn_context(event)
            if listen_ev is not None:
                emitted.append(listen_ev)
        elif ev_name == "REPLY_REQUEST":
            res_ev, listen_ev = self.handle_reply_request(event)
            if res_ev is not None:
                emitted.append(res_ev)
            if listen_ev is not None:
                emitted.append(listen_ev)
        else:
            self._record_log("IGNORED_EVENT", {"event": ev_name, "turn_id": event["turn_id"]})
        return emitted

    def dump_protocol_events(self, out_path: Path) -> None:
        """Write only schema_version=1 protocol envelopes in chronological order."""
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", encoding="utf-8") as f:
            for rec in self.trace_records:
                if "envelope" in rec:
                    f.write(to_json_line(rec["envelope"]) + "\n")
