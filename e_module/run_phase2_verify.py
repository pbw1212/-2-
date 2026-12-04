"""Phase 2 & 3 E-module verification suite (real TTS, real/mock playback, T03 retry, handoff sync)."""

from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from e_module.audio_player import AudioPlayer, MockAudioPlayer, PlaybackOutcome, create_default_player
from e_module.config import OUTPUTS_DIR, PROJECT_ROOT
from e_module.e_service import EModuleService, GateState
from e_module.events import make_reply_request, make_turn_context, monotonic_ms
from e_module.handoff_store import HandoffStore
from e_module.latency_analyzer import analyze_trace_file
from e_module.tts_backends import create_tts_engine


def _run_cmd_capture(cmd: List[str]) -> str:
    if not shutil.which(cmd[0]):
        return "unavailable"
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        out = (res.stdout or res.stderr or "").strip()
        return out if out else f"rc={res.returncode}"
    except Exception as exc:
        return f"error:{exc}"


def collect_platform_info() -> Dict[str, Any]:
    git_commit = os.environ.get("SPEECH_GIT_COMMIT", "").strip()
    if not git_commit:
        git_commit = _run_cmd_capture(["git", "-C", str(PROJECT_ROOT), "rev-parse", "--short", "HEAD"])
    if (
        not git_commit
        or git_commit in ("unavailable", "unknown")
        or git_commit.startswith(("fatal:", "error:", "rc="))
    ):
        git_commit = "unknown"
    return {
        "system": platform.system(),
        "release": platform.release(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "git_commit": git_commit,
        "aplay_l": _run_cmd_capture(["aplay", "-l"]),
        "arecord_l": _run_cmd_capture(["arecord", "-l"]),
    }


class _FailOncePlayerProxy(AudioPlayer):
    """Wraps a real or mock player, failing the first N play calls cleanly to test T03 retry."""

    def __init__(self, inner: AudioPlayer, fail_count: int = 0) -> None:
        self.inner = inner
        self.fail_count = fail_count

    @property
    def is_playing(self) -> bool:
        return self.inner.is_playing

    def play(self, wav_path: Path) -> PlaybackOutcome:
        if self.fail_count > 0:
            self.fail_count -= 1
            self.inner.stop()
            now = monotonic_ms()
            return PlaybackOutcome(
                success=False,
                playback_start_mono_ms=now,
                playback_end_mono_ms=now,
                error_code="device_error:injected_phase2_failure",
                backend=getattr(self.inner, "_backend_name", "mock_player"),
                proxy_timing_note="injected_failure_for_retry_test",
            )
        return self.inner.play(wav_path)

    def stop(self) -> None:
        self.inner.stop()


def run_phase2_verification(
    *,
    backend: str = "tacotron2",
    play_real: bool = False,
    audio_device: Optional[str] = None,
    threads: int = 2,
) -> Dict[str, Any]:
    arch = platform.machine().lower()
    out_dir = OUTPUTS_DIR / "phase2_verify" / f"{backend}_{arch}"
    out_dir.mkdir(parents=True, exist_ok=True)
    trace_path = OUTPUTS_DIR / f"phase2_verify_{backend}_{arch}.jsonl"
    proto_path = OUTPUTS_DIR / f"phase2_verify_{backend}_{arch}_protocol.jsonl"
    report_path = OUTPUTS_DIR / f"phase2_verify_{backend}_{arch}.json"
    if trace_path.exists():
        trace_path.unlink()

    if backend == "tacotron2":
        import torch

        torch.set_num_threads(threads)

    engine = create_tts_engine(backend=backend, num_threads=threads, cache_dir=out_dir / "tts_cache")
    warmup_ms = engine.warmup()

    base_player = create_default_player(device=audio_device, mock=(not play_real))
    player = _FailOncePlayerProxy(base_player)

    mic_events: List[tuple] = []
    svc = EModuleService(
        synthesizer=engine,
        player=player,
        work_dir=out_dir,
        log_path=trace_path,
        mode="tn_psp_ec",
        clear_speech=True,
        trim_silence=True,
        speaking_style="field_protected",
        enable_pipelined=True,
        on_mic_pause=lambda tid: mic_events.append(("pause", tid)),
        on_mic_flush_and_open=lambda tid: mic_events.append(("flush_open", tid)),
    )

    session_id = "s_p2_01"
    ref_date = "2026-12-01"

    # 1. Turn 1 open -> short follow-up prompt
    l1 = svc.handle_turn_context(make_turn_context(session_id, 1, "collecting", "targeted", ["duration"], ref_date))
    assert l1 is not None and l1["turn_id"] == 1 and svc.mic_open is True

    # 2. T03 Early context + playback failure + retry on Turn 1
    #    Simulate C emitting REPLY_REQUEST(turn=1) AND next TURN_CONTEXT(turn=2) while playback fails first
    player.fail_count = 1
    r1_fail, l_fail = svc.handle_reply_request(
        make_reply_request(
            session_id,
            turn_id=1,
            reply_id="r1-1",
            reply_text="请问这种情况持续几天了？",
            action="ask_duration",
            cacheable=False,
        )
    )
    assert r1_fail is not None and r1_fail["payload"]["status"] == "failed"
    assert l_fail is None
    assert svc.mic_open is False

    # Inject early TURN_CONTEXT(turn=2) BEFORE retry succeeds -> must stage without opening mic!
    l_early = svc.handle_turn_context(
        make_turn_context(session_id, 2, "confirming", "yes_no", ["confirm"], ref_date, draft_revision=1)
    )
    assert l_early is None
    assert svc.mic_open is False

    # Retry Turn 1 with new reply_id -> succeeds and opens Turn 2 ONCE
    r1_retry, l2 = svc.handle_reply_request(
        make_reply_request(
            session_id,
            turn_id=1,
            reply_id="r1-2",
            reply_text="请问这种情况持续几天了？",
            action="retry_playback",
            cacheable=False,
        )
    )
    assert r1_retry is not None and r1_retry["payload"]["status"] == "completed"
    assert l2 is not None and l2["turn_id"] == 2 and svc.mic_open is True

    # 3. Turn 2 multi-field confirmation with speech_hints (patient revised duration "两天" -> "三天")
    r2_ok, l3_none = svc.handle_reply_request(
        make_reply_request(
            session_id,
            turn_id=2,
            reply_id="r2-1",
            reply_text="我记的是持续三天，康复科张医生，12月5日 14:30，对吗？",
            action="restate_confirm",
            cacheable=False,
            speech_hints={
                "rate": "slow",
                "key_fields": [
                    {"field": "duration", "spoken_text": "三天"},
                    {"field": "department_doctor", "spoken_text": "康复科张医生"},
                    {"field": "date_time", "spoken_text": "12月5日 14:30"},
                ],
            },
        )
    )
    assert r2_ok is not None and r2_ok["payload"]["status"] == "completed"
    assert l3_none is None and svc.mic_open is False

    # 4. Stale late turn, duplicate reply_id dedup, and mutated reply_id protocol check
    stale_res, stale_listen = svc.handle_reply_request(
        make_reply_request(session_id, turn_id=1, reply_id="r1-late-stale", reply_text="旧轮次迟到消息", action="faq")
    )
    assert stale_res is None and stale_listen is None

    dup_res, dup_listen = svc.handle_reply_request(
        make_reply_request(
            session_id,
            turn_id=2,
            reply_id="r2-1",
            reply_text="我记的是持续三天，康复科张医生，12月5日 14:30，对吗？",
            action="restate_confirm",
            cacheable=False,
        )
    )
    assert dup_res == r2_ok and dup_listen is None

    mutated_rejected = False
    try:
        svc.handle_reply_request(
            make_reply_request(session_id, turn_id=2, reply_id="r2-1", reply_text="篡改后的文本", action="confirm")
        )
    except ValueError:
        mutated_rejected = True
    assert mutated_rejected

    # Turn 3 opens cleanly after Turn 2 completion
    l3 = svc.handle_turn_context(make_turn_context(session_id, 3, "idle", "open", [], ref_date, draft_revision=2))
    assert l3 is not None and l3["turn_id"] == 3 and svc.mic_open is True
    svc.end_session("phase2_verify_complete")
    assert svc.mic_open is False and svc.state == GateState.IDLE

    # Old session rejected
    old_sess_ev = svc.handle_turn_context(make_turn_context(session_id, 4, "idle", "open", [], ref_date))
    assert old_sess_ev is None

    # 5. Phase 3 Handoff authorization & revision parity check
    handoff_db = out_dir / "handoff_verify.sqlite3"
    if handoff_db.exists():
        handoff_db.unlink()
    h_store = HandoffStore(handoff_db)
    h_store.save_summary(
        summary_id="sum-p2-01",
        session_id=session_id,
        revision=2,
        fields={
            "chief_complaint": {"value": "咳嗽", "source": "self_report"},
            "duration": {"value": "三天", "source": "self_report"},
        },
        unconfirmed_fields=["current_medication"],
        shared=False,
        confirmed_reply_id="r2-1",
        confirmed_turn_id=2,
    )
    assert h_store.read_handoff("sum-p2-01")["status"] == "not_shared"
    assert h_store.authorize_handoff("sum-p2-01", revision=2) is True
    shared_view = h_store.read_handoff("sum-p2-01")
    assert shared_view["status"] == "shared" and shared_view["revision"] == 2
    assert shared_view["fields"]["duration"]["value"] == "三天"
    # Revision 3 edit revokes prior consent until re-authorized
    h_store.save_summary(
        summary_id="sum-p2-01",
        session_id=session_id,
        revision=3,
        fields={
            "chief_complaint": {"value": "咳嗽", "source": "self_report"},
            "duration": {"value": "四天", "source": "self_report"},
        },
        shared=False,
    )
    assert h_store.read_handoff("sum-p2-01")["status"] == "not_shared"
    h_store.close()

    svc.dump_protocol_events(proto_path)
    latency_summary = analyze_trace_file(trace_path)

    report = {
        "platform": collect_platform_info(),
        "tts_backend": backend,
        "threads": threads,
        "play_mode": "real_audio" if play_real else "mock_player",
        "audio_device": audio_device or "default",
        "sample_rate": getattr(engine, "sample_rate", 22050),
        "cold_load_ms": getattr(engine, "cold_load_ms", None),
        "warmup_ms": warmup_ms,
        "mic_events": mic_events,
        "verified_cases": [
            "continuous_two_turn_gating",
            "t03_early_context_plus_playback_failure_retry_single_listen",
            "stale_turn_ignored",
            "duplicate_reply_id_reused",
            "mutated_reply_id_rejected",
            "stale_session_ignored",
            "handoff_authorization_and_revision_parity",
        ],
        "protocol_jsonl": str(proto_path),
        "trace_jsonl": str(trace_path),
        "latency_analysis": latency_summary,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run E-module Phase 2 & 3 verification suite.")
    parser.add_argument("--backend", choices=("tacotron2", "matcha_vocos", "vits_aishell3"), default="tacotron2")
    parser.add_argument("--play-real", action="store_true", help="Play synthesized audio through real speaker device")
    parser.add_argument("--audio-device", default=None, help="Linux ALSA device e.g. plughw:1,0")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)

    rep = run_phase2_verification(
        backend=args.backend,
        play_real=args.play_real,
        audio_device=args.audio_device,
        threads=args.threads,
    )
    print(json.dumps(rep["latency_analysis"]["summary"], ensure_ascii=False, indent=2))
    print("Verified cases:", ", ".join(rep["verified_cases"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
