"""Reproduce the C service scenario using the team's A, B, D and E interfaces."""
import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile

from a_module.module_a.asr import DEFAULT_ASR_MODEL, MODEL_ID, Zipformer
from a_module.module_a.stage2.runtime import Stage2A
from e_module.audio_player import MockAudioPlayer
from e_module.e_service import EModuleService
from integration.coordinator import _LightweightMockSynthesizer
from integration.stage2 import Stage2Coordinator, _AliasTranscriptionWake, _sync_c_summary_to_handoff

from ..dialog import DialogService
from ..evaluate_clinic import summarize_replay
from .clinic_ui import CurrentHandoffs
from .side_channels import ClinicChannels, D_CODE

TURNS = (1, 2, 3, 4, 6, 7, 5, 8, 9, 10, 11, 12, 13, 14, 15)


class ContinuousCoordinator(Stage2Coordinator):
    def _publish_handoff(self, session_id, authorize):
        if self.session_id != session_id or self.handoff_store is None:
            raise ValueError("会话与交接服务不匹配")
        summary = self.dialogue.latest_summary(session_id)
        if not summary:
            raise ValueError("当前任务没有已确认摘要")
        proof = self.dialogue.store.confirmation(summary["session_id"]) or {}
        if authorize and (proof.get("consent") != 1 or proof.get("revision") != summary["revision"]):
            raise ValueError("当前版本未获授权")
        self.handoff_result = _sync_c_summary_to_handoff(
            self.handoff_store, summary, authorize=authorize,
            confirmed_reply_id=proof.get("reply_id"), confirmed_turn_id=proof.get("reply_turn"),
            spoken_confirm_text=proof.get("spoken_text"),
        )
        self.emit({"type": "handoff", **self.handoff_result})


def replay(args):
    # Keep raw utterances, identifiers, voice references and SQLite files local and temporary.
    with ExitStack() as stack:
        args.work_dir = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        events = args.work_dir / "events.jsonl"
        log = stack.enter_context(events.open("x", encoding="utf8"))
        configs = []

        def emit(event):
            if event.get("type") == "side_channel_config":
                configs.append(event)
            print(json.dumps(event, ensure_ascii=False), file=log)

        channels = ClinicChannels.from_args(args, emit)
        stack.callback(channels.close)
        recognizer = Zipformer(Path(args.asr_model).resolve(), threads=2)
        audio = Stage2A(recognizer, _AliasTranscriptionWake(recognizer, "你好助手", -45.0),
                        audio_store=channels.audio_store)
        service = stack.enter_context(DialogService(phase3=True, unified_services=True, continuous=True,
                                                     reference_date="2026-12-13"))
        store = CurrentHandoffs(args.work_dir / "handoff.sqlite")
        stack.callback(store.close)
        playback = EModuleService(_LightweightMockSynthesizer(), MockAudioPlayer(), work_dir=args.work_dir / "e")
        coordinator = ContinuousCoordinator(audio, service, playback, emit, handoff_store=store, side_channels=channels)
        emit({"type": "run", "input": "wav_replay", "asr_model_id": MODEL_ID, "tts": "mock",
              "playback": type(playback.player).__name__, "unified_services": True})
        wav_dir = args.wav_dir.resolve()
        coordinator.replay_wake(wav_dir / "c0.wav")
        for turn in TURNS:
            coordinator.replay_turn(wav_dir / f"c{turn}.wav", 2000)
        emit({"type": "result", "closed": coordinator.is_closed})
        log.flush()
        report = summarize_replay(events)
        report["backends"] = configs
        fields = (service.latest_summary(coordinator.session_id) or {}).get("fields", {})
        rows = service.registration.store.conn.execute(
            "SELECT department, visit_date, period FROM registrations"
        ).fetchall() if service.registration else []
        report["checks"] = {
            "turns": report["closed"] and report["wakes"] == 1 and report["finals"] == len(TURNS)
                     and report["one_gate_per_final"] and not report["issues"],
            "side_channels": all(report["side_channels"][k]["status"] == {"ready": len(TURNS)} for k in ("B", "D")),
            "intake": fields.get("chief_complaint", {}).get("value") == "头痛"
                      and fields.get("duration", {}).get("value") == "四天"
                      and fields.get("current_medication", {}).get("status") == "denied",
            "faq": "faq_resume_ask" in report["actions"] and "faq_answer" in report["actions"],
            "authorization": store.latest_shared_handoff()["status"] == "not_shared",
            "booking": [tuple(row) for row in rows] == [("ortho", "2026-12-17", "afternoon")],
        }
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav_dir", type=Path)
    parser.add_argument("--asr-model", type=Path, default=DEFAULT_ASR_MODEL)
    parser.add_argument("--enhanced", action="store_true")
    parser.add_argument("--speaker-config", type=Path)
    parser.add_argument("--acoustic-config", type=Path)
    parser.add_argument("--side-wait-ms", type=int, default=1000)
    parser.add_argument("--b-flow-config", type=Path)
    parser.add_argument("--b-flow-backend", choices=("energy", "silero"), default="energy")
    parser.add_argument("--b-emotion", choices=("none", "sensevoice", "emotion2vec"), default="none")
    args = parser.parse_args()
    args.require_d_models = args.enhanced
    if args.enhanced:
        args.speaker_config = args.speaker_config or D_CODE / "config/speaker_campp.json"
        args.acoustic_config = args.acoustic_config or D_CODE / "config/sound_events_yamnet.json"
    # The scenario assumes no enrolled identity. Never open an existing user's templates.
    with tempfile.TemporaryDirectory() as directory:
        args.speaker_templates = Path(directory) / "empty.json"
        result = replay(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not all(result["checks"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
