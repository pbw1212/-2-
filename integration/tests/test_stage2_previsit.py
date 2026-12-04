import json
import threading
import urllib.request

import numpy as np

from a_module.module_a.stage2.runtime import Stage2A
from c_module.dialog import DialogService
from e_module.audio_player import MockAudioPlayer
from e_module.doctor_summary_app import create_doctor_summary_server
from e_module.e_service import EModuleService
from e_module.handoff_store import HandoffStore
from integration.coordinator import _LightweightMockSynthesizer
from integration.stage2 import Stage2Coordinator, _AliasTranscriptionWake


class ReplayDecoder:
    def __init__(self, transcript):
        self.transcript = transcript

    def push(self, pcm):
        return self.transcript

    def finish(self):
        return self.transcript


class ReplayRecognizer:
    def __init__(self, transcripts):
        self.transcripts = iter(transcripts)

    def stream(self, words=()):
        return ReplayDecoder(next(self.transcripts))


class ReplayWake:
    def reset(self):
        pass

    def push(self, pcm):
        return "你好助手"


def test_stage2_previsit_routes_after_matching_playback(tmp_path):
    recognizer = ReplayRecognizer(("复诊迁到去哪里", "这次来复诊咳嗽两天了", "等会儿去哪儿签到",
                                   "不是两天，是三天", "没有吃药", "对"))
    audio = Stage2A(recognizer, ReplayWake())
    player = MockAudioPlayer()
    playback = EModuleService(_LightweightMockSynthesizer(), player, work_dir=tmp_path)
    events = []
    voice = np.full((320, 1), .2, dtype=np.float32)
    silence = np.zeros_like(voice)
    with DialogService(reference_date="2026-12-02") as dialogue:
        coordinator = Stage2Coordinator(audio, dialogue, playback, events.append)
        coordinator.route(audio.push_audio(voice))
        session = coordinator.session_id
        for turn in range(1, 7):
            key = (session, turn)
            assert audio.active_turn == key
            if turn == 5:
                player.fail_next_count = 1
            for block in [voice] * 15 + [silence] * 100:
                coordinator.route(audio.push_audio(block, key=key))
                if audio.active_turn != key:
                    break
        assert coordinator.is_closed
        assert audio.session_id is None
        summary = dialogue.store.get(session)
        assert summary["fields"]["chief_complaint"]["value"] == "咳嗽"
        assert summary["fields"]["duration"]["value"] == "三天"
        assert summary["fields"]["current_medication"]["status"] == "denied"

    def select(name):
        return [event for event in events if event.get("event") == name]

    assert [event["turn_id"] for event in select("ASR_FINAL")] == list(range(1, 7))
    assert [event["turn_id"] for event in select("LISTEN_START")] == list(range(1, 7))
    replies = [event["payload"] for event in select("REPLY_REQUEST")]
    assert "一层" in replies[0]["reply_text"]
    assert replies[2]["action"] == "faq_resume_ask"
    assert "一层" in replies[2]["reply_text"]
    original, retry = [event for event in select("PLAYBACK_RESULT") if event["turn_id"] == 5]
    assert original["payload"]["status"] == "failed"
    assert retry["payload"]["status"] == "completed"
    assert original["payload"]["reply_id"] != retry["payload"]["reply_id"]
    gate_six = next(event for event in select("LISTEN_START") if event["turn_id"] == 6)
    assert events.index(original) < events.index(retry) < events.index(gate_six)


def test_stage2_handoff_sync_and_doctor_viewer(tmp_path):
    pcm_voice = (np.full(320, 6500, dtype="<i2")).tobytes()
    wake = _AliasTranscriptionWake(ReplayRecognizer(("您好助手",)), "你好助手", -45.0)
    assert wake.push(pcm_voice) == "您好助手"

    recognizer = ReplayRecognizer(("我要预问诊", "咳嗽三天，没有吃药", "对"))
    audio = Stage2A(recognizer, ReplayWake())
    playback = EModuleService(
        _LightweightMockSynthesizer(),
        MockAudioPlayer(),
        work_dir=tmp_path / "e",
        enable_pipelined=True,
        speaking_style="field_protected",
    )
    store = HandoffStore(tmp_path / "handoff.sqlite3")
    announced = []
    events = []
    voice = np.full((320, 1), 0.2, dtype=np.float32)
    silence = np.zeros_like(voice)
    try:
        with DialogService(db_path=tmp_path / "c.sqlite3", reference_date="2026-12-02") as dialogue:
            coordinator = Stage2Coordinator(
                audio,
                dialogue,
                playback,
                events.append,
                handoff_store=store,
                auto_share_handoff=False,
                on_wake_announce=announced.append,
            )
            coordinator.route(audio.push_audio(voice))
            session = coordinator.session_id
            for turn in range(1, 4):
                key = (session, turn)
                for block in [voice] * 15 + [silence] * 100:
                    coordinator.route(audio.push_audio(block, key=key))
                    if audio.active_turn != key:
                        break
            assert coordinator.is_closed
            summary = dialogue.store.get(session)
        assert announced == [session]
        handoff_ev = next(e for e in events if e.get("type") == "handoff")
        assert handoff_ev["status"] == "not_shared"
        assert "fields" not in handoff_ev

        server = create_doctor_summary_server(store, host="127.0.0.1", port=0)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f"http://127.0.0.1:{port}/api/handoff/{summary['summary_id']}"
            with urllib.request.urlopen(url, timeout=3) as resp:
                unshared = json.loads(resp.read().decode("utf-8"))
            assert unshared["status"] == "not_shared"
            assert "fields" not in unshared

            assert store.authorize_handoff(summary["summary_id"], summary["revision"])
            with urllib.request.urlopen(url, timeout=3) as resp:
                shared = json.loads(resp.read().decode("utf-8"))
            assert shared["status"] == "shared"
            assert shared["summary_id"] == summary["summary_id"]
            assert shared["revision"] == summary["revision"]
            assert shared["fields"]["chief_complaint"]["value"] == "咳嗽"
            assert shared["fields"]["duration"]["value"] == "三天"
            assert shared["fields"]["current_medication"]["value"] == "没有吃药"
        finally:
            server.shutdown()
            server.server_close()
    finally:
        store.close()
