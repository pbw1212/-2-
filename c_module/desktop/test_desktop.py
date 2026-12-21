"""Continuous tasks, speaker ambiguity and consent across E's HTTP views."""
from contextlib import closing
import json
from threading import Thread
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.request import Request, urlopen

import numpy as np

from a_module.module_a.stage2.runtime import Stage2A
from c_module.desktop.clinic_ui import CurrentHandoffs
from c_module.desktop.continuous_ui import ContinuousUI
from c_module.desktop.replay import ContinuousCoordinator
from c_module.desktop.side_channels import DAnalyser
from c_module.dialog import DialogService
from e_module.audio_player import MockAudioPlayer
from e_module.doctor_summary_app import create_doctor_summary_server
from e_module.e_service import EModuleService
from e_module.multimodal_app import create_multimodal_server
from integration.coordinator import _LightweightMockSynthesizer
from integration.tests.test_stage2_previsit import ReplayRecognizer, ReplayWake


def request(server, path, payload=None):
    data = json.dumps(payload).encode() if payload else None
    with urlopen(Request(f"http://127.0.0.1:{server.server_port}{path}", data=data), timeout=10) as response:
        return json.load(response)


def test_multi_patient_and_continuous_ui(tmp_path):
    path = tmp_path / "handoff.sqlite"
    runtime = ContinuousUI(db_path=path, lazy_models=True)
    store = CurrentHandoffs(path)
    ui = create_multimodal_server(runtime, port=0)
    doctor = create_doctor_summary_server(store, port=0)
    for server in (ui, doctor):
        Thread(target=server.serve_forever, daemon=True).start()

    def say(text="", action="user_utterance"):
        return request(ui, "/api/patient/action", {"action": action, "text": text})

    try:
        assert "用药" in request(ui, "/api/patient/state")["reply_text"]
        assert "没吃药" in say("我这两天牙有点疼没吃药不知道挂哪个科")["reply_text"]
        assert say("auto_share", "confirm")["awaiting_handoff"]
        assert request(doctor, "/api/latest")["status"] == "not_shared"
        say("同")
        assert "fields" not in request(ui, "/api/latest")
        say("我同意")
        first = request(doctor, "/api/latest")
        assert first["fields"]["chief_complaint"]["value"] == "牙疼"
        say("我要挂口腔科明天下午")
        assert "REG-" in say("对")["reply_text"]
        say("开始预问诊")
        say("我的头有点痛三天没吃药")
        assert say("对")["awaiting_handoff"]
        for server in (doctor, ui):
            latest = request(server, "/api/latest")
            assert latest["status"] == "not_shared" and "fields" not in latest
            assert latest["summary_id"] != first["summary_id"]
        say("同意")
        second = request(ui, "/api/latest")
        assert second["fields"]["chief_complaint"]["value"] == "头痛"
        assert second["summary_id"] == latest["summary_id"]
        assert say("结束")["session_closed"]
        assert "挂号" in say(action="reset_session")["reply_text"]
        assert request(doctor, "/api/latest") == {"status": "not_found"}
        say("我不知道挂哪个科牙疼两天没吃药")
        say("对")
        say("不同意")
        assert request(doctor, "/api/latest")["status"] == "not_shared"
        assert request(doctor, "/api/handoff/" + first["summary_id"])["status"] == "shared"
    finally:
        for server in (doctor, ui):
            server.shutdown()
            server.server_close()
        store.close()
        runtime.close()


def test_continuous_tasks_publish_only_their_own_revision_and_gate_once(tmp_path):
    turns = (
        "挂号登记", "需要", "我这几天牙有点疼", "我没有吃药", "对", "不同意",
        "对", "明天下午", "对", "开始预问诊", "我的头有点痛三天，没吃药", "确认",
        "改为四天", "对", "同意", "复诊去哪里签到", "不用了谢谢",
    )
    recognizer = ReplayRecognizer(turns)
    audio = Stage2A(recognizer, ReplayWake())
    player = MockAudioPlayer()
    playback = EModuleService(_LightweightMockSynthesizer(), player, work_dir=tmp_path / "play")
    events = []
    voice = np.full((320, 1), .2, dtype=np.float32)
    silence = np.zeros_like(voice)
    with closing(CurrentHandoffs(tmp_path / "handoff.sqlite")) as store, DialogService(
        db_path=tmp_path / "clinic.sqlite", phase3=True, unified_services=True,
        continuous=True, reference_date="2026-12-13",
    ) as service:
        coordinator = ContinuousCoordinator(audio, service, playback, events.append, handoff_store=store)
        coordinator.start()
        sid = coordinator.session_id
        for turn in range(1, len(turns) + 1):
            key = sid, turn
            assert audio.active_turn == key
            if turn == 13:
                player.fail_next_count = 1
            for block in [voice] * 15 + [silence] * 120:
                coordinator.route(audio.push_audio(block, key=key))
                if audio.active_turn != key:
                    break
            if turn == 6:
                first = service.latest_summary(sid)
                assert first["fields"]["chief_complaint"]["value"] == "牙疼"
                assert store.read_handoff(first["summary_id"])["status"] == "not_shared"
            if turn == 14:
                second = service.latest_summary(sid)
                assert store.read_handoff(second["summary_id"])["status"] == "not_shared"
        assert coordinator.is_closed
        assert first["summary_id"] != second["summary_id"]
        assert "fields" not in store.read_handoff(first["summary_id"])
        assert store.read_handoff(second["summary_id"])["fields"]["duration"]["value"] == "四天"
        assert service.registration.store.count_registrations() == 1
        assert [e["turn_id"] for e in events if e.get("event") == "LISTEN_START"] == list(range(1, len(turns)+1))
        proof = service.store.confirmation(second["session_id"])
        retry, = [e for e in events if e.get("payload", {}).get("action") == "retry_playback"]
        assert proof["reply_id"] == retry["payload"]["reply_id"]


def test_d_voice_tie_is_not_a_selected_profile():
    analyser = DAnalyser()
    analyser.matcher = Mock()
    analyser.matcher.match.return_value = {
        "profile_id": "p001", "match_status": "matched", "similarity": .94,
        "voiced_ms": 1500, "candidates": [{"similarity": .94}, {"similarity": .93}],
    }
    ready = SimpleNamespace(session_id="s", turn_id=9, sample_rate_hz=16000)
    with patch("c_module.desktop.side_channels.load_audio", return_value=np.zeros(16000, dtype=np.float32)):
        profile, _ = analyser(ready)
    assert profile["payload"]["match_status"] == "ambiguous"
    assert profile["payload"]["profile_id"] is None
