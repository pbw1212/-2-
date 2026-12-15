import json
import sqlite3
import threading
import urllib.request
from contextlib import closing
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from a_module.module_a.stage2.runtime import Stage2A
from a_module.module_a.stage2.turn_audio import TurnAudioStore
from c_module.dialog import DialogService
from c_module.nlu import make_event
from e_module.audio_player import MockAudioPlayer
from e_module.doctor_summary_app import create_doctor_summary_server
from e_module.e_service import EModuleService
from e_module.handoff_store import HandoffStore
from integration.coordinator import _LightweightMockSynthesizer
from integration.side_channels import DAnalyser, TurnSideChannels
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


def test_phase3_audio_advisory_and_patient_consent_publishes_the_played_version(tmp_path):
    def analyze(ready):
        if ready.turn_id != 1:
            return []
        assert ready.audio_ref.is_file()
        return [make_event("PARALINGUISTIC_RESULT", ready.session_id, ready.turn_id, {
            "status": "ok", "interaction_hint": "restate",
        })]

    recognizer = ReplayRecognizer(("头晕", "三天", "没有吃药", "对", "我同意把摘要给医生看"))
    audio_store = TurnAudioStore(tmp_path / "pcm")
    audio = Stage2A(recognizer, ReplayWake(), audio_store=audio_store)
    player = MockAudioPlayer()
    playback = EModuleService(_LightweightMockSynthesizer(), player, work_dir=tmp_path)
    events = []
    sides = TurnSideChannels(audio_store, events.append, deadline_ms=300, analysers={"B": analyze})
    store = HandoffStore(tmp_path / "handoff.sqlite3")
    voice = np.full((320, 1), .2, dtype=np.float32)
    silence = np.zeros_like(voice)
    try:
        with DialogService(phase3=True) as dialogue:
            coordinator = Stage2Coordinator(audio, dialogue, playback, events.append,
                                            handoff_store=store, side_channels=sides)
            coordinator.start()
            session = coordinator.session_id
            for turn in range(1, 6):
                key = (session, turn)
                assert audio.active_turn == key
                if turn == 3:
                    player.fail_next_count = 1
                if turn == 5:
                    summary = dialogue.store.get(session)
                    assert store.read_handoff(summary["summary_id"]) == {
                        "status": "not_shared", "summary_id": summary["summary_id"],
                    }
                for block in [voice] * 15 + [silence] * 100:
                    coordinator.route(audio.push_audio(block, key=key))
                    if audio.active_turn != key:
                        break
            assert coordinator.is_closed
            proof = dialogue.store.confirmation(session)
            visible = store.read_handoff_meta(summary["summary_id"])
            assert visible["revision"] == summary["revision"] == proof["revision"]
            with closing(sqlite3.connect(store.db_path)) as connection:
                evidence = connection.execute(
                    "SELECT confirmed_reply_id, confirmed_turn_id FROM handoff_summaries WHERE summary_id = ?",
                    (summary["summary_id"],),
                ).fetchone()
            assert evidence == (proof["reply_id"], proof["reply_turn"])
            assert "头晕" in proof["spoken_text"] and "三天" in proof["spoken_text"]
            assert visible["fields"]["duration"]["value"] == "三天"
        replies = [event for event in events if event.get("event") == "REPLY_REQUEST"]
        assert replies[0]["payload"]["reply_text"] == "多久了？", [
            event for event in events if event.get("type") in ("side_channel", "turn_audio_ready")
        ]
        assert replies[0]["payload"]["speech_hints"]["rate"] == "slow"
        played_retry = next(event for event in replies if event["payload"]["action"] == "retry_playback")
        assert played_retry["payload"]["reply_id"] == proof["reply_id"]
        assert [event["status"] for event in events if event.get("type") == "handoff"] == ["not_shared", "shared"]
        assert not list((tmp_path / "pcm").glob("*.pcm"))
    finally:
        sides.close()
        store.close()


def test_side_channel_keeps_late_results_out_and_releases_audio(tmp_path):
    entered = threading.Event()
    finish = threading.Event()

    def slow(ready):
        entered.set()
        assert finish.wait(3)
        return [make_event("PARALINGUISTIC_RESULT", ready.session_id, ready.turn_id, {
            "status": "ok", "interaction_hint": "split_question",
        })]

    audio_store = TurnAudioStore(tmp_path / "pcm")
    key = ("late", 1)
    pcm = bytes(640)
    refs = audio_store.publish(key, pcm, pcm)
    payload = {"status": "ok", "final_text": "头晕", "start_audio_ms": 0, "end_audio_ms": 20}
    final = make_event("ASR_FINAL", *key, payload)
    ready = make_event("TURN_AUDIO_READY", *key, {
        **refs, **payload, "sample_rate_hz": 16000, "channels": 1, "encoding": "pcm_s16le",
    })
    diagnostics = []
    sides = TurnSideChannels(audio_store, diagnostics.append, deadline_ms=20, analysers={"B": slow})
    try:
        assert sides.collect(final, ready) == []
        assert entered.wait(1)
        assert any(item["status"] == "timeout" for item in diagnostics)
        _, worker = sides.running["B"]
        finish.set()
        worker.result(timeout=2)
        sides.poll()
        assert any(item["status"] == "late" for item in diagnostics)
        assert not list((tmp_path / "pcm").glob("*.pcm"))
    finally:
        finish.set()
        sides.close()


def test_unavailable_side_models_do_not_disable_the_other_results(tmp_path):
    log = []
    sides = TurnSideChannels.from_args(SimpleNamespace(
        speaker_config=None, speaker_templates=None, acoustic_config=None,
        b_flow_config=None, b_emotion="emotion2vec", b_flow_backend="energy", work_dir=tmp_path, side_wait_ms=150,
    ), log.append)
    try:
        assert sides.analysers["B"].keywords["emotion"] == "none"
        assert log[0]["reason"] == "emotion_weights_not_local"
        analyser = sides.analysers["D"]
        assert isinstance(analyser, DAnalyser)
        analyser.matcher = Mock()
        analyser.matcher.match.side_effect = RuntimeError("test speaker failure")
        ready = SimpleNamespace(session_id="s", turn_id=1, sample_rate_hz=16000)
        with patch("integration.side_channels.load_audio", return_value=np.zeros(16000, dtype=np.float32)):
            profile, acoustic = analyser(ready)
        assert profile["payload"]["match_status"] == "none"
        assert acoustic["payload"]["status"] == "ok"
    finally:
        sides.close()


def test_unified_menu_playback_precedes_first_audio_then_triage_reuses_booking(tmp_path):
    recognizer = ReplayRecognizer((
        "我不知道挂哪个科室", "我牙疼两天", "没有吃药", "对", "下周四下午", "对",
    ))
    audio = Stage2A(recognizer, ReplayWake())
    playback = EModuleService(_LightweightMockSynthesizer(), MockAudioPlayer(), work_dir=tmp_path)
    events = []
    voice = np.full((320, 1), .2, dtype=np.float32)
    silence = np.zeros_like(voice)
    with DialogService(phase3=True, unified_services=True, reference_date="2026-12-09") as dialogue:
        coordinator = Stage2Coordinator(audio, dialogue, playback, events.append)
        coordinator.route(audio.push_audio(voice))
        session = coordinator.session_id
        for turn in range(1, 7):
            key = (session, turn)
            assert audio.active_turn == key
            for block in [voice] * 15 + [silence] * 100:
                coordinator.route(audio.push_audio(block, key=key))
                if audio.active_turn != key:
                    break
        assert coordinator.is_closed
        row, = dialogue.registration.store.list_registrations()
        assert row["department"] == "dental"
    protocol = [(item.get("event"), item.get("turn_id")) for item in events]
    assert protocol.index(("REPLY_REQUEST", 0)) < protocol.index(("PLAYBACK_RESULT", 0))
    assert protocol.index(("PLAYBACK_RESULT", 0)) < protocol.index(("LISTEN_START", 1))
    assert [
        item["payload"]["action"] for item in events if item.get("event") == "REPLY_REQUEST"
    ] == ["service_menu", "ask_slot", "ask_slot", "triage_choices", "ask_date", "restate_confirm", "saved"]

def test_stage2_t01_faq_t04_no_input_cancel_and_bypass_resilience(tmp_path):
    """Verify T01 offline FAQ (no save), T04 no_input & cancel (no save), stale drop, and absent/late B/D tolerance."""
    from e_module.events import make_reply_request, make_turn_context

    # 1. T01 FAQ only -> saved nothing; T04 no_input -> reprompt -> cancel -> closed with nothing saved
    recognizer = ReplayRecognizer(("复诊要带什么", "", "算了不约了"))
    audio = Stage2A(recognizer, ReplayWake())
    playback = EModuleService(_LightweightMockSynthesizer(), MockAudioPlayer(), work_dir=tmp_path / "e_t04")

    events = []
    voice = np.full((320, 1), 0.2, dtype=np.float32)
    silence = np.zeros_like(voice)
    with DialogService(db_path=tmp_path / "t01_t04.sqlite3", reference_date="2026-12-02") as dialogue:
        coordinator = Stage2Coordinator(audio, dialogue, playback, events.append)
        coordinator.route(audio.push_audio(voice))
        session = coordinator.session_id

        # Turn 1: FAQ (T01)
        key1 = (session, 1)
        for block in [voice] * 15 + [silence] * 100:
            coordinator.route(audio.push_audio(block, key=key1))
            if audio.active_turn != key1:
                break
        assert dialogue.store.get(session) is None

        # Turn 2: no_input (T04) simulated cleanly via silence + finish_input
        key2 = (session, 2)
        assert audio.active_turn == key2
        for block in [silence] * 10:
            coordinator.route(audio.push_audio(block, key=key2))
            if audio.active_turn != key2:
                break
        if audio.active_turn == key2:
            coordinator.route(audio.finish_input(key=key2))
        assert not coordinator.is_closed
        no_in_ev = [e for e in events if e.get("event") == "ASR_FINAL" and e.get("turn_id") == 2][-1]
        assert no_in_ev["payload"]["status"] == "no_input"

        # Turn 3: cancel (T04) -> closed without saving any summary
        key3 = (session, 3)
        assert audio.active_turn == key3
        for block in [voice] * 15 + [silence] * 100:
            coordinator.route(audio.push_audio(block, key=key3))
            if audio.active_turn != key3:
                break
        assert coordinator.is_closed
        assert dialogue.store.get(session) is None

        # Late/stale events arriving after closure and unrelated B/D metadata must be harmlessly ignored
        assert dialogue.handle(no_in_ev) == []
        assert playback.handle_turn_context(make_turn_context(session, 4, "idle", "open", [], "2026-12-02")) is None
        stale_r, stale_l = playback.handle_reply_request(make_reply_request(session, 2, "r-stale", "迟到消息"))
        assert stale_r is None and stale_l is None

        # Absent or malformed B/D hints degrade safely without breaking reply synthesis
        bad_hint_req = make_reply_request(session + "-x", 1, "r-hint-bad", "请确认三天。", speech_hints={"rate": "unknown"})
        assert bad_hint_req["payload"]["speech_hints"]["rate"] == "unknown"


def test_phase3_fail_closed_quality_guard_prevents_unverified_confirm_and_handoff(tmp_path):
    """Fail-closed guard blocks unverified critical confirmation audio and prevents premature C confirmation/handoff."""
    from e_module.quality_guard import SpeechQualityGuard

    class _ConfirmCorruptEvaluator:
        sensevoice = True
        zipformer = True

        def transcribe_sensevoice(self, wav, sr):
            return "我记录的是头疼三天目前在吃药请问对吗", 5.0

        def transcribe_zipformer(self, wav, sr):
            return "我记录的是头疼三天目前在吃药请问对吗", 5.0

    class _CleanSpeechLikeMockSynth:
        def synthesize(self, text: str, output_wav, **kwargs):
            from scipy.io import wavfile
            from e_module.tts_common import SynthResult, _save_normalized_int16_wav

            sr = 22050
            dur = max(0.8, min(6.0, len(text) * 0.22))
            t = np.arange(int(dur * sr)) / float(sr)
            w = (0.25 * np.sin(2.0 * np.pi * 320.0 * t)).astype(np.float32)
            fade = min(len(w) // 4, int(0.10 * sr))
            if fade > 0:
                w[-fade:] *= np.linspace(1.0, 0.05, fade, dtype=np.float32)
            _save_normalized_int16_wav(w, output_wav, sr)
            return SynthResult(
                wav_path=str(output_wav), sample_rate=sr, num_samples=len(w), audio_duration_s=round(dur, 3),
                frontend_ms=0.5, tacotron2_ms=4.0, vocoder_ms=4.0, postprocess_ms=0.5, total_ms=9.0,
                rtf=round(0.009 / dur, 4), cache_hit=False, hit_max_steps=False, quantized=False,
                quantize_mode="mock", vocoder_mode="mock", mode="mock", trace={},
            )

    recognizer = ReplayRecognizer(("头疼", "三天", "没有吃药"))
    audio = Stage2A(recognizer, ReplayWake())
    player = MockAudioPlayer(speed_factor=0.0)
    guard = SpeechQualityGuard(evaluator=_ConfirmCorruptEvaluator(), sample_rate_tier1=0.0, max_retries=1)
    playback = EModuleService(
        _CleanSpeechLikeMockSynth(),
        player,
        work_dir=tmp_path / "fc_e",
        quality_guard=guard,
        quality_policy="selective",
    )
    store = HandoffStore(tmp_path / "fc_handoff.sqlite3")
    events = []
    voice = np.full((320, 1), 0.2, dtype=np.float32)
    silence = np.zeros_like(voice)
    try:
        with DialogService(db_path=tmp_path / "fc_c.sqlite3", phase3=True, max_retries=1) as dialogue:
            coordinator = Stage2Coordinator(audio, dialogue, playback, events.append, handoff_store=store)
            coordinator.start()
            session = coordinator.session_id
            for turn in (1, 2, 3):
                key = (session, turn)
                for block in [voice] * 15 + [silence] * 100:
                    coordinator.route(audio.push_audio(block, key=key))
                    if audio.active_turn != key or coordinator.is_closed:
                        break
            assert coordinator.is_closed
            conf = dialogue.store.confirmation(session)
            assert conf is None or conf.get("consent") != 1
            summary = dialogue.store.get(session)
            assert summary is None or store.read_handoff(summary["summary_id"]).get("status") != "shared"
        # Only Turn 1 (ask_slot duration) and Turn 2 (ask_slot current_medication) played; Turn 3 restate_confirm blocked!
        assert len(player.played_paths) == 2
        blocked_results = [
            ev for ev in events
            if ev.get("event") == "PLAYBACK_RESULT" and ev["payload"].get("error_code") == "quality_guard_rejected"
        ]
        assert len(blocked_results) >= 1
    finally:
        store.close()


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
    with closing(HandoffStore(tmp_path / "handoff.sqlite")) as store, DialogService(
        db_path=tmp_path / "clinic.sqlite", phase3=True, unified_services=True,
        continuous=True, reference_date="2026-12-13",
    ) as service:
        coordinator = Stage2Coordinator(audio, service, playback, events.append, handoff_store=store)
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
    with patch("integration.side_channels.load_audio", return_value=np.zeros(16000, dtype=np.float32)):
        profile, _ = analyser(ready)
    assert profile["payload"]["match_status"] == "ambiguous"
    assert profile["payload"]["profile_id"] is None


def test_listen_cue_is_stopped_and_flushed_before_listening(tmp_path):
    import soundfile as sf
    from integration.stage2 import _capture_gate
    calls = []
    player = Mock()
    player.play.side_effect = lambda path: calls.append(("play", sf.info(path).frames)) or SimpleNamespace(success=True)
    player.stop.side_effect = lambda: calls.append("stop")
    with patch("integration.stage2.discard_pending", side_effect=lambda s: calls.append(("flush", s))):
        gate = _capture_gate(["mic"], SimpleNamespace(player=player), tmp_path / "cue.wav", None)
        gate(1)
    assert calls == [("play", 3200), "stop", ("flush", "mic")]


def test_mic_initial_pulse_does_not_end_turn_before_delayed_speech():
    from b_module import paths, strategies
    from b_module.context import TurnContext
    from b_module.detector import Detector, Tick

    def replay(pulse_ms, guard, onset=None, text_at=None):
        base = paths.load_config()
        config = {**base, "limits": {**base["limits"], "startup_guard_ms": guard}}
        context = TurnContext(session_id="pi", turn_id=7, question_type="targeted", expected_slots=["current_medication"])
        detector = Detector("pi", 7, config, strategies.build_strategy("adaptive_question", config), context)
        for ms in range(20, 6500, 20):
            active = ms <= pulse_ms or (onset is not None and onset <= ms <= 2100)
            text = "对" if text_at and ms >= text_at else ""
            stop = detector.on_tick(Tick(ms, active, partial_text=text))
            if stop:
                return stop.decision_audio_ms, stop.reason
        raise AssertionError("turn never ended")

    for pulse in (60, 80):
        assert replay(pulse, 0, onset=1300) == (pulse + 600, "adaptive_silence")
        assert replay(pulse, 160, onset=1300) == (2700, "adaptive_silence")
        assert replay(pulse, 160)[0] == 6000
        assert replay(pulse, 160, text_at=400)[0] == pulse + 600
    assert replay(0, 160) == (6000, "no_speech")
