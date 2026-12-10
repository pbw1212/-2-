import tempfile
import unittest
from pathlib import Path

from c_module.dialog import DialogService
from c_module.nlu import make_event


class Conversation:
    def __init__(self, service, session):
        self.service = service
        self.session = session
        self.turn = service.start_session(session)[0]["turn_id"]

    def side(self, name, payload, *, turn=None, session=None):
        return self.service.handle(make_event(name, session or self.session, turn or self.turn, payload))

    def asr(self, text, *, turn=None):
        return self.side("ASR_FINAL", {"status": "ok", "final_text": text}, turn=turn)

    def ack(self, reply, *, failed=False):
        outputs = self.side("PLAYBACK_RESULT", {
            "status": "failed" if failed else "completed",
            "reply_id": reply["payload"]["reply_id"],
            **({"error_code": "device_error:test"} if failed else {}),
        }, turn=reply["turn_id"])
        if outputs and outputs[0]["event"] == "TURN_CONTEXT":
            self.turn = outputs[0]["turn_id"]
        return outputs

    def say(self, text, *, ack=True):
        reply, = self.asr(text)
        if ack:
            self.ack(reply)
        return reply["payload"]

    def identify(self, name):
        first = self.say("我是" + name)
        assert first["action"] == "ask_identity"
        return self.say("是我")


class Phase3Tests(unittest.TestCase):
    def open_service(self, **kwargs):
        return self.enterContext(DialogService(phase3=True, reference_date="2026-12-09", **kwargs))

    def test_low_score_and_other_session_do_not_bind_then_oral_confirmation_works(self):
        service = self.open_service()
        chat = Conversation(service, "low")
        chat.side("PROFILE_SUGGESTION", {"match_status": "matched", "profile_id": "p001"}, session="other")
        chat.side("PROFILE_SUGGESTION", {"match_status": "low_score", "profile_id": "p001"})
        first = chat.say("查上次用药")
        self.assertIn("先说使用档案", first["reply_text"])
        self.assertIsNone(service.sessions[chat.session].phase3.profile_id)
        self.assertEqual(chat.say("使用档案")["action"], "ask_profile_name")
        self.assertEqual(chat.say("王秀英")["action"], "ask_identity")
        self.assertIsNone(service.sessions[chat.session].phase3.profile_id)
        chat.say("是我")
        self.assertEqual(service.sessions[chat.session].phase3.profile_id, "p001")

    def test_confirmed_history_persists_across_restart_and_current_report_takes_precedence(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "previsit.sqlite3"
        with DialogService(db_path=path, phase3=True) as first:
            chat = Conversation(first, "first")
            chat.identify("王秀英")
            chat.say("我头晕两天，吃了布洛芬")
            chat.say("对")
            chat.say("不交接")

        service = self.open_service(db_path=path)
        second = Conversation(service, "second")
        second.identify("王秀英")
        self.assertIn("布洛芬", second.say("查上次用药")["reply_text"])
        second.say("头晕三天")
        self.assertIn("沿用上次确认", second.say("用药跟上次一样")["reply_text"])
        self.assertEqual(service.sessions[second.session].fields["current_medication"].source, "confirmed_history")
        self.assertIn("没吃药", second.say("这次没吃药")["reply_text"])
        fields = service.sessions[second.session].fields
        self.assertEqual((fields["current_medication"].source, fields["current_medication"].status),
                         ("self_report", "denied"))
        second.say("切换档案")
        second.say("刘志强")
        second.say("是我")
        self.assertFalse(service.sessions[second.session].fields)
        self.assertNotIn("布洛芬", second.say("查上次用药")["reply_text"])
        second.say("退出档案")
        self.assertIsNone(service.sessions[second.session].phase3.profile_id)

    def test_preference_filters_ranking_current_override_and_conflict(self):
        service = self.open_service()
        chat = Conversation(service, "owner")
        chat.identify("王秀英")
        self.assertIn("周二", chat.say("推荐康复科的复诊选项")["reply_text"])
        chat.say("记住以后周二不便，最好是李医生")
        self.assertIn("避开周二", chat.say("查看我的偏好")["reply_text"])
        self.assertIn("周五下午，李医生", chat.say("推荐康复科的复诊选项")["reply_text"])
        self.assertIn("周二", chat.say("这次只有周二有空")["reply_text"])
        self.assertEqual(chat.say("推荐康复科，只有周三有空")["action"], "option_conflict")
        self.assertIn("周五", chat.say("周五")["reply_text"])
        chat.say("修改偏好，以后最好周四")
        self.assertNotIn("避开周二", chat.say("查看我的偏好")["reply_text"])
        chat.say("清除医生偏好")
        self.assertNotIn("李医生", chat.say("查看我的偏好")["reply_text"])
        other = Conversation(service, "other")
        other.identify("刘志强")
        self.assertIn("还没有", other.say("查看我的偏好")["reply_text"])
        self.assertIn("王医生", other.say("推荐骨科的复诊选项，必须电梯可达")["reply_text"])

    def test_matched_profile_replays_deferred_option_request_after_confirmation(self):
        service = self.open_service()
        chat = Conversation(service, "deferred")
        chat.side("PROFILE_SUGGESTION", {"match_status": "matched", "profile_id": "p002"})
        self.assertEqual(chat.say("推荐骨科复诊选项")["action"], "ask_identity")
        self.assertIn("王医生", chat.say("是我")["reply_text"])

    def test_new_voice_candidate_requires_confirmation_and_discards_previous_draft_on_switch(self):
        service = self.open_service()
        chat = Conversation(service, "voice-switch")
        chat.identify("王秀英")
        chat.say("我咳嗽两天")
        chat.side("PROFILE_SUGGESTION", {"match_status": "matched", "profile_id": "p002"})
        self.assertEqual(chat.say("我头晕三天")["action"], "ask_identity")
        self.assertEqual(service.sessions[chat.session].phase3.profile_id, "p001")
        chat.say("是我")
        state = service.sessions[chat.session]
        self.assertEqual(state.phase3.profile_id, "p002")
        self.assertEqual(state.fields["chief_complaint"].value, "头晕")
        self.assertEqual(state.fields["duration"].value, "三天")
        self.assertNotIn("咳嗽", repr(state.fields))

    def test_confirmed_booking_becomes_last_doctor_for_this_profile(self):
        service = self.open_service()
        booking = Conversation(service, "booking")
        booking.identify("王秀英")
        self.assertEqual(booking.say("我想约康复科李医生，下周四下午")["action"], "restate_confirm")
        self.assertEqual(booking.say("对")["action"], "saved")
        diagnosis = Conversation(service, "diagnosis")
        diagnosis.identify("王秀英")
        self.assertIn("上次是李医生", diagnosis.say("上次是哪位医生")["reply_text"])
        self.assertIn("王医生", diagnosis.say("推荐骨科的复诊选项")["reply_text"])

    def test_profile_feature_toggle_and_distinct_recommendations(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        path = root / "compare.sqlite3"
        with DialogService(db_path=path, phase3=True) as enabled:
            chat = Conversation(enabled, "enabled")
            chat.identify("王秀英")
            chat.say("记住以后周二不方便，必须电梯可达")
            self.assertIn("周四", chat.say("推荐康复科的复诊选项")["reply_text"])
        disabled = self.open_service(db_path=path, profile_features=False)
        without = Conversation(disabled, "disabled")
        self.assertIn("关闭了档案", without.say("我是王秀英")["reply_text"])
        self.assertIn("周二", without.say("推荐康复科的复诊选项")["reply_text"])

    def test_same_turn_sides_change_questions_and_save_only_verified_sounds(self):
        service = self.open_service()
        chat = Conversation(service, "side")
        chat.side("PROFILE_SUGGESTION", {"match_status": "matched", "profile_id": "p001"})
        chat.side("PARALINGUISTIC_RESULT", {"status": "ok", "interaction_hint": "split_question"})
        chat.side("ACOUSTIC_EVENT_RESULT", {"status": "ok", "events": [
            {"label": "cough"}, {"label": "throat_clear"},
        ]})
        self.assertEqual(chat.say("头晕三天")["action"], "ask_identity")
        self.assertIn("咳嗽声", chat.say("是我")["reply_text"])
        self.assertIn("清嗓声", chat.say("是我咳的")["reply_text"])
        self.assertEqual(chat.say("是旁边的人")["reply_text"], "这次用药了吗？")
        self.assertEqual(chat.say("吃了布洛芬")["reply_text"], "最近有换药或停药吗？")
        chat.side("PARALINGUISTIC_RESULT", {"status": "ok", "interaction_hint": "restate"}, turn=1)
        self.assertEqual(chat.say("没换")["speech_hints"]["rate"], "normal")
        self.assertEqual(chat.say("对")["action"], "ask_handoff")
        chat.say("不同意")
        fields = service.store.get(chat.session)["fields"]
        self.assertEqual(fields["acoustic_events"]["value"], "咳嗽")
        self.assertEqual(fields["medication_change"]["status"], "denied")
        self.assertEqual(service.store.confirmation(chat.session)["consent"], 0)

    def test_consent_uses_current_revision_after_edit_and_matching_playback(self):
        service = self.open_service()
        chat = Conversation(service, "consent")
        chat.say("头晕两天，没有用药")
        chat.say("对")
        old = service.store.get(chat.session)
        self.assertIsNone(service.store.confirmation(chat.session)["consent"])
        restate, = chat.asr("改成三天")
        retry, = chat.ack(restate, failed=True)
        self.assertEqual(chat.ack(restate), [])
        self.assertEqual(chat.asr("对", turn=chat.turn + 1), [])
        chat.ack(retry)
        offer, = chat.asr("对")
        self.assertEqual(chat.asr("我同意交接", turn=chat.turn + 1), [])
        chat.ack(offer)
        self.assertEqual(chat.say("我同意交接")["action"], "handoff_authorized")
        current = service.store.get(chat.session)
        proof = service.store.confirmation(chat.session)
        self.assertEqual(old["summary_id"], current["summary_id"])
        self.assertGreater(current["revision"], old["revision"])
        self.assertEqual(current["fields"]["duration"]["value"], "三天")
        self.assertEqual((proof["consent"], proof["revision"], proof["reply_id"]),
                         (1, current["revision"], retry["payload"]["reply_id"]))
        self.assertEqual(proof["answer_turn"], proof["reply_turn"] + 1)
        self.assertGreater(proof["consent_turn"], proof["answer_turn"])


if __name__ == "__main__":
    unittest.main()
