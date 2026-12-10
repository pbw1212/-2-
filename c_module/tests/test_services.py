import json
import unittest
from unittest.mock import Mock, patch

from c_module.dialog import DialogService
from c_module.nlu import make_event
from c_module.previsit import FieldValue
from c_module.service_model import LocalServiceModel
from c_module.summary_store import Confirmation


class Chat:
    def __init__(self, service, session):
        self.service, self.session, self.turn = service, session, 0
        self.opening, = service.start_session(session)

    def side(self, name, payload, *, turn=None, session=None):
        return self.service.handle(make_event(name, session or self.session, self.turn if turn is None else turn, payload))

    def ack(self, reply, *, error=False):
        events = self.side("PLAYBACK_RESULT", {
            "reply_id": reply["payload"]["reply_id"], "status": "failed" if error else "completed",
            **({"error_code": "device_error:test"} if error else {}),
        }, turn=reply["turn_id"])
        if events and events[0]["event"] == "TURN_CONTEXT":
            self.turn = events[0]["turn_id"]
        return events

    def say(self, text, *, status="ok"):
        reply, = self.side("ASR_FINAL", {"status": status, "final_text": text})
        self.ack(reply)
        return reply["payload"]


class UnifiedServiceTests(unittest.TestCase):
    def start(self, session="test", *, model=None, opening=True):
        service = self.enterContext(DialogService(phase3=True, unified_services=True, service_model=model,
                                                  reference_date="2026-12-09"))
        chat = Chat(service, session)
        if opening:
            chat.ack(chat.opening)
        return service, chat

    @staticmethod
    def seed(service, profile, doctor_symptom, drug):
        service.store.save(
            "past-" + profile, 2, {"chief_complaint": FieldValue(doctor_symptom, doctor_symptom),
                                  "duration": FieldValue("两天", "两天"),
                                  "current_medication": FieldValue(drug, "吃了" + drug)},
            profile_id=profile, confirmation=Confirmation(2, "past-reply", 3, 4, "复述既往摘要"),
        )

    def test_menu_waits_for_playback_retry_and_silence_never_opens_previsit(self):
        service, chat = self.start(opening=False)
        self.assertEqual((chat.opening["turn_id"], chat.opening["payload"]["action"]), (0, "service_menu"))
        for label in ("就医流程", "用药记录", "上次复诊", "预问诊或挂号"):
            self.assertIn(label, chat.opening["payload"]["reply_text"])
        self.assertEqual(chat.side("ASR_FINAL", {"status": "ok", "final_text": "头痛"}, turn=1), [])
        retry, = chat.ack(chat.opening, error=True)
        self.assertEqual(chat.ack(chat.opening), [])
        self.assertEqual(chat.ack(retry)[0]["turn_id"], 1)
        quiet = chat.say(None, status="no_input")
        self.assertEqual(quiet["action"], "service_menu")
        self.assertEqual(service.sessions[chat.session].mode, "idle")
        self.assertFalse(service.sessions[chat.session].fields)

    def test_clear_routes_bypass_model_and_generic_input_can_clarify(self):
        model = Mock()
        model.classify.return_value = "care"
        service, chat = self.start(model=model)
        self.assertIn("一层", chat.say("复诊去哪里签到？")["reply_text"])
        model.classify.assert_not_called()
        response = chat.say("我是来看病的")
        self.assertEqual(response["action"], "clarify_service")
        self.assertEqual(service.sessions[chat.session].mode, "idle")
        model.classify.assert_called_once()
        self.assertEqual(chat.say("第二项")["action"], "ask_department_or_symptoms")

    def test_service_model_routes_unrecognized_intent_without_database_access(self):
        model = Mock()
        model.classify.return_value = "medication"
        service, chat = self.start(model=model)
        self.assertEqual(chat.say("我想看看以前那张药的东西")["action"], "service_ask_name")
        self.assertIsNone(service.sessions[chat.session].phase3.profile_id)
        self.assertFalse(service.sessions[chat.session].fields)

    def test_model_care_choice_asks_before_entering_previsit(self):
        model = Mock()
        model.classify.return_value = "care"
        service, chat = self.start(model=model)
        self.assertEqual(chat.say("我那个事情还没办完")["action"], "ask_care_choice")
        self.assertEqual(service.sessions[chat.session].mode, "idle")
        self.assertEqual(chat.say("开始预问诊")["action"], "ask_slot")

    def test_medication_query_verifies_oral_name_or_voice_candidate_before_reading(self):
        service, chat = self.start()
        self.seed(service, "p001", "头晕", "布洛芬")
        self.seed(service, "p002", "头痛", "阿司匹林")
        self.assertEqual(chat.say("我上次吃了什么药")["action"], "service_ask_name")
        proposed = chat.say("我叫王秀英")
        self.assertEqual(proposed["action"], "ask_identity")
        self.assertNotIn("布洛芬", proposed["reply_text"])
        spoken = chat.say("是我")["reply_text"]
        self.assertIn("自述", spoken)
        self.assertIn("布洛芬", spoken)
        self.assertNotIn("阿司匹林", spoken)
        second = Chat(service, "voice")
        second.ack(second.opening)
        second.say("用药咨询")
        second.side("PROFILE_SUGGESTION", {"match_status": "matched", "profile_id": "p002"})
        self.assertEqual(second.say("我记不清")["action"], "ask_identity")
        self.assertIn("阿司匹林", second.say("是我")["reply_text"])

    def test_low_or_rejected_candidate_cannot_disclose_history_and_medical_decisions_route_to_staff(self):
        service, chat = self.start()
        self.seed(service, "p001", "头晕", "布洛芬")
        chat.say("查用药记录")
        chat.side("PROFILE_SUGGESTION", {"match_status": "low_score", "profile_id": "p001"})
        self.assertNotIn("布洛芬", chat.say("我记不清")["reply_text"])
        chat.say("查用药记录")
        chat.say("王秀英")
        self.assertNotIn("布洛芬", chat.say("不是我")["reply_text"])
        self.assertIn("医生或药师", chat.say("我能不能停药")["reply_text"])
        self.assertIn("医生或药师", chat.say("明早去复查，我每天早晨吃的药还照旧吗？")["reply_text"])
        self.assertIsNone(service.sessions[chat.session].phase3.profile_id)

    def test_followup_starts_with_confirmed_history_and_asks_about_changes(self):
        service, chat = self.start()
        self.seed(service, "p001", "头晕", "布洛芬")
        self.assertEqual(chat.say("继续上次复诊")["action"], "service_ask_name")
        chat.say("王秀英")
        previous = chat.say("是我")
        self.assertEqual(previous["action"], "followup_changes")
        self.assertIn("张医生", previous["reply_text"])
        self.assertIn("头晕", previous["reply_text"])
        self.assertIn("多久", chat.say("跟上次一样")["reply_text"])
        fields = service.sessions[chat.session].fields
        self.assertEqual(fields["chief_complaint"].source, "confirmed_history")
        self.assertNotIn("duration", fields)
        self.assertNotIn("current_medication", fields)
        self.assertIn("三天", chat.say("这次持续三天，没有吃药")["reply_text"])

    def test_faq_can_interrupt_both_name_and_identity_confirmation(self):
        service, chat = self.start()
        self.seed(service, "p001", "头晕", "布洛芬")
        chat.say("查用药记录")
        answer = chat.say("复诊在哪儿签到？")
        self.assertIn("一层", answer["reply_text"])
        self.assertIn("请说您的姓名", answer["reply_text"])
        chat.say("王秀英")
        answer = chat.say("去哪里签到？")
        self.assertEqual(answer["action"], "faq_resume_ask")
        self.assertIn("确认使用王秀英", answer["reply_text"])
        self.assertNotIn("布洛芬", answer["reply_text"])
        self.assertIsNone(service.sessions[chat.session].phase3.profile_id)
        self.assertIn("布洛芬", chat.say("是我")["reply_text"])

    def test_faq_during_handoff_keeps_consent_unset_until_an_explicit_answer(self):
        service, chat = self.start()
        chat.say("我咳嗽两天，没有用药")
        self.assertEqual(chat.say("对")["action"], "ask_handoff")
        reply = chat.say("复诊去哪儿签到？")
        self.assertIn("同意让医生查看", reply["reply_text"])
        self.assertEqual(reply["action"], "faq_resume_ask")
        self.assertIsNone(service.store.confirmation(chat.session)["consent"])
        self.assertEqual(chat.say("不同意")["action"], "handoff_declined")
        self.assertEqual(service.store.confirmation(chat.session)["consent"], 0)

    def test_direct_known_department_reuses_confirmation_and_writes_once(self):
        service, chat = self.start()
        reply = chat.say("我想挂骨科，下周四下午")
        self.assertEqual(reply["action"], "restate_confirm")
        self.assertEqual(service.registration.store.count_registrations(), 0)
        self.assertEqual(chat.say("对")["action"], "saved")
        row, = service.registration.store.list_registrations()
        self.assertEqual((row["department"], row["visit_date"], row["period"]), ("ortho", "2026-12-17", "afternoon"))

    def test_unknown_department_collects_then_suggests_and_needs_two_separate_confirmations(self):
        service, chat = self.start()
        self.assertEqual(chat.say("我不知道挂哪个科室")["action"], "ask_slot")
        self.assertEqual(chat.say("我牙疼两天")["action"], "ask_slot")
        self.assertEqual(chat.say("复诊去哪儿签到")["action"], "faq_resume_ask")
        proposal = chat.say("没有吃药")
        self.assertEqual(proposal["action"], "triage_choices")
        self.assertIn("口腔科", proposal["reply_text"])
        self.assertIsNone(service.registration)
        chat.say("对")
        self.assertEqual(service.registration.store.count_registrations(), 0)
        reply = chat.say("下周四下午")
        self.assertEqual(reply["action"], "restate_confirm")
        self.assertEqual(service.registration.store.count_registrations(), 0)
        chat.say("对")
        row, = service.registration.store.list_registrations()
        self.assertEqual(row["department"], "dental")

    def test_booking_keeps_the_requested_date_after_department_clarification(self):
        service, chat = self.start()
        self.assertEqual(chat.say("我想挂号，下周四下午")["action"], "ask_department_or_symptoms")
        self.assertEqual(chat.say(None, status="no_input")["action"], "ask_department_or_symptoms")
        second = chat.say("牙疼两天，不知道挂哪里")
        self.assertEqual(second["action"], "ask_slot")
        self.assertEqual(chat.say("没有吃药")["action"], "triage_choices")
        self.assertEqual(chat.say("对")["action"], "restate_confirm")
        self.assertEqual(chat.say("对")["action"], "saved")
        row, = service.registration.store.list_registrations()
        self.assertEqual((row["department"], row["visit_date"], row["period"]), ("dental", "2026-12-17", "afternoon"))

    def test_booking_distinguishes_this_department_from_the_previous_visit(self):
        service, chat = self.start()
        reply = chat.say("我想挂骨科，下周四下午。上次看的是康复科")
        self.assertIn("骨科", reply["reply_text"])
        self.assertNotIn("康复科", reply["reply_text"])
        self.assertEqual(chat.say("对")["action"], "saved")
        row, = service.registration.store.list_registrations()
        self.assertEqual(row["department"], "ortho")

    def test_confirmed_preferences_still_apply_with_the_unified_menu(self):
        _, chat = self.start()
        chat.say("我是王秀英")
        chat.say("是我")
        chat.say("记住以后周二不方便")
        self.assertIn("周五", chat.say("推荐骨科的复诊选项")["reply_text"])
        same_visit = chat.say("这次只有周二有空")
        self.assertEqual(same_visit["action"], "visit_option")
        self.assertIn("骨科，周二", same_visit["reply_text"])
        self.assertEqual(chat.say("推荐骨科的复诊选项，只有周三有空")["action"], "option_conflict")
        self.assertIn("骨科，周五", chat.say("周五")["reply_text"])

    def test_unmapped_or_concerning_complaint_routes_to_staff(self):
        service, chat = self.start()
        chat.say("我不知道挂哪里")
        chat.say("我头疼两天")
        self.assertEqual(chat.say("没有吃药")["action"], "triage_staff")
        second = Chat(service, "staff")
        second.ack(second.opening)
        self.assertEqual(second.say("不知道挂哪个科，突然看不见了")["action"], "triage_staff")
        self.assertIsNone(service.registration)

    def test_faq_only_calls_model_for_close_candidates_and_never_reads_free_text(self):
        model = Mock()
        service, chat = self.start(model=model)
        self.assertIn("一层", chat.say("复诊去哪儿签到？")["reply_text"])
        model.choose_faq.assert_not_called()
        close = ({"status": "ambiguous"}, [
            {"faq_id": "bring_documents", "score": .70}, {"faq_id": "check_in_location", "score": .69},
        ])
        with patch.object(service.nlu.faq, "search", return_value=close):
            model.choose_faq.return_value = ("check_in_location", "short")
            self.assertIn("一层", chat.say("复诊材料和签到哪个办？")["reply_text"])
            model.choose_faq.return_value = ("outside", "free_text")
            self.assertEqual(chat.say("复诊材料和签到哪个办？")["action"], "faq_clarify")
        self.assertIn("身份证", chat.say("第一项")["reply_text"])
        self.assertEqual(model.choose_faq.call_count, 2)

    def test_scope_rejects_document_replacement_and_recognizes_arrival_timing_as_faq(self):
        model = Mock()
        model.choose_faq.return_value = ("arrival_time", "short")
        _, chat = self.start(model=model)
        other_service = chat.say("怎么补办我的医保卡？")
        self.assertIn("不在本地流程问答库", other_service["reply_text"])
        model.choose_faq.assert_not_called()
        self.assertIn("十五分钟", chat.say("提前多长时间到医院才合适？")["reply_text"])
        model.choose_faq.assert_called_once()
        model.classify.assert_not_called()

    def test_explicit_documents_question_cannot_be_reranked_to_cancelling_registration(self):
        model = Mock()
        model.choose_faq.return_value = ("cancel_registration", "standard")
        _, chat = self.start(model=model)
        reply = chat.say("这次复诊得带上哪些东西？")
        self.assertIn("身份证", reply["reply_text"])
        self.assertNotIn("取消", reply["reply_text"])
        model.choose_faq.assert_not_called()

    def test_loopback_model_uses_structured_output_and_rejects_invalid_choices(self):
        client = LocalServiceModel(8080, timeout=1)
        candidates = {"a": {"question": "什么时候到", "standard": "提前十五分钟"}}
        with patch.object(client, "complete", return_value=json.dumps({"route": "followup"})) as request:
            self.assertEqual(client.classify("继续以前那件事", "选服务"), "followup")
            self.assertIn("clarify", request.call_args.args[2]["properties"]["route"]["enum"])
        with patch.object(client, "complete", return_value='{"faq_id":"a","variant":"short"}'):
            self.assertIsNone(client.choose_faq("几点到", candidates))
        with patch.object(client, "complete", side_effect=TimeoutError):
            self.assertIsNone(client.classify("怎么整", "选服务"))


if __name__ == "__main__":
    unittest.main()
