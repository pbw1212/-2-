"""Exercise the continuous entry via public protocol events and real SQLite stores."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock

from c_module.dialog import DialogService
from c_module.field_model import validate_updates
from c_module.nlu import load_data
from c_module.previsit import extract_fields
from c_module.tests.test_services import Chat


class ClinicTests(unittest.TestCase):
    def test_continuous_mode_requires_task_aware_entry(self):
        from argparse import ArgumentParser
        from c_module.service_model import add_service_options, service_options
        for capable in (True, False):
            parser = ArgumentParser()
            parser.set_defaults(phase3=True, intent_model_port=None, model_port=None)
            add_service_options(parser, supports_continuous=capable)
            opts = service_options(parser.parse_args([]), None)
            self.assertTrue(opts["unified_services"])
            self.assertEqual(opts["continuous"], capable)
            self.assertFalse(service_options(parser.parse_args(["--classic-menu"]), None)["continuous"])

    def start(self, sid="speaker", **opts):
        service = self.enterContext(DialogService(phase3=True, unified_services=True, continuous=True,
                                                  reference_date="2026-12-13", **opts))
        chat = Chat(service, sid)
        self.assertEqual(chat.opening["turn_id"], 0)
        chat.ack(chat.opening)
        return service, chat

    def test_department_uncertainty_is_not_medication_uncertainty(self):
        for text in ("我这两天牙有点疼没吃药不知道挂哪个科", "牙疼两天没有吃药我不知道该挂什么科",
                     "不知道挂哪个科我这两天牙有点疼没吃药", "没用药不清楚应该去哪个科"):
            with self.subTest(text=text):
                self.assertEqual(extract_fields(text)["current_medication"].status, "denied")
        for text in ("吃了什么药不知道", "吃药不知道药名", "没吃药不知道药名"):
            self.assertEqual(extract_fields(text)["current_medication"].status, "unknown")

    def test_short_speech_keeps_intake_and_never_authenticates(self):
        for answer in ("继续匿名办理", "王秀英"):
            svc, c = self.start()
            c.side("PROFILE_SUGGESTION", {"match_status": "too_short", "profile_id": "p001"})
            self.assertIn("太短", c.say("我这两天牙有点疼没吃药不知道挂哪个科")["reply_text"])
            self.assertIsNone(svc.sessions[c.session].phase3.profile_id)
            reply = c.say(answer)
            if answer == "王秀英":
                self.assertEqual(reply["action"], "ask_identity")
                reply = c.say("是的")
            for value in ("牙疼", "两天", "没吃药"):
                self.assertIn(value, reply["reply_text"])

    def test_short_menu_choice_and_yes_are_not_names(self):
        _, c = self.start()
        c.side("PROFILE_SUGGESTION", {"match_status": "too_short", "profile_id": None})
        self.assertEqual(c.say("挂号登记")["action"], "ask_intake")
        self.assertEqual(c.say("需要")["action"], "ask_slot")
        _, c = self.start()
        self.assertEqual(c.say("用药查询")["action"], "ask_name")
        self.assertEqual(c.say("需要")["action"], "ask_name")

    def test_report_location_and_reading_a_prescription(self):
        _, c = self.start()
        self.assertIn("回执", c.say("上哪儿领化验报告呀")["reply_text"])
        self.assertEqual(c.say("帮忙念一下我的用药清单")["action"], "ask_name")
        self.assertEqual(c.say("王秀英")["action"], "ask_identity")
        self.assertIn("模拟处方", c.say("是的")["reply_text"])

    def test_greetings_do_not_start_a_model_suggested_followup(self):
        model = Mock()
        model.classify.return_value = "followup"
        for sentence in ("您好助手", "我还没想好呢", "麻烦您帮我办一下", "今天天气真好"):
            _, c = self.start(service_model=model)
            self.assertEqual(c.say(sentence)["action"], "service_menu")
        model.classify.assert_not_called()

    def test_order_and_informal_routes(self):
        for text, expected in (("第一项", "ask_intake"), ("第二个", "ask_name"), ("三", "ask_faq"),
                               ("4", "ask_name"), ("复诊", "ask_name"), ("我想约个号", "ask_intake"),
                               ("我想再找上次那个医生看看", "ask_name"), ("来复查", "ask_name"),
                               ("我是来看病的", "clarify_service"), ("用药查询", "ask_name")):
            with self.subTest(text=text):
                _, chat = self.start()
                self.assertEqual(chat.say(text)["action"], expected)

    def test_direct_and_guided_registration_are_distinct_tasks(self):
        svc, c = self.start()
        c.say("挂号登记")
        self.assertIn("科室", c.say("预问诊是什么意思")["reply_text"])
        self.assertEqual(c.say("不用预问诊，直接挂号")["action"], "ask_department")
        self.assertEqual(c.say("康复科")["action"], "ask_doctor")
        c.say("不指定")
        self.assertIn("周五", c.say("周五")["reply_text"])
        c.say("第二个")
        c.say("下午")
        c.say("再说一遍")
        self.assertIn("还需要", c.say("确认")["reply_text"])
        c.say("继续")
        self.assertEqual(c.say("我想挂骨科，明天下午")["action"], "restate_confirm")
        c.say("确认")
        records = svc.registration.store.list_registrations()
        self.assertEqual([r["visit_date"] for r in records], ["2026-12-25", "2026-12-14"])
        self.assertNotEqual(records[0]["session_id"], records[1]["session_id"])
        self.assertFalse(svc.is_closed(c.session))
        c.say("谢谢")
        self.assertTrue(svc.is_closed(c.session))

    def test_intake_confirmation_and_booking_are_separate(self):
        svc, c = self.start()
        c.say("我要挂号")
        c.say("你帮我看看吧")
        c.say("我这两天牙有点疼，吃东西的时候更疼")
        self.assertIn("用药", c.say("我明儿过去得拿点啥呀")["reply_text"])
        c.say("没吃药。还有，刚才说错了，不是两天，是三天")
        c.say("我没听清再说一遍")
        self.assertIsNone(svc.latest_summary(c.session))
        self.assertEqual(c.say("对")["action"], "ask_handoff")
        summary = svc.latest_summary(c.session)
        self.assertEqual(summary["fields"]["duration"]["value"], "三天")
        self.assertEqual(summary["fields"]["current_medication"]["status"], "denied")
        self.assertIn("口腔科", c.say("不同意")["reply_text"])
        self.assertEqual(svc.store.confirmation(summary["session_id"])["consent"], 0)
        c.say("是")
        c.say("明天下午")
        self.assertEqual(svc.registration.store.count_registrations(), 0)
        c.say("确认")
        self.assertEqual(svc.registration.store.count_registrations(), 1)
        c.say("开始预问诊")
        c.say("头痛两天没有用药")
        c.say("对")
        c.say("同意")
        self.assertNotEqual(summary["summary_id"], svc.latest_summary(c.session)["summary_id"])
        self.assertEqual(svc.store.get(summary["session_id"]), summary)

    def test_ambiguous_identity_fallback_and_switch(self):
        svc, c = self.start()
        c.side("PROFILE_SUGGESTION", {"match_status": "ambiguous", "profile_id": "p001"})
        self.assertEqual(c.say("挂号登记")["action"], "ask_name")
        c.say("继续匿名")
        c.say("取消")
        c.side("PROFILE_SUGGESTION", {"match_status": "low_score", "profile_id": "p001"})
        self.assertEqual(c.say("用药查询")["action"], "ask_name")
        c.say("王秀英")
        self.assertNotIn("布洛芬", c.say("不是我，是旁边的人")["reply_text"])
        c.say("刘志强")
        self.assertIn("阿司匹林", c.say("是我")["reply_text"])
        c.say("换个人办理")
        self.assertIsNone(svc.sessions[c.session].phase3.profile_id)
        c.say("王秀英")
        c.say("是我")
        answer = c.say("用药查询")["reply_text"]
        self.assertIn("布洛芬", answer)
        self.assertNotIn("阿司匹林", answer)

    def test_followup_reuses_identity_applies_preference_then_overrides_it(self):
        svc, c = self.start()
        c.side("PROFILE_SUGGESTION", {"match_status": "matched", "profile_id": "p001"})
        self.assertEqual(c.say("用药查询")["action"], "ask_identity")
        self.assertIn("模拟处方", c.say("是我")["reply_text"])
        c.say("记住以后周二不方便")
        self.assertIn("张医生", c.say("复诊")["reply_text"])
        self.assertIn("周四", c.say("直接预约")["reply_text"])
        self.assertIn("周二", c.say("这次只有周二有空")["reply_text"])
        self.assertEqual(c.say("可以")["action"], "restate_confirm")
        c.say("对")
        first, = svc.registration.store.list_registrations()
        self.assertEqual((first["profile_id"], first["visit_date"]), ("p001", "2026-12-15"))
        c.say("复诊")
        c.say("还是他")
        c.say("我头有点晕三天，没有吃药")
        c.say("确认")
        self.assertIn("周四", c.say("允许交接")["reply_text"])
        c.say("可以")
        c.say("对")
        self.assertIn("没有吃药", c.say("用药查询")["reply_text"])

    def test_confirmed_new_user_persists_and_gets_no_demo_medicine(self):
        path = Path(self.enterContext(tempfile.TemporaryDirectory())) / "clinic.sqlite"
        _, c = self.start(db_path=path)
        c.say("第一次来")
        self.assertEqual(c.say("我叫张建华")["action"], "ask_create_profile")
        c.say("是")
        self.assertIn("没有查到", c.say("用药查询")["reply_text"])
        svc, c = self.start("later", db_path=path)
        c.say("复诊")
        self.assertEqual(c.say("张建华")["action"], "ask_identity")
        self.assertIn("没有历史", c.say("是我")["reply_text"])
        self.assertTrue(svc.sessions["later"].phase3.profile_id.startswith("local-"))

    def test_split_and_acoustic_owner_then_separate_symptom(self):
        svc, c = self.start()
        c.say("开始预问诊")
        c.side("PARALINGUISTIC_RESULT", {"status": "ok", "interaction_hint": "split_question"})
        c.side("ACOUSTIC_EVENT_RESULT", {"events": [{"label": "cough"}]})
        self.assertEqual(c.say("我的头有点痛两天")["action"], "ask_acoustic")
        self.assertEqual(c.say("是我咳的")["action"], "ask_acoustic_symptom")
        self.assertEqual(c.say("不是")["reply_text"], "这次用药了吗？")
        self.assertIn("换药", c.say("没有")["reply_text"])
        c.say("没换")
        c.say("对")
        fields = svc.latest_summary(c.session)["fields"]
        self.assertEqual(fields["acoustic_events"]["value"], "咳嗽")
        self.assertNotIn("associated_symptoms", fields)
        self.assertEqual(fields["chief_complaint"]["raw"], "头有点痛")

    def test_spoken_denial_resumes_headache_without_inventing_cough(self):
        for answer in ("并不是", "并不是的", "并不是我", "刚才不是我咳的", "我没有咳嗽", "不是"):
            with self.subTest(answer=answer):
                svc, c = self.start()
                c.say("挂号登记")
                c.say("需要")
                c.side("ACOUSTIC_EVENT_RESULT", {"events": [{"label": "cough"}]})
                self.assertEqual(c.say("我的头有点痛")["action"], "ask_acoustic")
                self.assertIn("多久", c.say(answer)["reply_text"])
                c.say("三天")
                c.say("我没有吃药")
                c.say("对")
                fields = svc.latest_summary(c.session)["fields"]
                self.assertEqual(fields["chief_complaint"]["value"], "头痛")
                self.assertNotIn("acoustic_events", fields)
                self.assertEqual(fields["current_medication"]["status"], "denied")

    def test_faq_interruption_resumes_offer_and_preserves_no_history_until_confirmation(self):
        svc, c = self.start()
        c.say("挂号")
        reply = c.say("去哪里签到")["reply_text"]
        self.assertIn("一层", reply)
        self.assertIn("预问诊", reply)
        c.say("返回菜单")
        c.side("PROFILE_SUGGESTION", {"match_status": "matched", "profile_id": "p001"})
        c.say("用药查询")
        reply = c.say("去哪里签到")["reply_text"]
        self.assertIn("王秀英", reply)
        self.assertNotIn("布洛芬", reply)
        c.side("PROFILE_SUGGESTION", {"match_status": "matched", "profile_id": "p002"})
        self.assertEqual(c.say("是我")["action"], "ask_name")
        self.assertIsNone(svc.sessions[c.session].phase3.profile_id)

    def test_short_answers_and_late_ack(self):
        svc, c = self.start()
        c.say("我想挂骨科明天下午")
        reply, = c.side("ASR_FINAL", {"status": "ok", "final_text": "对"})
        retry, = c.ack(reply, error=True)
        self.assertEqual(c.ack(reply), [])
        c.ack(retry)
        self.assertEqual(svc.registration.store.count_registrations(), 1)
        c.say(None, status="no_input")
        c.say(None, status="no_input")
        self.assertTrue(svc.is_closed(c.session))

    def test_slot_corrections_and_conflicts_cannot_auto_save(self):
        svc, c = self.start()
        self.assertEqual(c.say("我要挂康复科李医生下周四下午")["action"], "ask_constraint")
        self.assertEqual(c.say("改成下周五下午")["action"], "restate_confirm")
        self.assertEqual(c.say("改成下周二上午")["action"], "ask_constraint")
        c.say("对")
        self.assertEqual(svc.registration.store.count_registrations(), 0)
        c.say("不指定医生")
        c.say("确认")
        record, = svc.registration.store.list_registrations()
        self.assertIsNone(record["doctor"])

    def test_role_change_clears_draft_and_previous_text(self):
        svc, c = self.start()
        c.say("我是王秀英")
        c.say("是我")
        c.say("开始预问诊")
        c.say("头晕三天")
        c.side("PROFILE_SUGGESTION", {"match_status": "matched", "profile_id": "p002"})
        self.assertEqual(c.say("没吃药")["action"], "ask_identity")
        self.assertNotIn("头晕", c.say("再说一遍")["reply_text"])
        c.say("是我")
        self.assertFalse(svc.sessions[c.session].fields)

    def test_forbidden_free_text_and_disabled_profiles(self):
        model = Mock()
        model.classify.return_value = "medication"
        _, c = self.start(service_model=model, profile_features=False)
        self.assertIn("关闭", c.say("我想看以前那张单子")["reply_text"])
        self.assertIn("医生或药师", c.say("我今天能不能停药")["reply_text"])

    def test_evidence_and_normalization(self):
        for row in load_data("oral_eval.json"):
            fields = extract_fields(row["text"], row.get("expected_field"))
            self.assertEqual({k: [v.value, v.status] for k, v in fields.items()}, row["expected"], row["id"])
            for value in fields.values():
                self.assertIn(value.raw, row["text"])
        item = {"field": "chief_complaint", "value": "头痛", "raw": "头有点痛", "status": "reported"}
        self.assertIn("chief_complaint", validate_updates(json.dumps({"updates": [item]}), "我的头有点痛")[0])
        self.assertEqual(validate_updates(json.dumps({"updates": [item]}), "我头不痛")[0], {})
        self.assertEqual(extract_fields("我老伴头有点痛"), {})
        self.assertEqual(extract_fields("以前头痛，现在不痛了", "chief_complaint")["chief_complaint"].status, "denied")
        self.assertEqual(extract_fields("我的头有点痛")["chief_complaint"].value, "头痛")

    def test_profile_updates_while_selecting_and_no_personal_info_in_faq(self):
        svc, c = self.start()
        c.side("PROFILE_SUGGESTION", {"match_status": "matched", "profile_id": "p001"})
        self.assertEqual(c.say("我明儿过去得拿点啥呀")["action"], "faq_answer")
        self.assertIsNone(svc.sessions[c.session].phase3.profile_id)
        c.say("我是王秀英")
        c.say("是我")
        c.say("复诊")
        self.assertIn("周二", c.say("直接预约")["reply_text"])
        updated = c.say("我每周二都要接孙子，以后别给我安排周二了")
        self.assertIn("周四", updated["reply_text"])
        self.assertIn("周二", c.say("这次周二也可以")["reply_text"])
        c.say("取消")
        c.say("复诊")
        self.assertIn("周四", c.say("直接预约")["reply_text"])

    def test_headache_alone_needs_staff_not_an_automatic_department(self):
        svc, c = self.start()
        self.assertEqual(c.say("我的头有点痛")["action"], "ask_intake")
        self.assertIn("多久", c.say("是")["reply_text"])
        c.say("三天")
        c.say("没用药")
        c.say("是")
        self.assertIn("导诊人员", c.say("不同意")["reply_text"])
        self.assertIsNone(svc.registration)

    def test_staff_only_case_never_proposes_automatic_registration(self):
        svc, c = self.start()
        c.say("挂号登记")
        self.assertEqual(c.say("我不知道挂哪个科，突然看不见了")["action"], "triage_staff")
        self.assertIsNone(svc.registration)
        self.assertIsNone(svc.latest_summary(c.session))

    def test_everyday_utterances_do_not_confuse_time_and_faq(self):
        svc, c = self.start()
        c.say("挂号")
        c.say("需要")
        self.assertIn("用药", c.say("我这几天牙有点疼")["reply_text"])
        self.assertEqual(svc.sessions[c.session].fields["duration"].value, "几天")
        self.assertIn("一层", c.say("请问复诊去哪里签到")["reply_text"])
        self.assertEqual(c.say("取消")["action"], "cancel_ack")
        c.say("继续")
        c.say("我想挂骨科")
        c.say("不指定")
        c.say("明天")
        self.assertEqual(c.say("上一步")["action"], "ask_date")
        c.say("后天下午")
        c.say("确认")
        row, = svc.registration.store.list_registrations()
        self.assertEqual(row["visit_date"], "2026-12-15")

    def test_rejected_candidate_and_no_templates_resume_request(self):
        _, c = self.start()
        c.side("PROFILE_SUGGESTION", {"match_status": "no_templates"})
        self.assertEqual(c.say("帮我挂骨科明天下午")["action"], "ask_name")
        self.assertEqual(c.say("继续匿名")["action"], "restate_confirm")
        c.say("取消")
        c.say("换人")
        c.say("王秀英")
        c.say("是我")
        c.say("我要挂康复科")
        self.assertIn("周四", c.say("记住以后周二不方便")["reply_text"])
