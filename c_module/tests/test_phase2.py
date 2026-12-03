import json
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import Mock, patch

from c_module.dialog import DialogService
from c_module.field_model import LocalFieldModel, LocalIntentModel, validate_updates
from c_module.nlu import make_event
from e_module.events import validate_event


class DialogTests(unittest.TestCase):
    def begin(self, session="case", **options):
        self.service = self.enterContext(DialogService(
            reference_date="2026-11-24", max_retries=1, **options,
        ))
        self.session = session
        self.turn = self.service.start_session(self.session)[0]["turn_id"]

    def setUp(self):
        self.begin()

    def asr(self, text, turn=None, *, status="ok", session=None):
        return make_event("ASR_FINAL", session or self.session, turn or self.turn, {"status": status, "final_text": text})

    def playback(self, reply, status="completed", turn=None):
        return make_event("PLAYBACK_RESULT", self.session, turn or reply["turn_id"], {
            "reply_id": reply["payload"]["reply_id"], "status": status,
            **({"error_code": "device_error:simulated"} if status == "failed" else {}),
        })

    def ack(self, reply):
        contexts = self.service.handle(self.playback(reply))
        if contexts:
            context, = contexts
            validate_event(context)
            self.turn = context["turn_id"]
            return context["payload"]

    def say(self, text, *, status="ok"):
        reply, = self.service.handle(self.asr(text, status=status))
        validate_event(reply)
        return reply

    def test_faq_and_corrected_previsit(self):
        reply = self.say("复诊签到去哪里？")
        self.assertEqual(reply["payload"]["action"], "faq_answer")
        self.assertIn("一层", reply["payload"]["reply_text"])
        self.ack(reply)
        context = self.ack(self.say("我咳嗽两天了。"))
        self.assertEqual(context["expected_slot"], "current_medication")
        reply = self.say("等会儿去哪儿签到？")
        self.assertEqual(reply["payload"]["action"], "faq_resume_ask")
        resumed = self.ack(reply)
        self.assertEqual(resumed["expected_slot"], context["expected_slot"])
        self.assertEqual(resumed["draft_revision"], context["draft_revision"])
        correction = self.ack(self.say("不是两天，是三天。"))
        self.assertGreater(correction["draft_revision"], resumed["draft_revision"])
        reply = self.say("我记不清。")
        self.assertIn("三天", reply["payload"]["reply_text"])
        self.assertEqual(self.service.handle(self.asr("对", self.turn + 1)), [])
        self.assertIsNone(self.service.store.get(self.session))
        self.assertEqual(self.ack(reply)["question_type"], "yes_no")
        confirmation = self.asr("对")
        saved, = self.service.handle(confirmation)
        self.assertEqual(saved["payload"]["action"], "saved")
        self.assertEqual(self.service.handle(confirmation), [])
        self.assertIsNone(self.ack(saved))
        self.assertTrue(self.service.is_closed(self.session))
        self.assertEqual(self.service.handle(confirmation), [])
        summary = self.service.store.get(self.session)
        self.assertEqual(summary["fields"]["duration"]["value"], "三天")
        self.assertEqual(summary["fields"]["current_medication"]["status"], "unknown")
        self.assertEqual(self.service.store.conn.execute("SELECT COUNT(*) FROM previsit_summaries").fetchone()[0], 1)

    def test_retry_requires_new_ack_before_confirming(self):
        self.ack(self.say("我咳嗽两天。"))
        original = self.say("没有吃药。")
        failure = self.playback(original, "failed")
        retry, = self.service.handle(failure)
        self.assertEqual(retry["payload"]["action"], "retry_playback")
        self.assertNotEqual(retry["payload"]["reply_id"], original["payload"]["reply_id"])
        self.assertEqual(self.service.handle(failure), [])
        self.assertEqual(self.service.handle(self.playback(original)), [])
        self.assertEqual(self.service.handle(self.playback(retry, turn=self.turn + 1)), [])
        self.assertEqual(self.service.handle(self.asr("对", self.turn + 1)), [])
        self.assertEqual(self.ack(retry)["question_type"], "yes_no")
        self.assertEqual(self.service.handle(self.playback(retry)), [])
        self.assertEqual(self.say("对")["payload"]["action"], "saved")
        summary = self.service.store.get(self.session)
        self.assertEqual(summary["fields"]["current_medication"]["status"], "denied")

    def test_duration_unknown_is_an_answer_to_the_current_question(self):
        self.assertEqual(self.ack(self.say("头晕。"))["expected_slot"], "duration")
        next_context = self.ack(self.say("记不清多久了。"))
        self.assertEqual(next_context["expected_slot"], "current_medication")
        self.ack(self.say("先不说。"))
        self.assertEqual(self.say("对")["payload"]["action"], "saved")
        fields = self.service.store.get(self.session)["fields"]
        self.assertEqual((fields["duration"]["value"], fields["duration"]["status"]), (None, "unknown"))

    def test_medication_answers_do_not_get_sent_to_faq_or_invent_a_drug(self):
        for i, (text, expected) in enumerate((
            ("这几天没吃药。", ("没吃药", "denied")),
            ("吃过的药我忘了名字。", (None, "unknown")),
        )):
            with self.subTest(text=text):
                self.begin(f"med-{i}")
                self.ack(self.say("我咳嗽两天了。"))
                self.assertEqual(self.say(text)["payload"]["action"], "restate_confirm")
                meds = self.service.sessions[self.session].fields["current_medication"]
                self.assertEqual((meds.value, meds.status), expected)

    def test_colloquial_registration_question_stays_a_faq(self):
        reply = self.say("复诊得跑两个科，想一天都看完，这号咋挂？")
        self.assertEqual(reply["payload"]["action"], "faq_answer")
        self.assertIsNone(self.service.registration)

    def test_intent_assist_preserves_an_explicit_faq_interruption(self):
        classifier = Mock(return_value="previsit")
        self.begin("mixed", intent_classifier=classifier, intent_mode="assist")
        self.ack(self.say("我咳嗽两天了。"))
        reply = self.say("我没吃药。复诊去哪儿签到？")
        self.assertEqual(reply["payload"]["action"], "faq_resume_ask")
        self.assertNotIn("current_medication", self.service.sessions[self.session].fields)
        classifier.assert_not_called()

    def test_intent_modes_and_unavailable_model_on_a_conflicting_turn(self):
        for i, (mode, recommendation, action, route) in enumerate((
            ("shadow", "previsit", "faq_resume_ask", "faq"),
            ("assist", "previsit", "restate_confirm", "previsit"),
            ("assist", "clarify", "clarify_intent", "clarify"),
            ("assist", None, "faq_resume_ask", "faq"),
        )):
            with self.subTest(mode=mode, recommendation=recommendation):
                classifier = Mock(return_value=recommendation)
                trace = []
                self.begin(f"intent-{i}", intent_classifier=classifier, intent_mode=mode, intent_observer=trace.append)
                self.ack(self.say("我咳嗽两天了。"))
                text = "我停了药，好几天了吧？"
                self.assertEqual(self.say(text)["payload"]["action"], action)
                classifier.assert_called_once()
                self.assertEqual(classifier.call_args.args[0], text)
                self.assertIn("用药", classifier.call_args.args[1])
                item, = trace
                self.assertEqual((item["model_route"], item["selected_route"]), (recommendation, route))
                self.assertNotIn(text, json.dumps(item, ensure_ascii=False))

    def test_repeated_failure_closes_without_summary(self):
        original = self.say("我咳嗽两天。")
        retry, = self.service.handle(self.playback(original, "failed"))
        self.assertEqual(self.service.handle(self.playback(retry, "failed")), [])
        self.assertTrue(self.service.is_closed(self.session))
        self.assertIsNone(self.service.store.get(self.session))

    def test_save_failure_preserves_draft_for_explicit_retry(self):
        self.ack(self.say("我咳嗽两天。"))
        self.ack(self.say("跳过。"))
        with patch.object(self.service.store, "save", side_effect=sqlite3.OperationalError("test")):
            reply = self.say("确认")
        self.assertIn("没有保存成功", reply["payload"]["reply_text"])
        self.assertIsNone(self.service.store.get(self.session))
        self.assertEqual(self.ack(reply)["question_type"], "yes_no")
        self.assertEqual(self.say("确认")["payload"]["action"], "saved")
        self.assertEqual(self.service.store.get(self.session)["fields"]["duration"]["value"], "两天")

    def test_silence_then_cancel_without_saving(self):
        self.ack(self.say("头晕。"))
        reply = self.say(None, status="no_input")
        self.assertIn("没听清", reply["payload"]["reply_text"])
        self.assertEqual(self.ack(reply)["expected_slot"], "duration")
        closed = self.say("取消本次预问诊。")
        self.assertEqual(closed["payload"]["action"], "cancel_ack")
        self.assertIsNone(self.ack(closed))
        self.assertTrue(self.service.is_closed(self.session))
        self.assertIsNone(self.service.store.get(self.session))

    def test_legacy_booking_uses_canonical_id_and_date_candidates(self):
        self.ack(self.say("我想约骨科，下周四下午。"))
        ambiguous = self.say("改成周五吧。")
        self.assertIn("11月27日", ambiguous["payload"]["reply_text"])
        self.assertIn("12月4日", ambiguous["payload"]["reply_text"])
        self.assertEqual(self.ack(ambiguous)["expected_slot"], "date")
        self.ack(self.say("12月4日。"))
        self.assertEqual(self.say("对")["payload"]["action"], "saved")
        row, = self.service.registration.store.list_registrations()
        self.assertEqual((row["department"], row["visit_date"], row["period"]), ("ortho", "2026-12-04", "afternoon"))

    def test_recorded_a_transcript_reaches_booking(self):
        path = Path(__file__).resolve().parents[2] / "a_module" / "验证" / "热词对照.json"
        archive = json.loads(path.read_text(encoding="utf-8"))
        case = next(row for row in archive["conditions"]["clean"]["results"] if row["id"] == "test_01")
        reply = self.say(case["beam"]["text"])
        self.assertEqual(reply["payload"]["action"], "restate_confirm")
        self.assertIn("神经内科", reply["payload"]["reply_text"])


class ModelOutputTests(unittest.TestCase):
    def test_unsupported_quote_cannot_change_draft(self):
        content = json.dumps({"updates": [{"field": "duration", "value": "三天", "raw": "三天", "status": "reported"}]})
        self.assertEqual(validate_updates(content, "我咳嗽两天了", "duration"), ({}, 1))
        fields, rejected = validate_updates(content, "更正为三天", "duration")
        self.assertEqual((fields["duration"].value, rejected), ("三天", 0))

    def test_model_timeout_returns_empty_fallback(self):
        model = LocalFieldModel(8080)
        with patch.object(model, "_content", side_effect=TimeoutError):
            self.assertEqual(model.extract("一段时间了", "duration"), ({}, "timeout", 0))
            self.assertEqual(model.fallback("一段时间了", "duration", {}), {})

    def test_intent_model_checks_labels_and_falls_back_on_timeout(self):
        model = LocalIntentModel(8080)
        for response, expected in (
            ('{"intent":"previsit"}', "previsit"),
            ('{"intent":"booking"}', None),
            ('{"intent":"faq","fields":{}}', None),
            ('[]', None),
        ):
            with self.subTest(response=response), patch.object(model, "complete", return_value=response):
                self.assertEqual(model.classify("我记不清有几天了", "持续多久了？"), expected)
        with patch.object(model, "complete", side_effect=TimeoutError):
            self.assertIsNone(model.classify("我记不清有几天了", "持续多久了？"))


if __name__ == "__main__":
    unittest.main()
