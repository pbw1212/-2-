"""Continuous four-service menu. The outer audio session survives independent tasks."""
from dataclasses import dataclass, field
from datetime import date, timedelta
import re
import sqlite3

from .clinic_store import ClinicStore
from .nlu import AFFIRMATION, NEGATION, DIRECT_BOOK_REQUEST, DOCTOR_SKIP, make_event, normalize
from .previsit import extract_fields
from .services import (
    ANONYMOUS, BOOKING, BOOKING_FIELDS, MENU_ALIASES, MENU_RESET, MED_ADVICE,
    MED_QUESTION, MED_STAFF, NO_CHANGE, NO_NAME, PREVISIT, STAFF_REPLY, UNSURE_DEPARTMENT,
    ServiceFlow, ServiceSession, _choice_number,
)

MORE = "还需要其他帮助吗？"
WELCOME = "您好！您是想挂号登记、办理复诊、咨询就医流程，还是查一下以前的用药记录呢？"
OFFER = "如果您还不确定挂哪个科，我可以先了解您的情况，帮您选科室。需要先做个预问诊吗？"
FOLLOW = re.compile(r"^(?:我|我是)?(?:想|要|来|过来|想来|今天来|是来)?(?:办理|办个)?(?:复诊|复查)(?:的|一下|吧)?$|"
                    r"(?:医生|大夫).{0,8}(?:来|过来)(?:复查|复诊)|(?:上次|上回|以前).{0,4}(?:医生|大夫).{0,6}(?:还想|再找)|"
                    r"(?:想找|再找|还是找|还找).{0,5}(?:上次|上回|以前).{0,5}(?:医生|大夫|那位)")
MED_HISTORY = re.compile(
    r"用药查询|查询用药|以前.{0,8}药|(?:上回|上次|之前).*(?:什么|哪些|啥|开的|吃的|药名).*药|查.{0,6}(?:吃的药|药品|药物|开过的药)|"
    r"(?:念|读|查|看).{0,7}(?:吃过的药|开过的药|用药清单|药单)|(?:吃过的药|开过的药|用药清单|药单).{0,7}(?:念|读|查|看)"
)
SKIP_INTAKE = re.compile(r"(?:不用|不想|不需要|不要|跳过|不做|先不做)(?:做|先做)?(?:预问诊|记录|更新)|直接(?:帮我)?(?:挂号|登记|预约|约)|^只(?:挂号|预约|登记)$")
ASK_INTAKE = re.compile(r"什么是预问诊|预问诊.{0,6}(?:什么|啥|怎么|干嘛|意思)")
NEW_PERSON = re.compile(r"^(?:换人|换个人(?:办理)?|切换档案|更换档案|退出档案|匿名办理)$")
NEW_NAME = re.compile(r"^(?:我叫|我是|本人是|姓名是|名字叫|叫)?([\u3400-\u9fff]{2,5})$")
NON_SPECIFIC = re.compile(
    r"(?:你好|您好|早上好|下午好|晚上好|在吗)(?:呀|啊|助手)?|"
    r"(?:请|麻烦)?(?:你|您)?帮我(?:办|弄|看|处理)(?:一下|一件事|个事|下)?(?:吧|行吗)?|"
    r"(?:我还?|还)?(?:没想好|没决定|不知道|不确定|没想清楚)(?:呢|啊|呀)?|"
    r"(?:今天|明天|今儿)(?:天气?|气温)?(?:真|挺|很|还)?(?:不错|好|冷|热)(?:啊|呀|的)?"
)
REPEAT = re.compile(r"^(?:请|麻烦|能不能|你|您|刚才|我|没听清楚?|没听见|能|再|重新|给我|一下|一遍|说|念|重复|播|读|慢点|慢一点|吧|吗|了)+$")
# Map a limited number of colloquial requests to an existing question. Answers stay in the FAQ.
ORAL_FAQ = (
    (r"(?:哪儿|哪里|在哪|上哪|去哪).{0,5}(?:拿|领|取)(?:检查|检验|化验)?报告|"
     r"(?:拿|领|取)(?:检查|检验|化验)?报告.{0,4}(?:地方|地点|位置|在哪)|报告.{0,4}(?:哪儿|哪里|上哪|去哪).{0,3}(?:拿|领|取)", "report_pickup"),
    (r"(?:带|拿|捎)(?:点|些|上|点儿)?(?:啥|什么)(?:呀|东西|材料|证件|啊)?$", "bring_documents"),
    (r"(?:上哪|去哪|哪儿|哪里).{0,7}(?:报到|签到|签个到)|(?:签到|报到).{0,5}(?:在哪|上哪|去哪)", "check_in_location"),
    (r"(?:钱|缴费|交费).{0,6}(?:上哪|到哪|去哪|哪里)|(?:上哪|到哪|去哪).{0,5}(?:缴费|交钱|交费)", "payment"),
    (r"(?:闺女|儿子|老伴|家人).{0,8}(?:跟|陪).{0,5}(?:进|来|去)", "family_companion"),
    (r"(?:老年机|没有智能手机|不会用手机).{0,9}(?:码|怎么办|咋办|能看|能挂)", "no_smartphone_visit"),
    (r"(?:来不了|去不了).{0,12}(?:约的号|挂的号|预约|号咋办)", "cancel_registration"),
)
ORAL_FAQ = tuple((re.compile(expr), key) for expr, key in ORAL_FAQ)


def oral_faq(text):
    if re.search(r"药|空腹|忘带|没带|补办|取药|怎么吃|能不能吃", text):
        return None
    return next((key for regex, key in ORAL_FAQ if regex.search(text)), None)


def yes(text):
    return bool(AFFIRMATION.fullmatch(text) or text in ("嗯", "需要", "要", "继续", "还有", "是我", "可以的",
                                                         "帮我看看", "你帮我看看吧", "就这个", "就他", "还是他"))


def no(text):
    return bool(NEGATION.fullmatch(text) or text in ("不用", "不用了", "不需要", "不需要了", "没有", "没有了",
                                                    "不用了谢谢", "谢谢", "不用啦", "没了", "先不用", "不了", "不要了"))


def slot(value, raw):
    return {"value": value, "raw": raw, "status": "ok"}


@dataclass
class ClinicSession(ServiceSession):
    step: str = ""
    prompt: str = ""
    retries: int = 0
    after_intake: str = ""
    department: str | None = None
    option: dict | None = None
    restrictions: dict = field(default_factory=dict)
    potential_name: str = ""
    deferred: str = ""
    resume_booking: tuple | None = None


class ClinicFlow(ServiceFlow):
    menu = WELCOME
    routes = ("care", "followup", "faq", "medication")
    aliases = {**MENU_ALIASES, "挂号登记": "care", "复诊": "followup", "办理复诊": "followup",
               "用药查询": "medication", "咨询就医流程": "faq", "查询用药": "medication"}
    session_type = ClinicSession

    def __init__(self, phase3, *, medication_path, custom_profiles, **kwargs):
        super().__init__(phase3, **kwargs)
        self.records = ClinicStore(self.service.store.conn, self.catalog, medication_path, custom_profiles)

    def _route(self, text, clean, nlu):
        if clean in self.aliases:
            return self.aliases[clean]
        if NON_SPECIFIC.fullmatch(clean):
            return "clarify"
        if oral_faq(clean):
            return "faq"
        if MED_HISTORY.search(clean):
            return "medication"
        if self._is_report(text, clean):
            return "care"
        if (FOLLOW.search(clean) or re.search(r"接着上(?:回|次)|上(?:回|次).{0,8}接着|找之前.{0,10}(?:医生|大夫)", clean)) and not self.is_workflow_question(clean, nlu):
            return "followup"
        if DIRECT_BOOK_REQUEST.match(clean) or SKIP_INTAKE.search(clean) or re.search(r"挂个号|约个号|挂一下号|挂个.+科|(?:排个|弄个).{0,12}号|记一下哪里不舒服", clean):
            return "care"
        if re.search(r"天气|火车票|订机票", clean):
            return "clarify"
        route = super()._route(text, clean, nlu)
        if route is None and extract_fields(text).get("chief_complaint"):
            return "care"
        return route

    @staticmethod
    def _is_report(text, clean):
        # “这几天” contains the FAQ cue “几天” but often introduces a symptom.
        return bool(re.search(r"这几天|最近几天|好几天|记不清.*多久|不记得.*多久", clean)
                    and not re.search(r"请问|怎么|哪里|去哪|要不要|能不能|吗$|[?？]$", text)
                    and extract_fields(text).get("chief_complaint"))

    def _menu(self, state, prefix=""):
        if state.context["turn_id"] == 0:
            return super()._menu(state, prefix)
        if state.phase3.hint in ("split_question", "restate"):
            return self.service._reply(state, prefix + "挂号、复诊、问流程、查用药，您选哪一项？", "service_menu")
        return self.service._reply(state, prefix + "您还需要什么服务？可以说挂号、复诊、流程咨询或用药查询。", "service_menu")

    def _ask_step(self, state, step, prompt, prefix="", *, retry=False):
        entry = state.phase3.services
        if retry:
            entry.retries += 1
            if entry.retries > self.service.max_retries:
                return self.finish(state, "这项服务先暂停。", "task_paused")
        else:
            entry.retries = 0
        entry.step, entry.prompt = step, prompt
        expected = {"department": "department", "doctor": "doctor", "name": "profile_name",
                    "triage": "department", "constraint": "visit_option"}.get(step)
        return self.service._reply(state, prefix + prompt, "ask_" + step,
                                   phase="collecting" if expected else "confirming", expected=expected)

    def finish(self, state, message, action):
        state.phase3.question = None
        state.phase3.services.step = "more"
        state.phase3.services.retries = 0
        return self.service._reply(state, message + MORE, action, phase="confirming")

    def _exit(self, state):
        return self.service._reply(state, "好的，祝您一切顺利。再见！", "goodbye", end=True)

    def _again(self, state):
        data = state.phase3
        data.hint = "restate"
        if state.mode == "registration" and data.services.step != "more":
            return self.service._registration_turn(state, {
                "intent": "faq", "slots": {}, "status": "ok", "answer_text": "好的，我再说一遍。",
            }, "", None)
        context = state.context["payload"]
        revision = state.confirmation.revision if state.confirmation else None
        return self.service._reply(state, state.last_spoken or self.menu, "repeat",
                                   phase=context["dialog_phase"], expected=context["expected_slot"],
                                   confirmation_revision=revision)

    def _restart(self, state, asr, suggestion, acoustic):
        """Reparse a direct next request with no leftover yes/no or slot context."""
        self.service.reset_task(state)
        data = state.phase3
        data.sides = {"PROFILE_SUGGESTION": suggestion, "ACOUSTIC_EVENT_RESULT": acoustic,
                      "PARALINGUISTIC_RESULT": {"status": "ok", "interaction_hint": data.hint}}
        event = make_event("ASR_FINAL", state.context["session_id"], state.context["turn_id"], asr)
        return self.phase3.handle_turn(state, asr, self.service.nlu.process(event, state.context)["payload"])

    def before_turn(self, state, asr, nlu, text, clean, suggestion, acoustic):
        data, entry = state.phase3, state.phase3.services
        candidate = self.phase3._matched_profile(suggestion) if self.phase3.profile_features else None
        if clean in ("结束", "结束会话", "退出", "退出助手", "再见", "结束服务", "不用了再见"):
            return self._exit(state)
        if NEW_PERSON.fullmatch(clean):
            self.service.reset_task(state, forget=True)
            state.phase3.declined = clean in ("退出档案", "匿名办理")
            if state.phase3.declined or not self.phase3.profile_features:
                return self._menu(state, "已退出个人档案。")
            return self._ask_step(state, "name", "请说您的姓名，也可以说继续匿名。")
        if candidate and data.profile_id and candidate != data.profile_id:
            self.service.reset_task(state, forget=True)
            return self.phase3._ask_identity(state, candidate)
        if data.question and data.question.kind == "identity" and candidate and candidate != data.question.target:
            self.service.reset_task(state, forget=True)
            return self._ask_step(state, "name", "请重新说一下您的姓名。")
        if data.profile_id and clean.startswith(("我是", "我叫", "切换到")):
            named = self._known_name(text)
            if not named and clean.startswith("我叫"):
                self.service.reset_task(state, forget=True)
                return self._name_turn(state, text, clean, {})
            if named and named != data.profile_id:
                self.service.reset_task(state, forget=True)
                return self.phase3._ask_identity(state, named)
        if clean in MENU_RESET or clean in ("返回", "回到菜单", "回主菜单"):
            self.service.reset_task(state)
            return self._menu(state)
        if REPEAT.fullmatch(clean) and re.search(r"再说|一遍|重复|没听清|没听见|慢点|慢一点|重新", clean):
            return self._again(state)
        if entry.step == "more":
            if no(clean) or nlu["intent"] == "cancel" or clean in ("不继续", "就这些", "没事了", "不需要了谢谢"):
                return self._exit(state)
            if not clean:
                entry.retries += 1
                if entry.retries > 1:
                    return self._exit(state)
                return self.service._reply(state, MORE, "ask_more", phase="confirming")
            if yes(clean):
                self.service.reset_task(state)
                return self._menu(state, "好的。")
            return self._restart(state, asr, suggestion, acoustic)
        if nlu["intent"] == "cancel" or clean in ("取消预问诊", "算了不挂了", "取消挂号", "取消本次办理", "算了"):
            return self.finish(state, "已停止本次办理，已保存的记录不受影响。", "cancel_ack")
        if data.question and data.question.kind == "identity":
            if clean.startswith(("不是我", "认错了", "我不是")):
                replacement = self._known_name(text)
                if replacement and replacement != data.question.target:
                    return self.phase3._ask_identity(state, replacement)
                data.question = None
                return self._ask_step(state, "name", "请说您的姓名，也可以说继续匿名。")
        if not data.question and clean in ("上一步", "返回上一步", "说错了", "我想修改"):
            return self._back(state)
        pref = self.phase3.preference_interruption(state, text, clean)
        if pref is not None:
            return pref
        if not data.question and not entry.faq_ids and (clean in ("用药查询", "查用药记录", "复诊", "挂号登记", "流程咨询")
            or re.search(r"(?:先|改成|换成|还是想)(?:帮我)?(?:查.{0,6}药|办复诊|挂号|问流程)", clean)) and (
            state.mode != "idle" or entry.step or entry.access
        ) and not (entry.step == "intake" and clean == "挂号登记"):
            return self._restart(state, asr, suggestion, acoustic)
        if not entry.faq_ids and oral_faq(clean):
            return self.faq(state, text, nlu)
        if not entry.faq_ids and MED_ADVICE.search(clean) and MED_QUESTION.search(clean) and not re.search(
            r"(?:上次|以前|上回).*(?:什么药|哪种药|停药了吗|换药了吗)", clean,
        ):
            return self._speak_faq(state, MED_STAFF)
        if data.question and data.question.kind == "handoff" and clean in ("只保存", "只保存预问诊", "不想挂号了"):
            entry.after_intake = ""
            return self.phase3._answer_handoff(state, asr, nlu, clean, data.question, False, True)
        if data.question or entry.faq_ids:
            return None
        if nlu["intent"] == "faq" and self._is_report(text, clean):
            nlu.update(intent="unknown", status="no_match")
        if entry.step:
            if (self.is_workflow_question(clean, nlu) or nlu["intent"] == "faq") and not (
                UNSURE_DEPARTMENT.search(clean) or ASK_INTAKE.search(clean) or MED_HISTORY.search(clean)
            ):
                return self.faq(state, text, nlu)
            return self._step(state, text, clean, nlu, candidate)
        if state.mode == "registration":
            return self._registration_input(state, text, clean, nlu)
        if entry.access:
            return None
        # Keep same-turn evidence through the menu and identity detour.
        starting_care = (state.mode == "idle" and not data.asking_name and self._route(text, clean, nlu) == "care")
        if starting_care and not data.profile_id and not data.declined and self.phase3.profile_features:
            named = self._known_name(text)
            if named or candidate:
                candidate = named or candidate
                return self.phase3._ask_identity(state, candidate, (state.context["payload"], asr, nlu, data.hint),
                                                remaining=tuple(self.phase3._applicable_acoustics(state, acoustic, text, nlu)))
            status = suggestion.get("match_status")
            # A short menu choice needs no identity. Retry for a personal
            # intake, and preserve the original utterance across the detour.
            short_intake = status == "too_short" and extract_fields(text).get("chief_complaint")
            if short_intake or status in ("low_score", "ambiguous", "below_threshold", "no_templates"):
                entry.resume_booking = (asr, nlu, text, clean)
                entry.access = "care"
                if status == "too_short":
                    return self._ask_step(state, "name", "刚才声音太短，没能确认身份。请再说一次您的姓名，或说继续匿名办理。")
                return self._ask_step(state, "name", "请说您的姓名，或说继续匿名办理。")
        if state.mode == "idle" and not data.asking_name and self.phase3.profile_features and (
            clean in ("第一次来", "我是第一次来的", "我是第一次来", "建立档案", "新患者", "我第一次来")
        ):
            return self._ask_step(state, "name", "请告诉我您的姓名，也可以说继续匿名。")
        if state.mode == "idle" and not data.asking_name and self.phase3.profile_features and (
            clean.startswith("我叫") and not self._known_name(text)
        ):
            return self._name_turn(state, text, clean, suggestion)
        if state.mode == "previsit" and entry.after_intake == "triage" and self.rules.needs_staff(clean):
            return self._refer(state)
        if (state.mode == "previsit" and clean in NO_CHANGE and entry.after_intake == "followup"
                and not entry.followup_fields and not state.fields):
            return self.service._advance(state, prefix="没有可以沿用的上次症状。")
        if state.mode == "previsit" and entry.after_intake == "followup" and (
            SKIP_INTAKE.search(clean) or clean in ("跳过预问诊", "只预约", "只登记")
        ):
            return self._schedule(state)
        if starting_care:
            labels = self.phase3._applicable_acoustics(state, acoustic, text, nlu)
            if labels:
                return self.phase3._ask_acoustic(state, labels, (state.context["payload"], asr, nlu, data.hint))
        return None

    def _back(self, state):
        entry = state.phase3.services
        if state.mode == "registration":
            draft = self.service.registration.manager.session(state.task_id).draft
            if draft and draft.phase != "confirming":
                self.reopen_schedule(state, draft)
                if state.context["payload"]["expected_slot"] == "period":
                    entry.booking_slots.pop("date", None)
                    return self._submit(state)
                entry.booking_slots.pop("doctor", None)
                return self._ask_step(state, "department", "请再说一遍您想挂的科室。")
            return self.service._registration_turn(state, {"intent": "deny", "status": "ok", "slots": {}}, "", None)
        if state.mode == "previsit":
            if state.fields:
                key = next(reversed(state.fields))
                del state.fields[key]
                state.revision += 1
                state.confirmation = None
            return self.service._advance(state, prefix="好的，重新核对一下。")
        if entry.step in ("doctor", "option", "constraint"):
            entry.department = None
            entry.booking_slots.clear()
            return self._ask_step(state, "department", "请问想挂哪个科？")
        self.service.reset_task(state)
        return self._menu(state)

    def registration_reply(self, state, reply, next_context):
        body = reply["payload"]
        body["reply_text"] = body["reply_text"].replace("为您登记复诊：", "为您登记：")
        if next_context is None:
            entry = state.phase3.services
            entry.step, entry.retries = "more", 0
            body["reply_text"] += MORE
            next_context = self.service._context(reply["session_id"], reply["turn_id"] + 1, "confirming", "yes_no")
        if state.phase3.hint in ("split_question", "restate"):
            if body["action"] == "ask_date" and "可以说" in body["reply_text"]:
                body["reply_text"] = "您想哪天来？"
            body["speech_hints"] = {"rate": "slow", "key_fields": []}
        return next_context

    def _begin_access(self, state, route, text, suggestion):
        data, entry = state.phase3, state.phase3.services
        entry.access = route
        if not self.phase3.profile_features:
            return self._access_failed(state, "本次关闭了个人档案。")
        named = self._known_name(text)
        candidate = named or self.phase3._matched_profile(suggestion)
        if data.profile_id and (not candidate or candidate == data.profile_id):
            return self.identity_finished(state, True)
        if candidate and (named or not data.declined):
            return self.phase3._ask_identity(state, candidate)
        prefix = "刚才声音太短，没能确认身份。" if suggestion.get("match_status") == "too_short" else ""
        return self._ask_step(state, "name", "请说您的姓名，我帮您查找档案。也可以说继续匿名。", prefix)

    def _name_turn(self, state, text, clean, suggestion):
        entry = state.phase3.services
        named = self._known_name(text)
        if named:
            entry.step = ""
            return self.phase3._ask_identity(state, named)
        if clean in ANONYMOUS or clean in ("不建", "不需要", "跳过", "继续匿名办理"):
            state.phase3.declined = True
            entry.step = ""
            if entry.resume_booking:
                return self._resume_booking(state)
            return self._access_failed(state, "好的，本次匿名办理。")
        if clean in ("需要", "是的", "是啊", "好的", "可以", "同意", "不同意", "对的", "不对", "确认", "继续"):
            return self._ask_step(state, "name", "请说您的姓名，也可以说继续匿名。", retry=True)
        if (clean in NO_NAME or not NEW_NAME.fullmatch(clean)) and (candidate := self.phase3._matched_profile(suggestion)):
            entry.step = ""
            return self.phase3._ask_identity(state, candidate)
        match = NEW_NAME.fullmatch(clean)
        if match and clean not in NO_NAME and clean not in ("第一次来", "新患者", "我是第一次来"):
            name = match[1]
            if any(p["display_name"] == name for p in self.catalog.profiles.values()):
                return self._ask_step(state, "name", "无法唯一确定档案。请说档案编号，或说继续匿名。", retry=True)
            entry.potential_name = name
            return self._ask_step(state, "create_profile", f"没有找到{name}的档案。要以这个姓名建立本地模拟档案吗？")
        return self._ask_step(state, "name", "请再说一次姓名，也可以说继续匿名。", retry=True)

    def _resume_booking(self, state):
        entry = state.phase3.services
        args, entry.resume_booking, entry.access = entry.resume_booking, None, None
        return self._begin_care(state, *args)

    def identity_finished(self, state, confirmed):
        data, entry = state.phase3, state.phase3.services
        if entry.resume_booking:
            return self._resume_booking(state)
        if not confirmed or not data.profile_id:
            return self._access_failed(state, "本次未确认档案。")
        route, entry.access = entry.access, None
        if route == "medication":
            summary = self.phase3._last_summary(state)
            fields = summary["fields"] if summary else {}
            reports = [fields[k]["raw"] for k in ("current_medication", "medication_change")
                       if k in fields and fields[k]["status"] in ("reported", "denied")]
            rows = self.records.medications(data.profile_id, self.service.reference_date)
            parts = []
            if rows:
                latest = rows[0]["record_date"]
                names = "、".join(item["medication_name"] for item in rows if item["record_date"] == latest)
                day = date.fromisoformat(latest)
                parts.append(f"最近一份模拟处方是{day.year}年{day.month}月{day.day}日的，药品有{names}。")
            if reports:
                parts.append("最近一次您自己确认的记录是，" + "，".join(reports) + "。")
            return self.finish(state, "".join(parts) or "暂时没有查到您的用药记录。", "medication_record")
        if route == "followup":
            department, doctor = self.phase3._last_visit(data.profile_id)
            if department not in self.catalog.departments:
                return self._ask_step(state, "intake", OFFER, "暂时没有历史就诊信息。")
            entry.department = department
            title = self.catalog.departments[department]["name"]
            if doctor in self.catalog.doctors and self.catalog.doctors[doctor]["department"] == department:
                name = self.catalog.doctors[doctor]["name"]
                title += name
                entry.booking_slots["doctor"] = slot(doctor, name)
            return self._ask_step(state, "previous", f"您上次登记的是{title}。这次还想按上次的安排吗？也可以说直接预约。")
        return self._menu(state, "已确认您的档案。")

    def _begin_care(self, state, asr, nlu, text, clean):
        entry = state.phase3.services
        department = self._department(text, nlu)
        entry.booking_slots.update(self._booking_slots(state, text, nlu))
        if department and not UNSURE_DEPARTMENT.search(clean):
            return self._select_department(state, department, clean)
        if SKIP_INTAKE.search(clean):
            return self._ask_step(state, "department", "请问您想挂哪个科？")
        if PREVISIT.search(clean) and not BOOKING.search(clean):
            state.mode = "previsit"
            return self.service._advance(state) if not extract_fields(text) else self.service._on_text(state, asr, nlu)
        if UNSURE_DEPARTMENT.search(clean):
            return self._intake(state, text)
        if extract_fields(text).get("chief_complaint") and not BOOKING.search(clean):
            entry.deferred = text
            return self._ask_step(state, "intake", "我可以先记录您的情况，再帮您选科室。需要做预问诊吗？")
        if state.phase3.hint in ("split_question", "restate"):
            return self._ask_step(state, "intake", "还没选好科室的话，我可以帮您。要先做预问诊吗？")
        return self._ask_step(state, "intake", OFFER)

    def _ask_care_choice(self, state, prefix=""):
        return self._ask_step(state, "intake", OFFER, prefix)

    def _intake(self, state, text=""):
        entry = state.phase3.services
        entry.step = ""
        entry.after_intake = "triage"
        if self.rules.needs_staff(text):
            return self._refer(state)
        state.mode = "previsit"
        if text:
            self.service._update_fields(state, extract_fields(text))
        return self.service._advance(state)

    def _refer(self, state):
        # An explicit staff-only rule must not wait for a full intake or produce a recommendation.
        state.phase3.services.after_intake = ""
        return self.finish(state, STAFF_REPLY, "triage_staff")

    def draft_ready(self, state, prefix):
        # Always confirm, persist and ask for sharing before proceeding to scheduling.
        return None

    def after_summary(self, state, message, action):
        data, entry = state.phase3, state.phase3.services
        data.question = None
        state.mode = "idle"
        target, entry.after_intake = entry.after_intake, ""
        if target == "followup":
            return self._schedule(state, prefix=message)
        if target == "triage":
            choices = self.rules.choices(state.fields)
            if not choices:
                return self._ask_step(state, "department", "已有选择的话，请说科室，也可以说结束。", message + STAFF_REPLY)
            entry.departments = choices
            names = "、".join(self.catalog.departments[k]["name"] for k in choices)
            prompt = f"模拟导诊候选是{names}。" + ("需要挂这个科吗？" if len(choices) == 1 else "您想挂哪一个？")
            return self._ask_step(state, "triage", prompt, message)
        return self.finish(state, message, action)

    def _step(self, state, text, clean, nlu, candidate):
        data, entry = state.phase3, state.phase3.services
        step = entry.step
        if step == "name":
            return self._name_turn(state, text, clean, {"match_status": "matched", "profile_id": candidate})
        if step == "create_profile":
            if AFFIRMATION.fullmatch(clean) or clean in ("同意", "愿意", "建立", "是我"):
                try:
                    data.profile_id = self.records.add_profile(entry.potential_name)
                except sqlite3.Error:
                    return self.finish(state, "暂时无法建立档案，请稍后再试。", "profile_error")
                data.declined = False
                if self.service.registration:
                    self.service.registration.manager.profiles.items[data.profile_id] = self.catalog.profiles[data.profile_id]
                entry.step = ""
                if entry.access:
                    return self.identity_finished(state, True)
                return self._menu(state, "已建立本地模拟档案。")
            if no(clean):
                entry.step = ""
                if entry.resume_booking:
                    return self._resume_booking(state)
                return self._access_failed(state, "好的，不建立档案。")
        department = self._department(text, nlu)
        if step in ("intake", "department", "triage") and self.rules.needs_staff(text):
            return self._refer(state)
        if step == "intake":
            if ASK_INTAKE.search(clean):
                return self._ask_step(state, step, OFFER, "预问诊就是先记录哪里不舒服、持续多久和用药情况。")
            entry.booking_slots.update(self._booking_slots(state, text, nlu))
            if department:
                return self._select_department(state, department, clean)
            if no(clean) or SKIP_INTAKE.search(clean):
                return self._ask_step(state, "department", "请问想挂哪个科？")
            if yes(clean) or UNSURE_DEPARTMENT.search(clean) or PREVISIT.search(clean) or extract_fields(text):
                return self._intake(state, text if extract_fields(text) else entry.deferred)
        elif step == "previous":
            if department or no(clean) or "换个" in clean:
                entry.booking_slots.clear()
                if department:
                    return self._select_department(state, department, clean)
                return self._ask_step(state, "department", "这次想挂哪个科？")
            if yes(clean) or clean in NO_CHANGE or SKIP_INTAKE.search(clean) or "上次" in clean or "还是" in clean:
                if SKIP_INTAKE.search(clean):
                    return self._schedule(state)
                entry.step = ""
                entry.after_intake = "followup"
                previous = self.phase3._last_summary(state)
                return self._followup_changes(state, previous["fields"] if previous else {})
        elif step in ("department", "triage"):
            entry.booking_slots.update(self._booking_slots(state, text, nlu))
            if step == "triage":
                idx = _choice_number(clean, len(entry.departments))
                if idx is not None:
                    department = entry.departments[idx]
                if yes(clean) and len(entry.departments) == 1:
                    department = entry.departments[0]
                if no(clean):
                    return self._ask_step(state, "department", "您想改挂哪个科？也可以说取消。")
            if department:
                return self._select_department(state, department, clean)
            if UNSURE_DEPARTMENT.search(clean) or extract_fields(text).get("chief_complaint"):
                if state.last_summary == state.task_id:
                    return self.finish(state, STAFF_REPLY, "triage_staff")
                return self._intake(state, text)
            if clean in ("找人工", "去导诊台", "只保存预问诊"):
                return self.finish(state, "好的，暂不挂号。", "no_booking")
        elif step in ("doctor", "option", "constraint"):
            return self._schedule_turn(state, text, clean, nlu)
        return self._ask_step(state, step, entry.prompt, "请再说一遍。", retry=True)

    def faq(self, state, text, nlu=None):
        clean, _ = normalize(text)
        if MED_ADVICE.search(clean) and MED_QUESTION.search(clean):
            return self._speak_faq(state, MED_STAFF)
        if key := oral_faq(clean):
            self._trace(state, "faq_choice", selected=key, reason="oral_variant")
            return self._speak_faq(state, self.short_answers.get(key) or self.service.nlu.faq.entries[key]["answer"])
        return super().faq(state, text, nlu if nlu and nlu.get("intent") == "faq" else None)

    def _speak_faq(self, state, answer):
        data, entry = state.phase3, state.phase3.services
        if entry.step:
            return self._ask_step(state, entry.step, entry.prompt, answer + "我们继续。")
        if data.question or data.asking_name or entry.access or state.mode in ("registration", "previsit"):
            return super()._speak_faq(state, answer)
        return self.finish(state, answer, "faq_answer")

    def _select_department(self, state, department, clean):
        entry = state.phase3.services
        entry.department = department
        doctor = self.catalog.doctor(clean, None)
        if doctor:
            entry.booking_slots["doctor"] = slot(doctor, self.catalog.doctors[doctor]["name"])
        has_doctors = any(d["department"] == department for d in self.catalog.doctors.values())
        if has_doctors and not entry.booking_slots and not state.phase3.profile_id and not DOCTOR_SKIP.fullmatch(clean):
            return self._ask_step(state, "doctor", "有想指定的医生吗？也可以说不指定。")
        return self._schedule(state)

    def _schedule_turn(self, state, text, clean, nlu):
        entry = state.phase3.services
        department = self._department(text, nlu)
        if department and department != entry.department:
            entry.booking_slots.pop("doctor", None)
            return self._select_department(state, department, clean)
        if entry.step == "option" and yes(clean) and entry.option:
            entry.booking_slots.update(entry.option)
            return self._submit(state)
        if clean in ("不指定", "不指定医生", "医生不限", "不选医生"):
            entry.booking_slots.pop("doctor", None)
            return self._submit(state)
        if no(clean) or DOCTOR_SKIP.fullmatch(clean) or clean == "换个时间":
            if entry.step == "option":
                entry.option = None
                return self._ask_step(state, "constraint", "您想改到哪天，或者换一位医生？")
            if entry.step == "constraint":
                return self.finish(state, "好的，暂不登记。", "cancel_ack")
            entry.booking_slots.pop("doctor", None)
            return self._submit(state)
        changes = self.catalog.parse_preferences(text, None, selection=True)
        parsed = self.service.nlu.appointment_slots(text, self.service.reference_date)
        slots = {k: v for k, v in parsed.items() if k in BOOKING_FIELDS}
        if changes and ("有空" in clean or "不方便" in clean or "最好" in clean or "也可以" in clean):
            slots.pop("date", None)
            entry.booking_slots.pop("date", None)
        if changes or slots:
            if "doctor" in slots:
                entry.booking_slots.pop("doctor", None)
            if "date" in slots:
                entry.restrictions = {k: v for k, v in entry.restrictions.items() if v.key != "weekday"}
            for pref in changes.values():
                entry.restrictions = {k: p for k, p in entry.restrictions.items() if p.key != pref.key}
            entry.restrictions.update(changes)
            entry.booking_slots.update(slots)
            return self._schedule(state)
        return self._ask_step(state, entry.step, entry.prompt, "请再说一遍。", retry=True)

    def _schedule(self, state, prefix=""):
        state.mode = "idle"
        data, entry = state.phase3, state.phase3.services
        entry.step = ""
        slots = entry.booking_slots
        if not entry.department:
            return self._ask_step(state, "department", "请说要挂的科室。", prefix)
        profile = data.profile_id
        saved = self.phase3.preferences.get(profile) if profile else {}
        doctor = slots.get("doctor", {}).get("value")
        if doctor and self.catalog.doctors.get(doctor, {}).get("department") != entry.department:
            slots.pop("doctor")
            return self._ask_step(state, "doctor", "这位医生与科室不符。请换一位，或说不指定。", prefix)
        if any(v["status"] != "ok" for v in slots.values()):
            return self._submit(state, prefix)
        requested = slots.get("date", {}).get("value")
        period = slots.get("period", {}).get("value")
        if requested and requested < self.service.reference_date:
            slots.pop("date")
            return self._ask_step(state, "constraint", "这个日期已经过了。您想改到哪一天？", prefix)
        if not (saved or entry.restrictions or (profile and doctor) or (doctor and (requested or period))):
            return self._submit(state, prefix)
        options = [row for row in self.catalog.options if row["department"] == entry.department]
        if not options and not doctor:
            return self._submit(state, prefix)
        # Only explicit requirements for this visit can override a saved restriction.
        override = {p.key for p in entry.restrictions.values() if p.mode != "prefer"}
        if doctor:
            override.add("doctor")
            options = [row for row in options if row["doctor"] == doctor]
        if requested:
            override.add("weekday")
            day = "一二三四五六日"[date.fromisoformat(requested).weekday()]
            options = [row for row in options if row["weekday"] == day]
        if period:
            options = [row for row in options if row["period"] == {"morning": "上午", "afternoon": "下午"}.get(period)]
        prefs = {k: v for k, v in saved.items() if v.key not in override}
        prefs.update({k: v for k, v in entry.restrictions.items()
                      if not ((requested and v.key == "weekday") or (doctor and v.key == "doctor"))})
        _, previous = self.phase3._last_visit(profile)
        choice = self.catalog.recommend(entry.department, prefs, previous, options=options)
        if not choice:
            return self._ask_step(state, "constraint", "没有符合这些条件的模拟排班。请改时间、换医生，或说不指定医生。", prefix)
        if requested and period and doctor:
            return self._submit(state, prefix)
        base = date.fromisoformat(self.service.reference_date)
        offset = ("一二三四五六日".index(choice["weekday"]) - base.weekday()) % 7 or 7
        chosen = date.fromisoformat(requested) if requested else base + timedelta(days=offset)
        name = self.catalog.doctors[choice["doctor"]]["name"]
        department = self.catalog.departments[entry.department]["name"]
        entry.option = {"date": slot(chosen.isoformat(), chosen.isoformat()),
                        "period": slot("morning" if choice["period"] == "上午" else "afternoon", choice["period"]),
                        "doctor": slot(choice["doctor"], name)}
        access = "，电梯可达" if choice["elevator"] else "，需要走楼梯"
        prompt = (f"有一个模拟选项，{chosen.month}月{chosen.day}日周{choice['weekday']}{choice['period']}，"
                  f"{department}{name}{access}。这个安排方便吗？")
        return self._ask_step(state, "option", prompt, prefix)

    def _submit(self, state, prefix=""):
        entry = state.phase3.services
        entry.step = ""
        department = entry.department
        slots = {**entry.booking_slots, "department": slot(department, self.catalog.departments[department]["name"])}
        replies = self.service._registration_turn(state, {"intent": "book", "slots": slots, "status": "ok"}, "", None)
        if prefix:
            replies[0]["payload"]["reply_text"] = prefix + replies[0]["payload"]["reply_text"]
        return replies

    def reopen_schedule(self, state, draft, updates=None):
        """Transfer uncommitted slots to C, retiring the old D confirmation snapshot."""
        updates = updates or {}
        entry = state.phase3.services
        entry.department = updates.get("department", {}).get("value", draft.value("department"))
        entry.booking_slots = {
            k: updates[k] if k in updates else slot(draft.value(k), draft.slots[k].raw)
            for k in BOOKING_FIELDS if k in updates or draft.value(k)
        }
        self.service.registration.manager.sessions.pop(state.task_id, None)
        state.mode = "idle"

    def _registration_input(self, state, text, clean, nlu):
        draft = self.service.registration.manager.session(state.task_id).draft
        if not draft or nlu["intent"] == "faq":
            return None
        current = draft.slots["date"]
        if current.status == "ambiguous":
            idx = _choice_number(clean, len(current.candidates))
            if idx is not None:
                nlu.update(intent="provide_slot", status="ok", slots={"date": slot(current.candidates[idx]["value"], text)})
        if nlu["intent"] == "unknown" and clean:
            parsed = self.service.nlu.appointment_slots(text, self.service.reference_date)
            if parsed:
                nlu.update(intent="correct", status="ok", slots=parsed)
        if nlu["intent"] in ("correct", "provide_slot", "book"):
            slots = nlu["slots"]

            def current_value(key):
                return slots[key].get("value") if key in slots else draft.value(key)

            doctor, day, period = (current_value(k) for k in ("doctor", "date", "period"))
            dept = current_value("department")
            mismatch = doctor and self.catalog.doctors.get(doctor, {}).get("department") != dept
            if mismatch or (day and day < self.service.reference_date) or (day and period and doctor):
                self.reopen_schedule(state, draft, slots)
                return self._schedule(state)
        return None
