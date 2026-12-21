"""Profile, advisory and consent turns in the pre-visit dialogue."""

from dataclasses import dataclass, field
import re
import sqlite3

from .nlu import AFFIRMATION, NEGATION, make_event, normalize
from .previsit import CORRECTION, LABELS, PROMPTS, SKIP, UNKNOWN, FieldValue, extract_fields
from .profiles import ProfileCatalog, ProfilePreferences
from .services import MENU_RESET, UNSURE_DEPARTMENT, ServiceFlow, ServiceSession


SIDE_EVENTS = ("PARALINGUISTIC_RESULT", "PROFILE_SUGGESTION", "ACOUSTIC_EVENT_RESULT")
ACOUSTIC_LABELS = {"cough": "咳嗽", "throat_clear": "清嗓"}
ACOUSTIC_DENIAL = re.compile(
    r"^(?:(?:刚才|刚刚)(?:的)?(?:那声|咳嗽声?|清嗓声?)?)?"
    r"(?:(?:并)?不是我(?:本人)?(?:的|咳的|在咳嗽?|发出?的)?|我(?:并)?没(?:有)?(?:咳嗽?|清嗓)|"
    r"(?:并)?没有|(?:是)?(?:别人|旁人|旁边的人)(?:咳的|发出?的)?)"
    r"(?:是(?:别人|旁人|旁边的人)(?:咳的|发出?的)?)?[啊呀呢]?$"
)
SHORT_PROMPTS = {
    "chief_complaint": "哪里不舒服？",
    "duration": "多久了？",
    "current_medication": "这次用药了吗？忘了可以跳过。",
}
SHARE_QUESTION = "这次记录已在本机保存。您同意让医生查看这份摘要吗？"
PROFILE_REQUEST = re.compile(r"(?:使用|确认|绑定|查找|选择|切换|更换)(?:一下)?(?:本人|我的|患者)?档案|^换人$")
PROFILE_NAME = re.compile(r"^(?:我叫|我是|本人是|我用|切换到|档案是)(.+)$")
ANONYMOUS = ("匿名", "退出档案", "不用档案", "不使用档案", "继续匿名", "不读档案")
HISTORY_QUESTION = re.compile(r"(?:查看|查|读|问|说说)(?:我)?(?:的)?(?:上次|上回|以前)(?:的)?(?:记录|用药|摘要|医生)|"
                              r"上次(?:是)?(?:哪个|哪位|什么)医生|上次(?:用了|吃了|用的|吃的)(?:什么|哪种)药")
SAME_MEDICATION = re.compile(r"(?:用药|吃的药|药)(?:情况)?(?:还是|和|跟|同)?(?:上次|上回)(?:一样|相同|相同的)?|"
                             r"^(?:还是|跟|和|同)?(?:上次|上回)(?:的|一样|相同)?$")
PREF_QUERY = re.compile(r"^(?:查看|查|有哪些|说说|告诉我|看看)(?:一下)?(?:我|我的)?(?:就医|复诊|就诊)?偏好(?:是什么|有哪些)?$|^我的偏好(?:是什么|有哪些)$")
PREF_CLEAR = re.compile(r"^(?:清除|删除|取消|忘掉|清空).*(?:偏好|限制)$")
PREF_SAVE = re.compile(r"记(?:住|下|下来)|存(?:下|起来|为)|保存|偏好(?:改|设)|以后|每次|今后|平时|一向|我(?:习惯|常选)")
OPTION_REQUEST = re.compile(r"推荐|安排建议|帮我选|什么(?:时间|选项)合适|(?:有哪些|还有什么)(?:复诊|就诊|其他)?(?:安排|选项|时间)")
VISIT_CONSTRAINT = re.compile(r"周[一二三四五六日天1-7].*(?:有空|没空|不便|可以来|不能来)|"
                              r"(?:必须|需要|最好|只要).*?(?:电梯|无障碍|医生)")
FIELD_WORDS = {
    "weekday": re.compile(r"星期|周[一二三四五六日天]|时间|日期|哪天"),
    "doctor": re.compile(r"医生|大夫"),
    "elevator": re.compile(r"电梯|无障碍"),
}
SHARE_YES = ("我同意", "同意", "同意交接", "我同意交接", "同意给医生看", "我同意给医生看",
             "同意把摘要给医生看", "我同意把摘要给医生看", "可以给医生看", "给医生看", "允许交接", "同意共享")
SHARE_NO = ("不同意", "我不同意", "不用交接", "不交接", "不要交接", "不分享", "不共享", "不给医生看",
            "不要给医生看", "只保存", "先不交接", "只在本机保存")


@dataclass
class Question:
    kind: str
    text: str
    resume: tuple | None = None
    target: str | None = None
    tries: int = 0
    remaining: tuple[str, ...] = ()


@dataclass
class ProfileSession:
    profile_id: str | None = None
    declined: bool = False
    asking_name: bool = False
    name_attempts: int = 0
    question: Question | None = None
    sides: dict = field(default_factory=dict)
    hint: str | None = None
    split_medication: bool = False
    heard: set[str] = field(default_factory=set)
    selection: tuple | None = None
    recommended_department: str | None = None
    services: ServiceSession | None = None


class Phase3Dialogue:
    def __init__(self, service, *, profiles, options, profile_features, unified_services, service_model,
                 triage_rules_path, service_observer, medication_path=None):
        self.service = service
        self.catalog = ProfileCatalog(profiles, options)
        self.preferences = ProfilePreferences(service.store.conn)
        self.profile_features = profile_features
        self.publish_handoff = None
        self.services = None
        options = dict(model=service_model, rules_path=triage_rules_path, observer=service_observer)
        if service.continuous:
            from .clinic import ClinicFlow
            self.services = ClinicFlow(self, medication_path=medication_path, custom_profiles=profiles is not None,
                                       **options)
        elif unified_services:
            self.services = ServiceFlow(self, **options)

    def new_session(self):
        return ProfileSession(services=self.services.session_type() if self.services else None)

    @staticmethod
    def accept_side_result(state, name, payload):
        if name not in state.phase3.sides:
            state.phase3.sides[name] = payload

    def handle_turn(self, state, asr, nlu):
        data = state.phase3
        sides, data.sides = data.sides, {}
        flow = sides.get("PARALINGUISTIC_RESULT", {})
        data.hint = flow.get("interaction_hint") if flow.get("status") == "ok" else None
        text = (asr.get("final_text") or "") if asr["status"] == "ok" else ""
        clean, _ = normalize(text)
        suggestion = sides.get("PROFILE_SUGGESTION", {})
        if self.service.continuous:
            handled = self.services.before_turn(state, asr, nlu, text, clean, suggestion,
                                                sides.get("ACOUSTIC_EVENT_RESULT", {}))
            if handled is not None:
                return handled
            data = state.phase3
        if data.question:
            candidate = self._matched_profile(suggestion)
            if data.question.kind == "handoff" and data.profile_id and candidate and candidate != data.profile_id:
                return self._answer_handoff(state, asr, nlu, "", data.question, False, True)
            if self.services and nlu["intent"] != "cancel":
                if data.services.faq_ids:
                    return self.services._clarify_faq(state, text, clean)
                if self.services.is_workflow_question(clean, nlu):
                    return self.services.faq(state, text, nlu)
            return self._answer_question(state, asr, nlu, clean)
        if nlu["intent"] == "cancel":
            return self.service._on_text(state, asr, nlu)
        if state.mode == "registration":
            if self.services and data.services.faq_ids:
                return self.services._clarify_faq(state, text, clean)
            if self.services and (nlu["intent"] == "faq" or self.services.is_workflow_question(clean, nlu)):
                return self.services.faq(state, text, nlu)
            return self.service._on_text(state, asr, nlu)

        acoustic = sides.get("ACOUSTIC_EVENT_RESULT", {})
        if self.services:
            entry = data.services
            if data.asking_name and self.services.is_workflow_question(clean, nlu):
                return self.services.faq(state, text, nlu)
            if not (entry.access or entry.booking or entry.faq_ids):
                named = PROFILE_NAME.fullmatch(clean)
                if clean in ANONYMOUS or PROFILE_REQUEST.search(clean) or data.asking_name or (
                    named and self.catalog.named_profile(named[1])
                ) or PREF_QUERY.search(clean) or PREF_CLEAR.search(clean) or PREF_SAVE.search(clean):
                    if self.profile_features:
                        result = self._profile_turn(state, text, clean, asr, nlu, {}, acoustic)
                        if result is not None:
                            return result
                if clean not in MENU_RESET and not UNSURE_DEPARTMENT.search(clean) and (
                    data.selection is not None or (
                        nlu["intent"] not in ("book", "faq") and VISIT_CONSTRAINT.search(clean)
                    ) or (OPTION_REQUEST.search(clean) and self.catalog.department(clean))
                ):
                    result = self._recommend(state, text, clean)
                    if result is not None:
                        return result
            result = self.services.handle(state, asr, nlu, text, clean, suggestion)
            if result is not None:
                return result
        if self.profile_features:
            result = self._profile_turn(state, text, clean, asr, nlu, suggestion, acoustic)
            if result is not None:
                return result
        elif clean in ANONYMOUS or PROFILE_REQUEST.search(clean) or PROFILE_NAME.fullmatch(clean):
            return self._repeat(state, "本次关闭了档案和偏好。")
        if OPTION_REQUEST.search(clean) or data.selection is not None or (
            nlu["intent"] not in ("book", "faq") and VISIT_CONSTRAINT.search(clean)
        ):
            result = self._recommend(state, text, clean)
            if result is not None:
                return result
        labels = self._applicable_acoustics(state, acoustic, text, nlu)
        if labels:
            return self._ask_acoustic(state, labels, (state.context["payload"], asr, nlu, data.hint))
        return self.service._on_text(state, asr, nlu)

    def _profile_turn(self, state, text, clean, asr, nlu, suggestion, acoustic):
        data = state.phase3
        if clean in ANONYMOUS:
            if data.profile_id:
                self._clear_person(state)
            data.profile_id, data.declined, data.asking_name = None, True, False
            return self._repeat(state, "好的，我们匿名继续。")

        named = PROFILE_NAME.fullmatch(clean)
        profile_id = self.catalog.named_profile(named[1] if named else clean) if named or data.asking_name else None
        if profile_id or data.asking_name:
            if profile_id:
                data.asking_name = False
                return self._ask_identity(state, profile_id)
            if data.name_attempts >= self.service.max_retries:
                data.asking_name, data.declined = False, True
                return self._repeat(state, "暂时无法确认档案，我们匿名继续。")
            data.name_attempts += 1
            return self.service._reply(state, "没找到唯一档案。请说模拟档案姓名，或说继续匿名。",
                                       "ask_profile_name", phase="collecting", expected="profile_name")
        if PROFILE_REQUEST.search(clean):
            previous = data.profile_id
            if previous or re.search(r"切换|更换|换人", clean):
                self._clear_person(state)
            data.profile_id, data.asking_name, data.declined = None, True, False
            data.name_attempts = 0
            return self.service._reply(state, "请说模拟档案姓名，也可以说继续匿名。",
                                       "ask_profile_name", phase="collecting", expected="profile_name")

        candidate = self._matched_profile(suggestion)
        if (candidate and candidate != data.profile_id and not data.declined
                and asr["status"] == "ok" and nlu["intent"] != "faq"
                and state.context["payload"]["dialog_phase"] != "confirming"):
            return self._ask_identity(
                state, candidate, (state.context["payload"], asr, nlu, data.hint),
                remaining=tuple(self._applicable_acoustics(state, acoustic, text, nlu)),
            )

        if HISTORY_QUESTION.search(clean):
            return self._history_reply(state, clean)
        if PREF_QUERY.search(clean) or PREF_CLEAR.search(clean) or PREF_SAVE.search(clean):
            return self._preference_turn(state, text, clean)
        return None

    def _matched_profile(self, suggestion):
        candidate = suggestion.get("profile_id")
        if (suggestion.get("match_status") == "matched" and isinstance(candidate, str)
                and candidate in self.catalog.profiles):
            return candidate
        return None

    def _ask_identity(self, state, target, resume=None, *, remaining=()):
        name = self.catalog.profiles[target]["display_name"]
        prompt = f"请问您是{name}本人吗？" if self.service.continuous else f"您确认使用{name}的模拟档案吗？"
        return self._ask(state, Question("identity", prompt,
                                         resume, target, remaining=remaining))

    def _ask_acoustic(self, state, labels, resume):
        label, *remaining = labels
        state.phase3.heard.add(label)
        return self._ask(state, Question(
            "acoustic", f"刚才的{ACOUSTIC_LABELS[label]}声是您本人发出的吗？",
            resume, label, remaining=tuple(remaining),
        ))

    def _ask(self, state, question):
        state.phase3.question = question
        return self.service._reply(state, question.text, f"ask_{question.kind}", phase="confirming")

    def _answer_question(self, state, asr, nlu, clean):
        data = state.phase3
        question = data.question
        yes = bool(AFFIRMATION.fullmatch(clean))
        no = bool(NEGATION.fullmatch(clean))
        if question.kind == "handoff":
            return self._answer_handoff(state, asr, nlu, clean, question, yes, no)
        if nlu["intent"] == "cancel":
            data.question = None
            return self.service._on_text(state, asr, nlu)
        if question.kind == "identity":
            yes = yes or clean in ("是我", "是本人", "确认使用", "是我本人", "就是我")
            no = no or clean in ANONYMOUS or clean in ("不是我", "不是本人", "我不是", "认错人了")
        elif question.kind == "acoustic":
            yes = yes or clean in ("是我", "是我的", "是我咳的", "是我发出的", "是我本人")
            no = no or bool(ACOUSTIC_DENIAL.fullmatch(clean)) or clean == "和我无关" or clean.startswith("不是我")
        elif question.kind == "acoustic_symptom":
            no = no or clean in ("并没有", "没有", "不是症状", "不记录", "不用记录")
        if not yes and not no and question.tries < self.service.max_retries:
            question.tries += 1
            return self._ask(state, question)

        data.question = None
        if question.kind == "identity":
            if data.profile_id and data.profile_id != question.target:
                self._clear_person(state)
                data.profile_id = None
                if question.resume:
                    previous, deferred, _, hint = question.resume
                    previous = {**previous, "dialog_phase": "idle", "question_type": "open",
                                "expected_slot": None, "expected_slots": []}
                    context = {**state.context, "payload": previous}
                    deferred_event = make_event("ASR_FINAL", context["session_id"], context["turn_id"], deferred)
                    question.resume = previous, deferred, self.service.nlu.process(deferred_event, context)["payload"], hint
            if yes:
                data.profile_id, data.declined = question.target, False
            elif data.profile_id is None:
                data.declined = True
            if self.services and data.services.access:
                return self.services.identity_finished(state, yes)
            if question.remaining:
                return self._ask_acoustic(state, question.remaining, question.resume)
            message = "档案已确认。" if yes else "好的，继续本次对话。"
        elif question.kind == "acoustic_symptom":
            if yes and "associated_symptoms" not in state.fields:
                label = ACOUSTIC_LABELS[question.target]
                self.service._update_fields(state, {"associated_symptoms": FieldValue(label, label, source="confirmed_acoustic")})
            if question.remaining:
                return self._ask_acoustic(state, question.remaining, question.resume)
            message = "我们继续刚才的记录。"
        else:
            if yes:
                recorded = state.fields.get("acoustic_events")
                label = ACOUSTIC_LABELS[question.target]
                value = f"{recorded.value}、{label}" if recorded else label
                self.service._update_fields(state, {
                    "acoustic_events": FieldValue(value, value, source="confirmed_acoustic"),
                })
                if self.service.continuous and label not in (question.resume[1].get("final_text") or ""):
                    return self._ask(state, Question("acoustic_symptom", f"{label}也是您这次想记录的不适吗？",
                                                     question.resume, question.target, remaining=question.remaining))
            if question.remaining:
                return self._ask_acoustic(state, question.remaining, question.resume)
            message = "我们继续本次预问诊。"
        if question.resume:
            payload, previous_asr, previous_nlu, data.hint = question.resume
            state.context = {**state.context, "payload": payload}
            if data.hint:
                data.sides["PARALINGUISTIC_RESULT"] = {"status": "ok", "interaction_hint": data.hint}
            return self.handle_turn(state, previous_asr, previous_nlu)
        if self.service.continuous and question.kind == "identity" and state.mode == "idle":
            return self.services._menu(state, message)
        return self._repeat(state, message)

    @staticmethod
    def _clear_person(state):
        state.fields.clear()
        state.confirmation = None
        state.revision += 1
        state.reprompts = 0
        state.mode = "idle"
        data = state.phase3
        data.heard.clear()
        data.selection = None
        data.recommended_department = None
        data.split_medication = False
        if data.services:
            data.services = type(data.services)(access=data.services.access)

    @staticmethod
    def _acoustic_labels(result, heard):
        if result.get("status", "ok") != "ok" or not isinstance(result.get("events"), list):
            return []
        labels = (row.get("label") for row in result["events"] if isinstance(row, dict))
        return list(dict.fromkeys(label for label in labels if isinstance(label, str) and
                                  label in ACOUSTIC_LABELS and label not in heard))

    def _applicable_acoustics(self, state, result, text, nlu):
        if (state.context["payload"]["dialog_phase"] == "confirming" or nlu["intent"] in ("book", "faq")
                or not (state.mode == "previsit" or extract_fields(text))):
            return []
        return self._acoustic_labels(result, state.phase3.heard)

    def _repeat(self, state, message, action="profile_or_preference"):
        if state.mode == "previsit":
            return self.service._advance(state, prefix=message)
        return self.service._reply(state, message, action)

    def _last_summary(self, state):
        profile = state.phase3.profile_id
        return (self.service.store.latest_for_profile(profile, except_session=state.task_id)
                if profile else None)

    def _last_visit(self, profile):
        if not profile:
            return None, None
        recent = self.service._registration().latest_for_profile(profile)
        if recent:
            return recent["department"], recent["doctor"]
        seed = self.catalog.profiles[profile]
        return seed.get("last_department"), seed.get("last_doctor")

    def _history_reply(self, state, clean):
        profile = state.phase3.profile_id
        if not profile:
            return self._repeat(state, "请先说使用档案并确认本人身份，才能查阅上次记录。")
        if "医生" in clean:
            _, last_doctor = self._last_visit(profile)
            historical = self.catalog.doctors.get(last_doctor)
            return self._repeat(state, f"档案记录上次是{historical['name']}。" if historical else "档案里没有上次医生。")
        summary = self._last_summary(state)
        fields = summary["fields"] if summary else {}
        if "药" in clean:
            fields = {key: value for key, value in fields.items() if key == "current_medication"}
        parts = [f"{LABELS[key]}{value['raw'] if value['status'] == 'denied' else value['value']}"
                 for key, value in fields.items() if value["status"] in ("reported", "denied")]
        return self._repeat(state, "上次确认的记录是，" + "，".join(parts) + "。" if parts else "没有可读的上次确认记录。")

    def preference_interruption(self, state, text, clean):
        data = state.phase3
        if (not data.question and (data.services.step in ("option", "constraint", "doctor", "previous")
                or (state.mode == "registration" and not data.services.step))
                and (PREF_SAVE.search(clean) or PREF_QUERY.search(clean) or PREF_CLEAR.search(clean))):
            message = self._preference_message(state, text, clean)
            if message:
                if data.services.step in ("option", "constraint", "doctor") and data.profile_id:
                    return self.services._schedule(state, prefix=message)
                if (state.mode == "registration" and data.profile_id and PREF_SAVE.search(clean)
                        and state.context["payload"]["expected_slot"] in ("date", "period")):
                    draft = self.service.registration.manager.session(state.task_id).draft
                    if draft and draft.value("department"):
                        self.services.reopen_schedule(state, draft)
                        return self.services._schedule(state, prefix=message)
                return self.services._speak_faq(state, message)
        return None

    def _preference_turn(self, state, text, clean):
        message = self._preference_message(state, text, clean)
        return self._repeat(state, message) if message else None

    def _preference_message(self, state, text, clean):
        profile = state.phase3.profile_id
        query, clear = PREF_QUERY.search(clean), PREF_CLEAR.search(clean)
        _, last_doctor = self._last_visit(profile) if not (query or clear) else (None, None)
        changes = self.catalog.parse_preferences(text, last_doctor)
        if not (query or clear or changes):
            return None
        if not profile:
            return "请先说使用档案并确认本人身份。也可以只为这次选择复诊选项。"
        known = self.preferences.get(profile)
        if query:
            labels = "，".join(self.catalog.describe(item) for item in known.values())
            return "档案中的偏好是，" + labels + "。" if labels else "这个档案还没有就医偏好。"
        if clear:
            fields = {key for key, pattern in FIELD_WORDS.items() if pattern.search(clean)}
            changes = {key: None for key, item in known.items() if not fields or item.key in fields}
            message = "已清除指定偏好。"
        else:
            if re.search(r"修改|更改|改成|改为|改一下", clean):
                updated_fields = {item.key for item in changes.values()}
                changes = {**{key: None for key, item in known.items() if item.key in updated_fields}, **changes}
            message = "已记录偏好，" + "，".join(self.catalog.describe(item) for item in changes.values() if item) + "。"
        try:
            self.preferences.update(profile, state.context["session_id"], state.context["turn_id"], changes, text)
        except sqlite3.Error:
            message = "刚才没能保存偏好，请再试一次。"
        return message

    def _recommend(self, state, text, clean):
        data = state.phase3
        department = self.catalog.department(clean)
        previous_department, last_doctor = self._last_visit(data.profile_id)
        changes = self.catalog.parse_preferences(text, last_doctor, selection=True)
        for key, pattern in FIELD_WORDS.items():
            if pattern.search(clean) and re.search(r"不限|随便|都可以|不需要|不用", clean):
                changes[f"{key}:require"] = None
                changes[f"{key}:exclude"] = None
                changes[f"{key}:prefer"] = None
        if data.selection and not OPTION_REQUEST.search(clean) and not (changes or department):
            if clean not in ("取消推荐", "不用推荐了"):
                return None
            data.selection = None
            return self._repeat(state, "已退出选项推荐。")
        old_department, previous = data.selection or (None, {})
        recent = None if OPTION_REQUEST.search(clean) else data.recommended_department
        department = department or old_department or recent or previous_department
        changed_hard = {key.split(":")[0] for key in changes if not key.endswith(":prefer")}
        current = {**{key: item for key, item in previous.items()
                     if key.endswith(":prefer") or key.split(":")[0] not in changed_hard}, **changes}
        saved = self.preferences.get(data.profile_id) if data.profile_id else {}
        current_hard = {key.split(":")[0] for key in current if not key.endswith(":prefer")}
        saved = {key: item for key, item in saved.items() if key.endswith(":prefer") or item.key not in current_hard}
        effective = {key: item for key, item in {**saved, **current}.items() if item is not None}
        option = self.catalog.recommend(department, effective, last_doctor)
        data.selection = None if option else (department, current)
        if not option:
            return self.service._reply(
                state, "现在没有符合这些条件的模拟选项。您愿意改到哪天，或放宽哪项要求？",
                "option_conflict", phase="collecting", expected="visit_option",
            )
        data.recommended_department = option["department"]
        if state.mode == "previsit":
            return self._repeat(state, self.catalog.speak_option(option))
        return self.service._reply(state, self.catalog.speak_option(option), "visit_option")

    def prompts(self, state):
        data = state.phase3
        if data.hint == "split_question" and "current_medication" not in state.fields:
            data.split_medication = True
        prompts = dict(SHORT_PROMPTS if data.hint in ("restate", "split_question") else PROMPTS)
        if data.split_medication:
            prompts["current_medication"] = "这次用药了吗？"
            prompts["medication_change"] = "最近有换药或停药吗？"
        return prompts

    def medication_updates(self, state, text, expected, updates):
        data = state.phase3
        clean, positions = normalize(text)
        if expected == "medication_change":
            current = updates.pop("current_medication", None)
            if current:
                updates["medication_change"] = current
            elif clean in ("有", "换过", "停过") or clean in ("没有", "没", "没有过", "没换", "没停"):
                updates["medication_change"] = FieldValue(clean, text, "reported" if clean in (
                    "有", "换过", "停过",
                ) else "denied")
            elif UNKNOWN.fullmatch(clean) or SKIP.fullmatch(clean):
                updates["medication_change"] = FieldValue(None, text, "skipped" if SKIP.fullmatch(clean) else "unknown")
        if data.split_medication and expected == "current_medication" and clean in ("有", "吃了", "用过", "吃过"):
            updates["current_medication"] = FieldValue("有用药", text)
        reference = SAME_MEDICATION.search(clean)
        if reference and (expected == "current_medication" or "药" in clean):
            # A bare reference can resemble a drug name to the generic extractor.
            # Keep an explicit current report elsewhere in the same utterance.
            remaining = text[:positions[reference.start()]] + "，" + text[positions[reference.end() - 1] + 1:]
            current = extract_fields(remaining, expected).get("current_medication")
            updates.pop("current_medication", None)
            if current:
                updates["current_medication"] = current
            elif data.profile_id:
                last = self._last_summary(state)
                prior = last["fields"].get("current_medication") if last else None
                if prior and prior["status"] in ("reported", "denied"):
                    updates["current_medication"] = FieldValue(
                        prior["value"], prior["raw"], prior["status"], "confirmed_history",
                    )
        return updates

    @staticmethod
    def speech_hints(state, text, confirmation_revision):
        protected = []
        if confirmation_revision is not None:
            protected = [{"field": key, "spoken_text": item.raw if key == "current_medication" else item.value}
                         for key, item in state.fields.items()
                         if key in ("chief_complaint", "duration", "current_medication")
                         and item.status == "reported"]
            protected = [item for item in protected if item["spoken_text"] and item["spoken_text"] in text]
        if protected or state.phase3.hint in ("restate", "split_question"):
            return {"rate": "slow" if state.phase3.hint in ("restate", "split_question") else "normal", "key_fields": protected}
        return None

    def offer_handoff(self, state):
        if self.publish_handoff:
            try:
                self.publish_handoff(state.context["session_id"], False)
            except (OSError, sqlite3.Error, ValueError):
                pass
        return self._ask(state, Question("handoff", SHARE_QUESTION))

    def _answer_handoff(self, state, asr, nlu, clean, question, yes, no):
        session_id, turn_id = state.task_id, state.context["turn_id"]
        if not no and (CORRECTION.search(clean) or re.search(r"^(?:先)?(?:改|更正|修改|不对)", clean)):
            state.phase3.question = None
            state.context = {**state.context, "payload": {
                **state.context["payload"], "dialog_phase": "collecting", "question_type": "open",
            }}
            if extract_fields(asr["final_text"]):
                return self.service._on_text(state, asr, nlu)
            return self.service._reply(state, "好的，您想更正哪一项？", "ask_correction", phase="collecting")
        yes = yes or clean in SHARE_YES
        no = no or clean in SHARE_NO or nlu["intent"] == "cancel"
        if not yes and not no and question.tries < self.service.max_retries:
            question.tries += 1
            return self._ask(state, question)
        try:
            self.service.store.set_consent(session_id, state.revision, turn_id, yes)
            if self.publish_handoff:
                self.publish_handoff(state.context["session_id"], yes)
        except (OSError, sqlite3.Error, ValueError):
            if question.tries < self.service.max_retries:
                question.tries += 1
                question.text = "记录已保存。交接服务暂时无法更新。您要重试交接吗？"
                return self._ask(state, question)
            if self.service.continuous:
                return self.services.after_summary(state, "记录已保存，本次未能完成交接。", "handoff_error")
            return self.service._reply(state, "记录已保存，本次未能完成交接。", "handoff_error", end=True)
        if self.service.continuous:
            message = "已记录您的授权。" if yes else "好的，记录只保存在本机。"
            return self.services.after_summary(state, message, "handoff_authorized" if yes else "handoff_declined")
        if yes:
            spoken = "已授权医生查看这份摘要。" if self.publish_handoff else "已记录您对这份摘要的授权。"
            return self.service._reply(state, spoken, "handoff_authorized", end=True)
        return self.service._reply(state, "好的，本次摘要仅保存在本机。", "handoff_declined", end=True)
