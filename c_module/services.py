"""The four-service entry and its transitions into existing C workflows."""

from dataclasses import dataclass, field
import json
from pathlib import Path
import re

from .nlu import AFFIRMATION, CHECK_IN_ASR_VARIANT, DATE_EXPRESSION, NEGATION, load_data, normalize
from .previsit import FieldValue, LABELS, extract_fields
from .service_model import CLARIFY, SERVICE_ROUTES


MENU = "您好，您想问就医流程、查用药记录、继续上次复诊，还是做预问诊或挂号？"
MENU_ALIASES = {
    "流程咨询": "faq", "咨询流程": "faq", "问流程": "faq", "就医流程": "faq",
    "用药咨询": "medication", "药物咨询": "medication", "查用药记录": "medication",
    "复问诊": "followup", "继续复诊": "followup", "继续上次复诊": "followup",
    "预问诊与挂号": "care", "预问诊和挂号": "care", "做预问诊或挂号": "care",
    "预问诊": "care", "挂号": "care", "预约": "care", "开始预问诊": "care",
}
MENU_RESET = ("返回菜单", "重新选服务", "换个服务", "主菜单", "有哪些服务")
GENERIC = re.compile(r"^(?:我(?:是)?(?:想|来|要|过来|刚来)?|就是|来)?(?:来)?(?:看病|就诊|复诊|复查)(?:的|了|啊|呀|吧)?$")
BOOKING = re.compile(r"挂哪|挂什么科|挂哪个科|挂哪一科|不知道挂|选科室|推荐科室|帮我挂|我要挂|我想挂|预约|挂号|那个号")
UNSURE_DEPARTMENT = re.compile(
    r"挂(?:哪(?:个|一)?科|什么科)|(?:不知道|不清楚|不确定|没选好).{0,6}(?:挂|选|科室)|推荐.{0,5}科室"
)
PREVISIT = re.compile(r"预问诊|记录(?:一下|这次|本次)?(?:不舒服|不适|症状)")
PAST_DEPARTMENT = re.compile(r"上次|上回|以前|过去|之前|曾经|当时")
CURRENT_DEPARTMENT = re.compile(r"这次|这回|本次|现在|改成|换成|想挂|要挂|预约|想约")
BOOKING_TIME = re.compile(r"有空|方便来|能来|能到|(?:改|约)(?:成|为|到)?|(?:上|下|晚)午$")
BOOKING_FIELDS = ("date", "period", "doctor")
FOLLOWUP = re.compile(r"复问诊|继续(?:上次|上回|之前)?复诊|接着上次|查(?:看)?(?:一下)?上次(?:复诊|的)?(?:记录|摘要|医生)|上次.*(?:哪位|哪个)医生")
PROCESS_TIMING = re.compile(r"提前.*(?:到医院|到院|到门诊|来医院|来门诊|来复诊)|(?:到医院|到院|到门诊|复诊|报到).*提前")
WORKFLOW_TOPIC = re.compile(r"流程|医院|门诊|复诊|签到|报到|取号|挂号|预约|缴费|报销|医保|窗口|大厅|报告|电梯")
EXTERNAL_DOCUMENT_SERVICE = re.compile(
    r"(?:补办|挂失|注销|换领|申领|重新办理)(?:我(?:自己)?的|一张|一份|一下|新的|丢失的)*(?:医保卡|社保卡|身份证)|"
    r"(?:医保卡|社保卡|身份证)(?:丢了|遗失了|找不到了|过期了|掉了|怎么|咋|在哪里|在哪|要|想|能不能|可以|如何)*"
    r"(?:补办|挂失|注销|换领|申领|重新办理)(?!挂号|预约|登记)"
)
DOCUMENTS_TO_BRING = re.compile(
    r"(?:要带|得带|该带|需要带|准备带|需要准备|携带|捎点|捎带|拿上).{0,5}"
    r"(?:什么|啥|哪些|哪些个|东西|材料|证件|身份证|病历|检查报告)"
)
MED_QUERY = re.compile(r"用药记录|吃药记录|用药咨询|药物咨询|查.*(?:用药|处方|药单)|"
                       r"(?:上次|上回|以前).*(?:什么药|哪种药|哪一个药|用药|处方|药单|换药|停药)|我吃过什么药")
MED_ADVICE = re.compile(
    r"(?:停药|停用|减药|加量|减量|加药|换药|剂量|几片|几粒|漏服|吃多少|用多少|怎么吃|怎么服|副作用|能一起吃|"
    r"还要.*(?:用药|吃药)|要不要.*(?:药|吃)|可以.*(?:吃|服用).*药|能.*(?:吃|服用).*药|"
    r"(?:药|药片).*(?:照旧|照常|还吃|该吃|继续服|继续吃|吃不吃))"
)
MED_QUESTION = re.compile(r"能不能|可不可以|可以|能否|要不要|还要|怎么|多少|吗$|能.*[吗吧]$")
NO_NAME = ("不知道", "不知道姓名", "不记得", "记不清", "说不清", "不知道怎么说", "不方便说", "忘了",
           "没听清", "用声纹", "声纹识别", "用声音识别", "跳过", "跳过姓名")
ANONYMOUS = ("匿名", "继续匿名", "不用档案", "退出档案", "不查了", "不查档案", "先不查")
NO_CHANGE = ("没变化", "没有变化", "情况没变", "还是一样", "和上次一样", "跟上次一样", "症状和上次一样")
FAQ_REFUSAL = "这个问题不在本地流程问答库，您可以咨询现场工作人员。"
STAFF_REPLY = "根据目前的信息，建议先请现场导诊人员协助确认科室。"
MED_STAFF = "有关用药、停药或剂量的决定，请咨询医生或药师。"
SUPERVISED_FAQS = {
    "pre_visit_medication": MED_STAFF,
    "fasting_prep": "请按本次检查通知上的准备要求办理，拿不准时向医护人员确认。",
}


def _choice_number(text, limit):
    match = re.fullmatch(r"(?:我选|选|第)?([一二三四1-4])(?:个|项|号)?(?:吧|就行)?", text)
    if match:
        number = "一二三四".index(match[1]) + 1 if match[1] in "一二三四" else int(match[1])
        return number - 1 if number <= limit else None
    return None


@dataclass
class ServiceSession:
    route: str = "menu"
    menu_tries: int = 0
    clarifying_visit: bool = False
    access: str | None = None
    candidate: str | None = None
    name_tries: int = 0
    followup_fields: dict = field(default_factory=dict)
    booking: str | None = None
    booking_slots: dict = field(default_factory=dict)
    departments: tuple[str, ...] = ()
    faq_ids: tuple[str, ...] = ()
    faq_tries: int = 0


class DepartmentRules:
    def __init__(self, departments, path):
        config = json.loads(Path(path).read_text(encoding="utf-8-sig")) if path else load_data("triage_rules.json")
        self.staff_terms = self._terms(config["staff_terms"], allow_empty=True)
        self.rules = []
        for item in config["rules"]:
            if item["department"] not in departments:
                raise ValueError("模拟导诊规则指向了没有配置的科室")
            self.rules.append((item["department"], self._terms(item["terms"])))

    @staticmethod
    def _terms(items, *, allow_empty=False):
        if (not isinstance(items, list) or (not items and not allow_empty)
                or any(not isinstance(item, str) or not item.strip() for item in items)):
            raise ValueError("模拟导诊规则需要非空文字线索")
        terms = tuple(normalize(item)[0] for item in items)
        if any(not item for item in terms):
            raise ValueError("模拟导诊线索必须包含可识别文字")
        return terms

    def needs_staff(self, text):
        clean, _ = normalize(text)
        return any(term in clean for term in self.staff_terms)

    def choices(self, fields):
        # Only a current, positive self-report can supply the matching evidence.
        report = [value for name, value in fields.items() if name in ("chief_complaint", "associated_symptoms")
                  and value.source == "self_report" and value.status == "reported"]
        if not report or any(self.needs_staff(value.raw) for value in report):
            return ()
        evidence = [normalize(value.value or "")[0] for value in report]
        matches = tuple(dict.fromkeys(department for department, terms in self.rules
                                      if any(term in item for term in terms for item in evidence)))
        return matches if len(matches) <= 2 else ()


class ServiceFlow:
    menu = MENU
    routes = SERVICE_ROUTES
    aliases = MENU_ALIASES
    session_type = ServiceSession

    def __init__(self, phase3, *, model, rules_path, observer):
        self.phase3 = phase3
        self.service = phase3.service
        self.catalog = phase3.catalog
        self.rules = DepartmentRules(self.catalog.departments, rules_path)
        self.model = model
        self.observer = observer
        self.short_answers = load_data("faq_short_answers.json")

    def _trace(self, state, name, **payload):
        if self.observer:
            self.observer({
                "type": name, "session_id": state.context["session_id"],
                "turn_id": state.context["turn_id"], **payload,
            })

    def _menu(self, state, prefix=""):
        return self.service._reply(state, prefix + self.menu, "service_menu")

    def _route(self, text, clean, nlu):
        number = _choice_number(clean, len(self.routes))
        if number is not None:
            return self.routes[number]
        if clean in self.aliases:
            return self.aliases[clean]
        if MED_QUERY.search(clean) or MED_ADVICE.search(clean):
            return "medication"
        if FOLLOWUP.search(clean):
            return "followup"
        if PREVISIT.search(clean) or UNSURE_DEPARTMENT.search(clean):
            return "care"
        if self.is_workflow_question(clean, nlu) or nlu["intent"] == "faq":
            return "faq"
        if BOOKING.search(clean) or clean in self.catalog.departments or any(
            clean == item["name"] for item in self.catalog.departments.values()
        ):
            return "care"
        if re.match(r"^(?:我|这次|最近|前几天|已经)", clean) and extract_fields(text).get("chief_complaint"):
            return "care"
        return None

    @staticmethod
    def is_workflow_question(clean, nlu):
        return bool(PROCESS_TIMING.search(clean) or EXTERNAL_DOCUMENT_SERVICE.search(clean)
                    or (nlu["intent"] == "faq" and WORKFLOW_TOPIC.search(clean)))

    def handle(self, state, asr, nlu, text, clean, suggestion):
        entry = state.phase3.services
        if clean in MENU_RESET:
            if state.mode == "previsit" and state.fields:
                return self.service._advance(state, prefix="请先完成或取消这次预问诊。")
            state.mode = "idle"
            state.phase3.services = self.session_type()
            state.phase3.selection = None
            state.phase3.recommended_department = None
            return self._menu(state)
        if entry.faq_ids:
            return self._clarify_faq(state, text, clean)
        if entry.access:
            if self.is_workflow_question(clean, nlu):
                return self.faq(state, text, nlu)
            return self._name_turn(state, text, clean, suggestion)
        if entry.booking:
            result = self._booking_turn(state, asr, nlu, text, clean)
            if result is not None:
                return result
        if state.mode == "previsit":
            if MED_ADVICE.search(clean) and MED_QUESTION.search(clean):
                return self.service._advance(state, prefix="这类用药决定请咨询医生或药师。我们继续刚才的记录。")
            if entry.followup_fields and clean in NO_CHANGE:
                self.service._update_fields(state, {
                    key: value for key, value in entry.followup_fields.items() if key not in state.fields
                })
                entry.followup_fields.clear()
                return self.service._advance(state)
            return None
        if not text or clean in ("你好助手", "您好助手", "我在请说"):
            entry.menu_tries += 1
            if entry.menu_tries > self.service.max_retries:
                return self.service._reply(state, "没听清您的选择。您可以重新唤醒我。", "exit_after_menu", end=True)
            return self._menu(state, "我没听清。")
        if entry.clarifying_visit:
            visit_choice = _choice_number(clean, 2)
            if visit_choice is None:
                if clean in ("继续上次", "上次", "前一个", "前面那个", "复诊"):
                    visit_choice = 0
                elif clean in ("这次", "后一个", "后面那个", "新挂号"):
                    visit_choice = 1
            entry.clarifying_visit = False
            if visit_choice is not None:
                clean = "继续上次复诊" if visit_choice == 0 else "这次挂号"
        route = self._route(text, clean, nlu)
        if route is None and entry.route == "faq" and not GENERIC.fullmatch(clean):
            return self.faq(state, text)
        needs_model = route is None
        if route is None:
            model_route = self.model.classify(text, self.menu) if self.model else None
            route = model_route if model_route in SERVICE_ROUTES and not GENERIC.fullmatch(clean) else CLARIFY
            self._trace(state, "service_route", source="model" if self.model else "fallback", selected=route)
        else:
            self._trace(state, "service_route", source="rule", selected=route)
        if route == CLARIFY:
            entry.menu_tries += 1
            if entry.menu_tries > self.service.max_retries:
                return self.service._reply(state, "暂时没能确定您要办的服务，请向现场工作人员咨询。", "exit_after_menu",
                                           end=True)
            if GENERIC.fullmatch(clean):
                entry.clarifying_visit = True
                return self.service._reply(state, "您是来继续上次复诊，还是想这次挂号？",
                                           "clarify_service", phase="collecting", expected="service_choice")
            return self._menu(state, "您方便再说一下想办什么吗？")
        entry.menu_tries = 0
        entry.route = route
        if route == "faq":
            if clean in self.aliases or _choice_number(clean, len(self.routes)) == self.routes.index("faq"):
                return self.service._reply(state, "您想咨询哪一项就医流程？", "ask_faq")
            return self.faq(state, text, nlu)
        retrospective = re.search(r"(?:上次|上回|以前).*(?:什么药|哪种药|用药|换药了吗|停药了吗)", clean)
        if route == "medication" and MED_ADVICE.search(clean) and not retrospective:
            entry.route = "menu"
            return self._menu(state, MED_STAFF)
        if route in ("medication", "followup"):
            return self._begin_access(state, route, text, suggestion)
        if needs_model and not (BOOKING.search(clean) or PREVISIT.search(clean) or extract_fields(text)):
            return self._ask_care_choice(state)
        return self._begin_care(state, asr, nlu, text, clean)

    def _known_name(self, text):
        for phrase in re.split(r"[，。！？、,.!?;；\s]+", text):
            clean, _ = normalize(phrase)
            prefix = re.search(r"我叫|我是|本人是|姓名是|名字叫|档案是", clean)
            if prefix:
                clean = re.split(r"我想|我要|我来|想查|要查", clean[prefix.end():], maxsplit=1)[0]
            profile = self.catalog.named_profile(clean)
            if profile:
                return profile
        return None

    def _begin_access(self, state, route, text, suggestion):
        profile = state.phase3
        entry = profile.services
        entry.access = route
        if not self.phase3.profile_features:
            return self._access_failed(state, "当前会话关闭了档案查询。")
        named = self._known_name(text)
        if named and named != profile.profile_id:
            return self.phase3._ask_identity(state, named)
        candidate = self.phase3._matched_profile(suggestion)
        if profile.profile_id and (not candidate or candidate == profile.profile_id):
            return self.identity_finished(state, True)
        entry.candidate, entry.name_tries = candidate, 0
        return self._ask_name(state)

    def _ask_name(self, state, prefix=""):
        return self.service._reply(state, prefix + "请说您的姓名。说不清时，可以说用声纹。", "service_ask_name",
                                   phase="collecting", expected="profile_name")

    def _name_turn(self, state, text, clean, suggestion):
        entry = state.phase3.services
        if clean in ANONYMOUS:
            return self._access_failed(state, "好的，本次不查询个人记录。")
        if named := self._known_name(text):
            return self.phase3._ask_identity(state, named)
        candidate = self.phase3._matched_profile(suggestion) or entry.candidate
        if candidate:
            entry.candidate = None
            return self.phase3._ask_identity(state, candidate)
        entry.name_tries += 1
        if entry.name_tries > self.service.max_retries or clean in NO_NAME:
            return self._access_failed(state, "暂时没能确认档案。")
        return self.service._reply(state, "没找到对应档案。请再说一次姓名，也可以说继续匿名。",
                                   "service_ask_name", phase="collecting", expected="profile_name")

    def _access_failed(self, state, message):
        entry = state.phase3.services
        route, entry.access, entry.candidate = entry.access, None, None
        entry.route = "menu"
        if route == "followup":
            message += "您也可以说开始预问诊，先记录这次的情况。"
        return self._menu(state, message)

    def identity_finished(self, state, confirmed):
        entry = state.phase3.services
        if not confirmed or not state.phase3.profile_id:
            return self._access_failed(state, "这次没有确认本人档案。")
        route, entry.access, entry.candidate = entry.access, None, None
        old = self.phase3._last_summary(state)
        fields = old["fields"] if old else {}
        if route == "medication":
            medicines = [fields[key]["raw"] for key in ("current_medication", "medication_change")
                         if key in fields and fields[key]["status"] in ("denied", "reported")]
            entry.route = "menu"
            if medicines:
                note = "上次您确认的自述用药记录是，" + "，".join(medicines) + "。"
            else:
                note = "没有可读的上次已确认用药记录。"
            return self.service._reply(state, note + "您还可以咨询流程或办理复诊。", "medication_record")
        return self._followup_changes(state, fields)

    def _followup_changes(self, state, fields):
        entry = state.phase3.services
        _, doctor = self.phase3._last_visit(state.phase3.profile_id)
        clinician = self.catalog.doctors.get(doctor)
        brief = ["上次医生是" + clinician["name"]] if clinician else []
        for key in ("chief_complaint", "duration"):
            value = fields.get(key)
            if value and value["status"] == "reported":
                brief.append(LABELS[key] + "是" + value["value"])
        entry.followup_fields = {
            key: FieldValue(value["value"], value["raw"], value["status"], "confirmed_history")
            for key, value in fields.items() if key in ("chief_complaint", "body_site", "associated_symptoms")
            and value["status"] in ("reported", "denied")
        }
        state.mode = "previsit"
        previous = "，".join(brief) + "。" if brief else "目前没有可用的上次摘要。"
        prompt = "这次主要哪里不舒服？"
        if entry.followup_fields or not self.service.continuous:
            prompt += "如果和上次一样，也可以告诉我。"
        if self.service.continuous:
            prompt += "不想更新记录的话，可以说直接预约。"
        return self.service._reply(
            state, previous + prompt,
            "followup_changes", phase="collecting", expected="chief_complaint",
        )

    def _begin_care(self, state, asr, nlu, text, clean):
        entry = state.phase3.services
        if clean in ("预问诊与挂号", "预问诊和挂号", "做预问诊或挂号") or _choice_number(clean, 4) == 3:
            return self._ask_care_choice(state)
        if PREVISIT.search(clean):
            state.mode = "previsit"
            return self.service._on_text(state, asr, nlu) if extract_fields(text) else self.service._advance(state)
        if department := self._department(text, nlu):
            return self._book(state, department, text, nlu)
        if BOOKING.search(clean) or UNSURE_DEPARTMENT.search(clean):
            entry.booking_slots = self._booking_slots(state, text, nlu)
            if self.rules.needs_staff(text):
                return self._offer_departments(state, ())
            if extract_fields(text).get("chief_complaint") or UNSURE_DEPARTMENT.search(clean):
                return self._begin_intake(state, asr, nlu, text)
            entry.booking = "department_or_symptoms"
            return self._ask_department_or_symptoms(state)
        state.mode = "previsit"
        return self.service._on_text(state, asr, nlu) if extract_fields(text) else self.service._advance(state)

    def _ask_care_choice(self, state, prefix=""):
        state.phase3.services.booking = "care_choice"
        return self.service._reply(state, prefix + "您想先记录这次的不舒服，还是要办理挂号？",
                                   "ask_care_choice", phase="collecting", expected="care_service")

    def _ask_department_or_symptoms(self, state, prefix=""):
        return self.service._reply(
            state, prefix + "您想挂哪个科室？如果还没选好，请说说这次主要哪里不舒服。",
            "ask_department_or_symptoms", phase="collecting", expected="department",
        )

    def _begin_intake(self, state, asr, nlu, text):
        state.phase3.services.booking = "triage_intake"
        state.mode = "previsit"
        if nlu["intent"] == "faq":
            nlu = {**nlu, "intent": "unknown"}
        return self.service._on_text(state, asr, nlu) if extract_fields(text) else self.service._advance(state)

    def _booking_turn(self, state, asr, nlu, text, clean):
        entry = state.phase3.services
        stage = entry.booking
        if stage in ("triage_intake", "department_or_symptoms") and self.rules.needs_staff(text):
            return self._offer_departments(state, ())
        if stage == "department_or_symptoms" and UNSURE_DEPARTMENT.search(clean):
            entry.booking_slots.update(self._booking_slots(state, text, nlu))
            return self._begin_intake(state, asr, nlu, text)
        if nlu["intent"] == "faq" or self.is_workflow_question(clean, nlu):
            return self.faq(state, text, nlu)
        if stage == "care_choice":
            if not (BOOKING.search(clean) or PREVISIT.search(clean) or extract_fields(text) or self._department(text, nlu)):
                entry.menu_tries += 1
                if entry.menu_tries > self.service.max_retries:
                    entry.booking = None
                    return self._menu(state)
                return self.service._reply(state, "请说先预问诊，或说办理挂号。", "ask_care_choice",
                                           phase="collecting", expected="care_service")
            entry.booking = None
            return self._begin_care(state, asr, nlu, text, clean)
        entry.booking_slots.update(self._booking_slots(state, text, nlu))
        department = self._department(text, nlu)
        if stage == "triage_choice":
            index = _choice_number(clean, len(entry.departments))
            if index is not None:
                department = entry.departments[index]
            if department is None and len(entry.departments) == 1 and AFFIRMATION.fullmatch(clean):
                department = entry.departments[0]
            if department:
                return self._book(state, department, text, nlu)
            if re.search(r"只(?:做|保存|记录).*预问诊|不挂.*预问诊", clean) and state.fields:
                entry.booking = None
                return self.service._advance(state)
            if NEGATION.fullmatch(clean) or clean in ("都不要", "找人工", "去导诊台"):
                return self._offer_departments(state, ())
            if extract_fields(text):
                entry.booking = "triage_intake"
                state.mode = "previsit"
                return self.service._on_text(state, asr, nlu)
            entry.menu_tries += 1
            if entry.menu_tries > self.service.max_retries:
                state.mode = "idle"
                state.fields.clear()
                entry.booking, entry.booking_slots = None, {}
                return self._menu(state, STAFF_REPLY)
            return self._offer_departments(state, entry.departments)
        if department:
            return self._book(state, department, text, nlu)
        if stage == "department_or_symptoms":
            if not clean:
                entry.menu_tries += 1
                if entry.menu_tries > self.service.max_retries:
                    entry.booking, entry.booking_slots = None, {}
                    return self._menu(state, "没听清要挂哪个科室。")
                return self._ask_department_or_symptoms(state, "我没听清。")
            entry.menu_tries = 0
            return self._begin_intake(state, asr, nlu, text)
        return None

    def _department(self, text, nlu):
        clean, _ = normalize(text)
        slot = nlu.get("slots", {}).get("department", {})
        historical = PAST_DEPARTMENT.search(clean)
        if slot.get("status") == "ambiguous" and not historical:
            return None
        # Do not treat a department mentioned in a negative or uncertainty cue as a choice.
        if re.search(r"不挂|不要|不想挂|不知道|不确定|不是.*是", clean):
            if nlu.get("intent") != "correct":
                return None
        if historical:
            current_after = CURRENT_DEPARTMENT.search(clean, historical.end())
            if current_after:
                return self.catalog.department(clean[current_after.start():])
            return self.catalog.department(clean[:historical.start()])
        department = self.catalog.department(clean)
        return department or (slot.get("value") if slot.get("value") in self.catalog.departments else None)

    def _booking_slots(self, state, text, nlu):
        slots = nlu.get("slots") or {}
        explicit = {key: slots[key] for key in BOOKING_FIELDS if key in slots}
        for phrase in re.split(r"[，。！？、；,.!?;]+", text):
            clean, _ = normalize(phrase)
            if (not clean or PAST_DEPARTMENT.search(clean) or extract_fields(phrase)
                    or not (DATE_EXPRESSION.match(clean) or BOOKING_TIME.search(clean))):
                continue
            parsed = self.service.nlu.appointment_slots(phrase, state.context["payload"]["reference_date"])
            for key in BOOKING_FIELDS:
                if key in parsed and key not in slots:
                    explicit[key] = parsed[key]
        return explicit

    def _book(self, state, department, text, nlu):
        entry = state.phase3.services
        slots = {**entry.booking_slots, **self._booking_slots(state, text, nlu)}
        slots["department"] = {
            "value": department, "raw": self.catalog.departments[department]["name"], "status": "ok",
        }
        entry.booking, entry.departments, entry.booking_slots = None, (), {}
        return self.service._registration_turn(
            state, {"intent": "book", "status": "ok", "slots": slots}, text, "department",
        )

    def draft_ready(self, state, prefix):
        if state.phase3.services.booking == "triage_intake":
            return self._offer_departments(state, self.rules.choices(state.fields), prefix=prefix)
        return None

    def _offer_departments(self, state, departments, *, prefix=""):
        entry = state.phase3.services
        entry.booking, entry.departments = "triage_choice", tuple(departments)
        if not departments:
            prompt = STAFF_REPLY + "您也可以告诉我已选好的科室。"
            if state.fields:
                prompt += "要保留目前的内容，可以说只保存预问诊。"
            return self.service._reply(state, prefix + prompt, "triage_staff", phase="collecting", expected="department")
        names = "、".join(self.catalog.departments[key]["name"] for key in departments)
        prompt = f"模拟导诊候选是{names}。" + (
            "您要按这个科室继续挂号吗？" if len(departments) == 1 else "您想选哪一个科室？"
        )
        return self.service._reply(state, prefix + prompt, "triage_choices",
                                   phase="confirming" if len(departments) == 1 else "collecting",
                                   expected=None if len(departments) == 1 else "department")

    def _answer_options(self, faq_id):
        ranked = self.service.nlu.faq.entries[faq_id]
        options = {"question": ranked["question"], "standard": ranked["answer"]}
        if faq_id in self.short_answers:
            options["short"] = self.short_answers[faq_id]
        return options

    def faq(self, state, text, nlu=None):
        clean, _ = normalize(text)
        if MED_ADVICE.search(clean) and MED_QUESTION.search(clean):
            return self._speak_faq(state, MED_STAFF)
        if EXTERNAL_DOCUMENT_SERVICE.search(clean):
            self._trace(state, "faq_choice", selected=CLARIFY, reason="outside_visit_procedures")
            return self._speak_faq(state, FAQ_REFUSAL)
        index = self.service.nlu.faq
        result, candidates = (nlu, []) if nlu and nlu.get("status") == "ok" else index.search(
            CHECK_IN_ASR_VARIANT.sub(r"\1签到", text),
        )
        if result["status"] == "ok" and result.get("faq_id") in index.entries:
            if result["faq_id"] in SUPERVISED_FAQS:
                return self._speak_faq(state, SUPERVISED_FAQS[result["faq_id"]])
            options = self._answer_options(result["faq_id"])
            return self._speak_faq(state, options.get("short", options["standard"]))
        if result["status"] != "ambiguous":
            return self._speak_faq(state, FAQ_REFUSAL)
        top = candidates[0]["score"]
        identifiers = tuple(item["faq_id"] for item in candidates
                            if top - item["score"] <= index.min_margin + 0.0001)[:3]
        if identifiers[0] in SUPERVISED_FAQS:
            return self._speak_faq(state, SUPERVISED_FAQS[identifiers[0]])
        identifiers = tuple(key for key in identifiers if key not in SUPERVISED_FAQS)
        options = {key: self._answer_options(key) for key in identifiers}
        if "bring_documents" in options and DOCUMENTS_TO_BRING.search(clean) and not re.search(
            r"忘带|没带|漏带|不带|药", clean,
        ):
            self._trace(state, "faq_choice", candidates=identifiers, selected="bring_documents",
                        reason="explicit_documents_question")
            documents = options["bring_documents"]
            return self._speak_faq(state, documents.get("short", documents["standard"]))
        decision = self.model.choose_faq(text, options) if self.model else None
        if (isinstance(decision, (tuple, list)) and len(decision) == 2 and isinstance(decision[0], str)
                and decision[0] in options
                and decision[1] in ("standard", "short") and decision[1] in options[decision[0]]):
            self._trace(state, "faq_choice", candidates=identifiers, selected=decision[0], variant=decision[1])
            return self._speak_faq(state, options[decision[0]][decision[1]])
        if len(identifiers) < 2:
            return self._speak_faq(state, FAQ_REFUSAL)
        entry = state.phase3.services
        entry.faq_ids = identifiers
        entry.faq_tries = 0
        return self._ask_faq(state)

    def _ask_faq(self, state):
        questions = [self._answer_options(key)["question"].strip("？?") for key in state.phase3.services.faq_ids]
        options = "；".join(f"第{'一二三'[i]}项，{question}" for i, question in enumerate(questions))
        return self.service._reply(state, "您问的是哪一项？" + options + "。", "faq_clarify",
                                   phase="collecting", expected="faq_choice")

    def _clarify_faq(self, state, text, clean):
        entry = state.phase3.services
        index = _choice_number(clean, len(entry.faq_ids))
        if index is not None:
            row = self._answer_options(entry.faq_ids[index])
            entry.faq_ids = ()
            return self._speak_faq(state, row.get("short", row["standard"]))
        ranked, _ = self.service.nlu.faq.search(text)
        if ranked.get("status") == "ok":
            entry.faq_ids = ()
            return self.faq(state, text, ranked)
        entry.faq_tries += 1
        if clean in ("继续", "回到刚才", "不问了") or entry.faq_tries > self.service.max_retries:
            entry.faq_ids = ()
            return self._speak_faq(state, "我们继续。" if state.mode == "previsit" else FAQ_REFUSAL)
        return self._ask_faq(state)

    def _speak_faq(self, state, answer):
        data = state.phase3
        entry = data.services
        if data.question:
            return self.service._reply(state, answer + "我们继续刚才的核对。" + data.question.text,
                                       "faq_resume_ask", phase="confirming")
        if entry.access or data.asking_name:
            return self._ask_name(state, answer + "我们继续确认档案。")
        if state.mode == "registration":
            return self.service._registration_turn(
                state, {"intent": "faq", "status": "ok", "slots": {}, "answer_text": answer}, "", None,
            )
        if entry.booking == "triage_choice":
            return self._offer_departments(state, entry.departments, prefix=answer + "继续刚才的挂号。")
        if state.mode == "previsit":
            return self.service._advance(state, prefix=answer + "我们继续刚才的记录。", faq=True)
        if entry.booking == "department_or_symptoms":
            return self._ask_department_or_symptoms(state, answer + "我们继续挂号。")
        if entry.booking == "care_choice":
            return self._ask_care_choice(state, answer)
        return self.service._reply(state, answer, "faq_answer")
