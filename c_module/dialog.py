"""Stage-two dialogue service for FAQ, anonymous pre-visit and mock booking."""

from dataclasses import asdict, dataclass, field
from datetime import date
import json
from pathlib import Path
import re
import sqlite3
from uuid import uuid4

from .field_model import INTENT_MODES, INTENT_ROUTES
from .nlu import AFFIRMATION, DIRECT_BOOK_REQUEST, NEGATION, CModule, make_event, normalize
from .previsit import LABELS, MEMORY_GAP, PROMPTS, FieldValue, extract_fields
from .registration import Registration


PREVISIT_FOLLOWUPS = ("duration", "current_medication")
EXPLICIT_QUESTION = re.compile(
    r"请问|想问|问一下|问问|顺便问|先问|咋|怎么|怎样|如何|为什么|什么|哪[儿里个头边块些种]|在哪|"
    r"多少|几点|几楼|有没有|要不要|需不需要|带不带|能不能|可不可以|"
    r"(?:还要|还得|需要|得)(?:再|继续)?(?:吃|用|服)?(?:多久|多长时间|几天)"
)
MEMORY_CUE = re.compile(MEMORY_GAP)


class SummaryStore:
    def __init__(self, path):
        if str(path) != ":memory:":
            Path(path).resolve().parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute(
            "CREATE TABLE IF NOT EXISTS previsit_summaries ("
            "session_id TEXT PRIMARY KEY, summary_id TEXT UNIQUE NOT NULL, "
            "revision INTEGER NOT NULL, fields_json TEXT NOT NULL)"
        )

    def save(self, session_id, revision, fields):
        encoded = json.dumps({key: asdict(value) for key, value in fields.items()}, ensure_ascii=False, sort_keys=True)
        with self.conn:
            self.conn.execute(
                "INSERT INTO previsit_summaries VALUES (?, ?, ?, ?) "
                "ON CONFLICT(session_id) DO NOTHING",
                (session_id, "previsit-" + uuid4().hex[:12], revision, encoded),
            )
            row = self.conn.execute(
                "SELECT summary_id, revision, fields_json FROM previsit_summaries WHERE session_id = ?", (session_id,),
            ).fetchone()
            if row["revision"] != revision or row["fields_json"] != encoded:
                raise sqlite3.IntegrityError("a different summary was already saved for this session")
            return row["summary_id"]

    def get(self, session_id):
        row = self.conn.execute("SELECT * FROM previsit_summaries WHERE session_id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        stored = dict(row)
        stored["fields"] = json.loads(stored.pop("fields_json"))
        stored["unconfirmed_fields"] = [
            name for name in LABELS if (
                name not in stored["fields"] or stored["fields"][name]["status"] in ("unknown", "skipped")
            )
        ]
        return stored


@dataclass
class Pending:
    reply: dict
    next_context: dict | None
    confirmation_revision: int | None = None
    legacy_reply_id: str | None = None
    failures: int = 0


@dataclass
class Session:
    context: dict
    mode: str = "idle"
    fields: dict[str, FieldValue] = field(default_factory=dict)
    revision: int = 0
    confirmation_revision: int | None = None
    pending: Pending | None = None
    reprompts: int = 0
    closed: bool = False


class DialogService:
    """One serialized input stream. Next context is released only after playback succeeds."""

    def __init__(
        self, db_path=":memory:", *, reference_date=None, max_retries=2,
        retriever="tfidf", segmenter="builtin", fallback_extractor=None,
        pkuseg_model=None, pinyin_assist=False,
        intent_classifier=None, intent_mode="shadow", intent_observer=None,
    ):
        if type(max_retries) is not int or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        if intent_mode not in INTENT_MODES or (intent_mode == "assist" and intent_classifier is None):
            raise ValueError("invalid intent mode or missing intent classifier")
        self.db_path = db_path
        self.reference_date = date.fromisoformat(reference_date).isoformat() if reference_date else date.today().isoformat()
        self.max_retries = max_retries
        self.nlu = CModule(
            retriever=retriever, segmenter=segmenter,
            pkuseg_model=pkuseg_model, pinyin_assist=pinyin_assist,
        )
        self.fallback_extractor = fallback_extractor
        self.intent_classifier = intent_classifier
        self.intent_mode = intent_mode
        self.intent_observer = intent_observer
        self.store = SummaryStore(db_path)
        self.sessions: dict[str, Session] = {}
        self.registration: Registration | None = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.store.conn.close()
        if self.registration is not None:
            self.registration.store.close()

    def start_session(self, session_id):
        if not isinstance(session_id, str) or not session_id.strip():
            raise ValueError("session_id must be a nonempty string")
        if session_id in self.sessions or self.store.get(session_id) is not None:
            return []
        context = self._context(session_id, 1, "idle", "open")
        self.sessions[session_id] = Session(context)
        return [context]

    def is_closed(self, session_id):
        state = self.sessions.get(session_id)
        return state is not None and state.closed

    def handle(self, event):
        if not isinstance(event, dict) or event.get("event") not in ("ASR_FINAL", "PLAYBACK_RESULT"):
            return []
        session_id, turn, payload = event.get("session_id"), event.get("turn_id"), event.get("payload")
        if (
            type(event.get("schema_version")) is not int or event["schema_version"] != 1
            or not isinstance(session_id, str) or type(turn) is not int or turn < 1
            or not isinstance(payload, dict) or type(event.get("emitted_mono_ms")) is not int
            or event["emitted_mono_ms"] < 0
        ):
            return []
        state = self.sessions.get(session_id)
        if state is None or state.closed or turn != state.context["turn_id"]:
            return []
        if event["event"] == "PLAYBACK_RESULT":
            return self._on_playback(state, event)
        if state.pending is not None or payload.get("status") not in ("ok", "no_input", "error"):
            return []
        if payload["status"] == "ok" and not isinstance(payload.get("final_text"), str):
            return []
        result = self.nlu.process(event, state.context)["payload"]
        return self._on_text(state, payload, result)

    def _on_playback(self, state, event):
        pending = state.pending
        payload = event["payload"]
        if pending is None or payload.get("reply_id") != pending.reply["payload"]["reply_id"]:
            return []
        if payload.get("status") == "completed":
            if pending.legacy_reply_id is not None:
                self.registration.acknowledge(event, pending.legacy_reply_id)
            state.pending = None
            state.confirmation_revision = pending.confirmation_revision
            if pending.next_context is None:
                self._close(state)
                return []
            state.context = pending.next_context
            return [state.context]
        if payload.get("status") != "failed" or not payload.get("error_code"):
            return []
        if pending.failures >= self.max_retries:
            self._close(state)
            return []
        pending.failures += 1
        pending.reply = make_event("REPLY_REQUEST", event["session_id"], event["turn_id"], {
            **pending.reply["payload"], "reply_id": uuid4().hex, "action": "retry_playback",
        })
        return [pending.reply]

    def _on_text(self, state, asr, nlu):
        intent = nlu["intent"]
        text = asr.get("final_text") if nlu["status"] not in ("no_input", "error") else ""
        text = text or ""
        clean, _ = normalize(text)
        expected = state.context["payload"]["expected_slot"]

        if state.mode == "registration":
            return self._registration_turn(state, nlu, text, expected)
        if intent == "cancel" or clean in ("取消预问诊", "取消这次预问诊", "取消本次预问诊"):
            return self._reply(state, "好的，本次记录已取消。", "cancel_ack", end=True)
        updates = None
        if intent == "faq" and state.mode == "previsit" and expected in PREVISIT_FOLLOWUPS:
            updates = extract_fields(text, expected)
            intent = self._previsit_faq_route(state, text, clean, expected, updates.get(expected))
        if intent == "faq":
            answer = nlu.get("answer_text") or "这个问题不在本地流程问答库，请向现场工作人员咨询。"
            if state.mode == "previsit":
                return self._advance(state, prefix=answer + "我们继续刚才的记录。", faq=True)
            return self._reply(state, answer, "faq_answer")

        if state.context["payload"]["dialog_phase"] == "confirming":
            if AFFIRMATION.fullmatch(clean) and state.confirmation_revision == state.revision:
                return self._save(state)
            if NEGATION.fullmatch(clean):
                state.confirmation_revision = None
                return self._reply(state, "好的，您想更正哪一项？", "ask_correction", phase="collecting")

        if intent == "clarify":
            return self._reprompt(state, intent_conflict=True)
        if updates is None:
            updates = extract_fields(text, expected)
        if state.mode == "idle" and intent == "book" and (not updates or DIRECT_BOOK_REQUEST.match(clean)):
            return self._registration_turn(state, nlu, text, expected)
        if not updates and text and state.mode == "previsit" and self.fallback_extractor:
            updates = self.fallback_extractor(text, expected, state.fields)
        if updates:
            state.mode = "previsit"
            state.reprompts = 0
            if any(state.fields.get(name) != value for name, value in updates.items()):
                state.fields.update(updates)
                state.revision += 1
                state.confirmation_revision = None
            return self._advance(state)
        if state.mode == "idle" and clean in ("开始预问诊", "我要预问诊", "我想预问诊", "我要记录不舒服"):
            state.mode = "previsit"
            return self._advance(state)

        return self._reprompt(state)

    def _previsit_faq_route(self, state, text, clean, expected, update):
        if EXPLICIT_QUESTION.search(clean):
            return "faq"
        if update and (
            update.status in ("unknown", "skipped")
            or not (text.rstrip().endswith(("?", "？")) or clean.endswith(("吗", "么", "嘛")))
        ):
            return "previsit"

        has_reply_evidence = update or (expected == "duration" and MEMORY_CUE.search(clean))
        if self.intent_classifier is None or not has_reply_evidence:
            return "faq"
        suggestion = self.intent_classifier(text, PROMPTS[expected])
        if suggestion not in INTENT_ROUTES:
            suggestion = None
        route = suggestion if self.intent_mode == "assist" and suggestion else "faq"
        if self.intent_observer is not None:
            self.intent_observer({
                "type": "intent_decision",
                "session_id": state.context["session_id"], "turn_id": state.context["turn_id"],
                "expected_slot": expected, "mode": self.intent_mode, "rule_route": "faq",
                "model_route": suggestion, "selected_route": route,
            })
        return route

    def _reprompt(self, state, *, intent_conflict=False):
        state.reprompts += 1
        if state.reprompts > self.max_retries:
            return self._reply(state, "本次对话先结束，您可以重新开始。", "exit_after_reprompt", end=True)
        if intent_conflict:
            return self._reply(
                state, "您是在回答刚才的问题，还是想咨询就医流程？请再说一遍。",
                "clarify_intent", phase="collecting", expected=state.context["payload"]["expected_slot"],
            )
        if state.mode == "previsit":
            return self._advance(state, prefix="我没听清。")
        return self._reply(state, "请说明这次哪里不舒服，或直接问复诊流程。", "reprompt")

    def _registration_turn(self, state, payload, text, expected):
        if self.registration is None:
            self.registration = Registration(self.db_path, self.reference_date)
        state.mode = "registration"
        context = state.context
        event = make_event(
            "NLU_RESULT", context["session_id"], context["turn_id"], payload,
        )
        events = self.registration.handle_nlu(event, text, expected)
        reply = next(item for item in events if item["event"] == "REPLY_REQUEST")
        reply["payload"]["cacheable"] = False
        next_context = next((item for item in events if item["event"] == "TURN_CONTEXT"), None)
        state.pending = Pending(reply, next_context, legacy_reply_id=reply["payload"]["reply_id"])
        return [reply]

    def _advance(self, state, *, prefix="", faq=False):
        for name, prompt in PROMPTS.items():
            if name not in state.fields:
                action = "faq_resume_ask" if faq else "ask_slot"
                return self._reply(state, prefix + prompt, action, phase="collecting", expected=name)
        if not any(value.status == "reported" for value in state.fields.values()):
            return self._reply(state, "目前没有核对好的记录，这次先结束。", "end_without_summary", end=True)
        parts = []
        for name, value in state.fields.items():
            if value.status == "reported":
                spoken = value.raw if name == "current_medication" else value.value
            elif value.status == "denied":
                spoken = value.raw
            else:
                spoken = "未确认"
            parts.append(f"{LABELS[name]}：{spoken}")
        action = "faq_resume_confirm" if faq else "restate_confirm"
        return self._reply(
            state, prefix + "我记录的是，" + "，".join(parts) + "。请问记录对吗？", action,
            phase="confirming", confirmation_revision=state.revision,
        )

    def _save(self, state):
        try:
            self.store.save(state.context["session_id"], state.revision, state.fields)
        except sqlite3.Error:
            return self._advance(state, prefix="刚才没有保存成功。请再核对一次。")
        return self._reply(state, "这次预问诊记录已在本机保存。", "saved", end=True)

    def _context(self, session_id, turn, phase, question_type, expected=None, revision=0):
        return make_event("TURN_CONTEXT", session_id, turn, {
            "dialog_phase": phase, "question_type": question_type,
            "expected_slots": [expected] if expected else [], "expected_slot": expected,
            "reference_date": self.reference_date, "draft_revision": revision,
        })

    def _reply(self, state, text, action, *, phase="idle", expected=None, confirmation_revision=None, end=False):
        session_id, turn = state.context["session_id"], state.context["turn_id"]
        reply = make_event("REPLY_REQUEST", session_id, turn, {
            "reply_id": uuid4().hex, "reply_text": text, "action": action, "cacheable": False,
        })
        question_type = "yes_no" if phase == "confirming" else "targeted" if expected else "open"
        next_context = None if end else self._context(session_id, turn + 1, phase, question_type, expected, state.revision)
        state.pending = Pending(reply, next_context, confirmation_revision)
        return [reply]

    @staticmethod
    def _close(state):
        state.closed = True
        state.pending = None
        state.fields.clear()
        state.confirmation_revision = None
