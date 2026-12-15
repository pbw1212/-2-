"""Constrained field extraction and intent classification over local llama.cpp."""

from http.client import HTTPConnection, HTTPException
import json

from .previsit import LABELS, OPTIONAL_FIELDS, FieldValue, extract_fields


STATUSES = ("reported", "denied", "unknown", "skipped")
MODEL_FIELDS = tuple(name for name in LABELS if name not in OPTIONAL_FIELDS)
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["updates"],
    "properties": {"updates": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["field", "value", "raw", "status"],
        "properties": {
            "field": {"enum": list(MODEL_FIELDS)}, "status": {"enum": list(STATUSES)},
            "raw": {"type": "string"}, "value": {"type": ["string", "null"]},
        },
    }}},
}
SYSTEM = (
    "只抽取本轮患者原话中的预问诊字段，不回答医学问题，不推断病因。"
    "字段含义：主要不适 chief_complaint，部位 body_site，起始时间 onset，持续时间 duration，"
    "诱因 triggers，伴随不适 associated_symptoms，本次用药 current_medication。"
    "仅修改本轮明确提及的字段。改口只记录新值。raw 必须逐字来自本轮原话；"
    "reported 或 denied 的 value 是 raw 内的原话。明确否认用 denied，"
    "记不清和跳过分别用 unknown、skipped 且 value 为 null；未提及省略。"
    "每个字段最多出现一次，没有变化时返回空 updates。"
)


def validate_updates(content, spoken_text, expected=None):
    value = json.loads(content)
    if not isinstance(value, dict) or set(value) != {"updates"} or not isinstance(value["updates"], list):
        raise ValueError("invalid update list")
    result = {}
    seen = set()
    rejected = 0
    for update in value["updates"]:
        if not isinstance(update, dict) or set(update) != {"field", "value", "raw", "status"}:
            raise ValueError("invalid field update")
        name, raw, status, field_value = (update[key] for key in ("field", "raw", "status", "value"))
        if not isinstance(name, str) or name not in MODEL_FIELDS or status not in STATUSES or name in seen:
            raise ValueError("invalid or duplicate field")
        seen.add(name)
        if not isinstance(raw, str) or (field_value is not None and not isinstance(field_value, str)):
            raise ValueError("invalid field types")
        if not raw.strip() or raw not in spoken_text:
            rejected += 1
            continue
        if status in ("unknown", "skipped"):
            valid = field_value is None and (expected == name or (name == "current_medication" and "药" in raw))
        else:
            valid = bool(field_value and field_value.strip() and field_value in raw)
            if not valid and name in ("chief_complaint", "associated_symptoms"):
                # Accept a non-contiguous normalized label only with deterministic evidence.
                evidence = extract_fields(raw, name).get(name)
                valid = bool(evidence and evidence.status == status and evidence.value == field_value)
        if valid:
            result[name] = FieldValue(field_value, raw, status)
        else:
            rejected += 1
    return result, rejected


class LocalModelClient:
    def __init__(self, port, *, timeout=5.0):
        if type(port) is not int or not 1 <= port <= 65535 or not 0 < timeout < float("inf"):
            raise ValueError("invalid loopback port or timeout")
        self.port = port
        self.timeout = timeout

    def complete(self, system, user, schema, *, max_tokens):
        body = {
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": json.dumps(user, ensure_ascii=False)}],
            "response_format": {"type": "json_schema", "schema": schema},
            "temperature": 0, "max_tokens": max_tokens, "cache_prompt": False,
        }
        connection = HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)
        try:
            connection.request("POST", "/v1/chat/completions", json.dumps(body, ensure_ascii=False).encode("utf-8"), {
                "Content-Type": "application/json",
            })
            response = connection.getresponse()
            if response.status != 200:
                raise HTTPException(f"HTTP {response.status}")
            choice = json.loads(response.read(65536))["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("truncated model output")
            return choice["message"]["content"]
        finally:
            connection.close()


class LocalFieldModel(LocalModelClient):
    def _content(self, text, expected, draft):
        user = {"utterance": text, "expected_field": expected, "draft": draft}
        return self.complete(SYSTEM, user, SCHEMA, max_tokens=256)

    def extract(self, text, expected=None, draft=None):
        try:
            content = self._content(text, expected, draft or {})
            fields, rejected = validate_updates(content, text, expected)
        except TimeoutError:
            return {}, "timeout", 0
        except (OSError, HTTPException):
            return {}, "unavailable", 0
        except (ValueError, KeyError, IndexError, TypeError):
            return {}, "invalid", 0
        return fields, "rejected" if rejected else "ok", rejected

    def fallback(self, text, expected, fields):
        draft = {key: value.value for key, value in fields.items() if key in (expected, "chief_complaint")}
        updates, status, _ = self.extract(text, expected, draft)
        if status != "ok":
            return {}
        # Deterministic rules take priority. A model fallback may only answer the current question.
        return {expected: updates[expected]} if expected in updates else {}


INTENT_ROUTES = ("faq", "previsit", "clarify")
INTENT_MODES = ("shadow", "assist")
INTENT_SYSTEM = (
    "判断医院语音对话里患者本轮主要想做什么。"
    "给出上一问和当前话语。患者明确插问就医流程时按当前要问的事判断。\n"
    "faq 表示 这时主要是在询问就医事项，例如在哪办或怎样办\n"
    "previsit 表示 这时主要是在描述本人的健康、用药信息，或回答上一个预问诊问题\n"
    "clarify 表示 这句的用途仍然不清楚，需要追问\n"
    "只输出一个 intent 标签。"
)
INTENT_SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["intent"],
    "properties": {"intent": {"type": "string", "enum": list(INTENT_ROUTES)}},
}


class LocalIntentModel(LocalModelClient):
    def classify(self, text, previous_question):
        user = {"上一轮助手的问题": previous_question, "患者本轮说": text}
        try:
            value = json.loads(self.complete(INTENT_SYSTEM, user, INTENT_SCHEMA, max_tokens=24))
            if isinstance(value, dict) and set(value) == {"intent"} and value["intent"] in INTENT_ROUTES:
                return value["intent"]
        except (OSError, HTTPException, ValueError, KeyError, IndexError, TypeError):
            pass
        return None


def add_intent_options(parser):
    parser.add_argument("--intent-model-port", type=int, help="local intent model port for ambiguous pre-visit turns")
    parser.add_argument("--intent-mode", choices=INTENT_MODES, default="shadow",
                        help="log model suggestions or use them for ambiguous pre-visit turns")
    parser.add_argument("--intent-timeout", type=float, default=2.0, help="intent model timeout in seconds")


def intent_model_options(args, observer):
    if args.intent_model_port is None:
        if args.intent_mode == "assist":
            raise ValueError("--intent-mode assist requires --intent-model-port")
        return {}
    model = LocalIntentModel(args.intent_model_port, timeout=args.intent_timeout)
    return {"intent_classifier": model.classify, "intent_mode": args.intent_mode, "intent_observer": observer}
