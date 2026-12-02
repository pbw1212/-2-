"""Constrained, loopback-only field extraction with a local llama.cpp server."""

from http.client import HTTPConnection, HTTPException
import json

from .previsit import LABELS, FieldValue


STATUSES = ("reported", "denied", "unknown", "skipped")
SCHEMA = {
    "type": "object", "additionalProperties": False, "required": ["updates"],
    "properties": {"updates": {"type": "array", "items": {
        "type": "object", "additionalProperties": False,
        "required": ["field", "value", "raw", "status"],
        "properties": {
            "field": {"enum": list(LABELS)}, "status": {"enum": list(STATUSES)},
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
        if not isinstance(name, str) or name not in LABELS or status not in STATUSES or name in seen:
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
        if valid:
            result[name] = FieldValue(field_value, raw, status)
        else:
            rejected += 1
    return result, rejected


class LocalFieldModel:
    def __init__(self, port, *, timeout=5.0):
        if type(port) is not int or not 1 <= port <= 65535 or not 0 < timeout < float("inf"):
            raise ValueError("invalid loopback port or timeout")
        self.port = port
        self.timeout = timeout

    def _content(self, text, expected, draft):
        user = {"utterance": text, "expected_field": expected, "draft": draft}
        body = {
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": json.dumps(user, ensure_ascii=False)}],
            "response_format": {"type": "json_schema", "schema": SCHEMA},
            "temperature": 0, "max_tokens": 256, "cache_prompt": False,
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
