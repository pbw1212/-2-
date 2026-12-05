"""旁路接口：``TURN_AUDIO_READY``（A → B）与 ``PARALINGUISTIC_RESULT``（B → C）。

第二、三阶段的联调约定见组内《全组联调总方案与接口规范（第二、三阶段）》：

* A 在给出 ``ASR_FINAL`` 之后，另发一条同轮次的 ``TURN_AUDIO_READY``；``audio_ref`` 是
  **无头 PCM**（16 kHz / 单声道 / ``pcm_s16le``），B 读完要回 ``op=release_audio``；
* B 分析完回一条 ``PARALINGUISTIC_RESULT``，C 只在本轮回复定稿前采用同轮次结果，
  超时或迟到时 C 走默认问法。

本模块只做**解析与构造**，不做音频分析；分析在 ``flow`` / ``emotion`` 里。
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

from .. import protocol as base

AUDIO_READY = "TURN_AUDIO_READY"
RESULT = "PARALINGUISTIC_RESULT"

ENCODING = "pcm_s16le"
SAMPLE_RATE_HZ = 16_000
CHANNELS = 1

STATUSES = ("ok", "unavailable")
HINTS = ("none", "split_question", "restate")
EMOTION_LABELS = ("happy", "sad", "angry", "neutral", "unknown")


class ParalinguisticError(ValueError):
    """事件不符合第二、三阶段的旁路约定。"""


@dataclass(frozen=True)
class AudioReady:
    """一条 ``TURN_AUDIO_READY`` 里 B 需要的全部信息。"""

    session_id: str
    turn_id: int
    audio_ref: Path
    enhanced_audio_ref: Optional[Path]
    sample_rate_hz: int
    channels: int
    encoding: str
    start_audio_ms: float
    end_audio_ms: float
    status: str
    final_text: Optional[str]
    emitted_mono_ms: int

    @property
    def duration_ms(self) -> float:
        return max(self.end_audio_ms - self.start_audio_ms, 0.0)

    @property
    def has_enhanced(self) -> bool:
        return self.enhanced_audio_ref is not None

    def release_request(self, consumer: str = "B") -> Dict[str, Any]:
        """读完音频后回给 A 的控制行（A 侧按会话+轮次+consumer 计数回收）。"""
        return {
            "op": "release_audio",
            "session_id": self.session_id,
            "turn_id": self.turn_id,
            "consumer": consumer,
        }


def _require(value: Any, kind: type, name: str) -> Any:
    if kind is int:
        if not isinstance(value, int) or isinstance(value, bool):
            raise ParalinguisticError(f"{name} 必须是整数：{value!r}")
    elif not isinstance(value, kind):
        raise ParalinguisticError(f"{name} 类型不对：{value!r}")
    return value


def parse_audio_ready(event: Mapping[str, Any]) -> AudioReady:
    """解析 A 发来的 ``TURN_AUDIO_READY``。

    该事件的 payload 同时带着 ``ASR_FINAL`` 的字段（status / final_text / 起止音频位置）
    和音频引用，所以这里一并校验，避免下游拿到半截信息。
    """
    base.validate_event(dict(event))
    if event.get("event") != AUDIO_READY:
        raise ParalinguisticError(f"不是 {AUDIO_READY}：{event.get('event')!r}")

    payload = event["payload"]
    encoding = payload.get("encoding")
    if encoding != ENCODING:
        raise ParalinguisticError(f"音频编码须为 {ENCODING}：{encoding!r}")
    if int(payload.get("sample_rate_hz", 0)) != SAMPLE_RATE_HZ:
        raise ParalinguisticError(f"采样率须为 {SAMPLE_RATE_HZ}：{payload.get('sample_rate_hz')!r}")
    if int(payload.get("channels", 0)) != CHANNELS:
        raise ParalinguisticError(f"声道数须为 {CHANNELS}：{payload.get('channels')!r}")

    audio_ref = payload.get("audio_ref")
    if not isinstance(audio_ref, str) or not audio_ref.strip():
        raise ParalinguisticError("缺少 audio_ref")

    enhanced = payload.get("enhanced_audio_ref")
    start_ms = float(payload.get("start_audio_ms") or 0.0)
    end_ms = float(payload.get("end_audio_ms") or 0.0)
    if start_ms < 0 or end_ms < start_ms:
        raise ParalinguisticError(f"音频区间不合法：{start_ms} → {end_ms}")

    status = payload.get("status")
    if status not in ("ok", "no_input", "error"):
        raise ParalinguisticError(f"ASR_FINAL 状态不合法：{status!r}")

    final_text = payload.get("final_text")
    if final_text is not None and not isinstance(final_text, str):
        raise ParalinguisticError("final_text 必须是字符串或 null")

    return AudioReady(
        session_id=_require(event.get("session_id"), str, "session_id"),
        turn_id=_require(event.get("turn_id"), int, "turn_id"),
        audio_ref=Path(audio_ref),
        enhanced_audio_ref=Path(enhanced) if isinstance(enhanced, str) and enhanced.strip() else None,
        sample_rate_hz=SAMPLE_RATE_HZ,
        channels=CHANNELS,
        encoding=ENCODING,
        start_audio_ms=start_ms,
        end_audio_ms=end_ms,
        status=status,
        final_text=final_text,
        emitted_mono_ms=_require(event.get("emitted_mono_ms"), int, "emitted_mono_ms"),
    )


def make_result(
    session_id: str,
    turn_id: int,
    *,
    status: str = "ok",
    pause_ms_max: Optional[float] = None,
    speech_ms: Optional[float] = None,
    speech_rate_chars_per_s: Optional[float] = None,
    emotion: Optional[Mapping[str, Any]] = None,
    interaction_hint: Optional[str] = None,
    detail: Optional[Mapping[str, Any]] = None,
    emitted_mono_ms: Optional[int] = None,
) -> Dict[str, Any]:
    """构造 ``PARALINGUISTIC_RESULT``；缺省的指标直接省略，不写 null。"""
    if status not in STATUSES:
        raise ParalinguisticError(f"status 只能是 {STATUSES}：{status!r}")

    payload: Dict[str, Any] = {"status": status}
    if status == "ok":
        if speech_ms is None:
            raise ParalinguisticError("status=ok 时必须给出 speech_ms")
        payload["speech_ms"] = round(float(speech_ms), 1)
        if pause_ms_max is not None:
            payload["pause_ms_max"] = round(float(pause_ms_max), 1)
        if speech_rate_chars_per_s is not None:
            payload["speech_rate_chars_per_s"] = round(float(speech_rate_chars_per_s), 2)
    if emotion is not None:
        payload["emotion"] = _clean_emotion(emotion)
    if interaction_hint is not None:
        if interaction_hint not in HINTS:
            raise ParalinguisticError(f"interaction_hint 只能是 {HINTS}：{interaction_hint!r}")
        payload["interaction_hint"] = interaction_hint
    if detail is not None:
        payload["detail"] = dict(detail)

    event = base.make_event(RESULT, session_id, turn_id, payload, emitted_mono_ms)
    validate_result(event)
    return event


def _clean_emotion(emotion: Mapping[str, Any]) -> Dict[str, Any]:
    label = emotion.get("label")
    if label not in EMOTION_LABELS:
        raise ParalinguisticError(f"情感标签不合法：{label!r}")
    cleaned: Dict[str, Any] = {"label": label}
    score = emotion.get("score")
    if score is not None:
        score = float(score)
        if not 0.0 <= score <= 1.0:
            raise ParalinguisticError(f"情感分数须在 [0,1]：{score}")
        cleaned["score"] = round(score, 4)
    model = emotion.get("model")
    if model is not None:
        cleaned["model"] = str(model)
    return cleaned


def validate_result(envelope: Mapping[str, Any]) -> None:
    """校验 B 回传的结果；字段缺省合法，越界非法。"""
    base.validate_event(dict(envelope))
    if envelope.get("event") != RESULT:
        raise ParalinguisticError(f"不是 {RESULT}：{envelope.get('event')!r}")

    payload = envelope["payload"]
    status = payload.get("status")
    if status not in STATUSES:
        raise ParalinguisticError(f"status 非法：{status!r}")

    if status == "ok":
        speech_ms = payload.get("speech_ms")
        if not isinstance(speech_ms, (int, float)) or speech_ms < 0:
            raise ParalinguisticError("status=ok 时 speech_ms 必须是非负数")
    for key in ("speech_ms", "pause_ms_max"):
        value = payload.get(key)
        if value is not None and (not isinstance(value, (int, float)) or value < 0):
            raise ParalinguisticError(f"{key} 必须是非负数：{value!r}")
    rate = payload.get("speech_rate_chars_per_s")
    if rate is not None and (not isinstance(rate, (int, float)) or rate <= 0):
        raise ParalinguisticError(f"语速必须为正数：{rate!r}")
    hint = payload.get("interaction_hint")
    if hint is not None and hint not in HINTS:
        raise ParalinguisticError(f"interaction_hint 非法：{hint!r}")
    if "emotion" in payload:
        _clean_emotion(payload["emotion"])
