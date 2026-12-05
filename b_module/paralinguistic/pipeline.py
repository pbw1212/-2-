"""一轮分析的流水线（CLI 与批量回放共用）。

输入 ``AudioReady``，输出一条 ``PARALINGUISTIC_RESULT``。这里只做"怎么算"，
命令行参数、超时告警、JSONL 落盘都在 :mod:`b_module.paralinguistic.__main__`。
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from ..advisory import decide
from ..flow import detect, measure
from .audio import load_audio
from .protocol import AudioReady, make_result

BACKENDS = ("energy", "silero")
EMOTIONS = ("sensevoice", "emotion2vec", "none")


def analyze_turn(
    ready: AudioReady,
    *,
    config: Mapping[str, Any],
    backend: str = "energy",
    emotion: str = "none",
    transcript: Optional[str] = None,
    transcript_source: str = "asr",
    audio_variant: str = "original",
) -> Dict[str, Any]:
    """分析一轮音频，返回可直接下发的事件（不含耗时字段）。"""
    if backend not in BACKENDS:
        raise ValueError(f"未知的语流后端：{backend!r}")
    if emotion not in EMOTIONS:
        raise ValueError(f"未知的情感后端：{emotion!r}")

    if ready.status != "ok":
        return make_result(ready.session_id, ready.turn_id, status="unavailable",
                           detail={"reason": f"A 的轮次状态为 {ready.status}"})

    samples = load_audio(ready, variant=audio_variant)
    segments = detect(samples, ready.sample_rate_hz, backend, config=config)
    text = transcript if transcript is not None else ready.final_text
    metrics = measure(segments, config=config, transcript=text)
    if metrics.speech_ms <= 0:
        return make_result(ready.session_id, ready.turn_id, status="unavailable",
                           detail={"reason": "未检测到语音"})

    detail: Dict[str, Any] = {
        "backend": backend,
        "transcript_source": transcript_source,
        "segments": [seg.to_dict() for seg in segments],
        "pause_ms_total": round(metrics.pause_ms_total, 1),
        "char_count": metrics.char_count,
    }

    emotion_result = None
    if emotion != "none":
        from ..emotion import analyze as analyze_emotion
        from ..emotion.versions import version_of

        emotion_result = analyze_emotion(samples, ready.sample_rate_hz, emotion, config)
        detail["emotion_model"] = emotion_result.model
        model_key = {"sensevoice": "sensevoice_model",
                     "emotion2vec": "emotion2vec_model"}[emotion]
        model_id = (config.get("emotion") or {}).get(model_key)
        if model_id:
            detail["emotion_model_version"] = version_of(model_id)
        if emotion_result.raw:
            detail["emotion_raw"] = emotion_result.raw

    hint = decide(metrics, emotion_result, config=config)
    detail["interaction_reason"] = hint.reason

    return make_result(
        ready.session_id,
        ready.turn_id,
        status="ok",
        pause_ms_max=metrics.pause_ms_max,
        speech_ms=metrics.speech_ms,
        speech_rate_chars_per_s=metrics.speech_rate_chars_per_s,
        emotion=emotion_result.to_payload() if emotion_result is not None else None,
        interaction_hint=hint.interaction_hint,
        detail=detail,
    )
