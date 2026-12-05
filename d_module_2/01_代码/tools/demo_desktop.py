# -*- coding: utf-8 -*-
"""桌面端演示：一条真实老年语音做声纹匹配，一条真实咳嗽做事件检测。

    python tools/demo_desktop.py
"""
from __future__ import annotations

import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io, events as ev, sound_events, speaker  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def main():
    templates = os.path.join(BASE, "config", "demo_templates.json")
    if os.path.exists(templates):
        os.remove(templates)
    try:
        config = json.load(open(os.path.join(BASE, "config", "speaker_campp.json"), encoding="utf-8"))
        matcher = speaker.SpeakerMatcher(speaker.SpeakerTemplateStore(templates), config=config)
    except Exception as exc:
        print("CAM++ 不可用（%s），改用 MFCC 基线演示。" % exc)
        config = json.load(open(os.path.join(BASE, "config", "speaker.json"), encoding="utf-8"))
        matcher = speaker.SpeakerMatcher(speaker.SpeakerTemplateStore(templates), config=config)
    enroll_rows = load(os.path.join(BASE, "manifests", "speaker_enroll.jsonl"))
    for row in enroll_rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        matcher.enroll(row["profile_id"], samples, rate)

    sample = {"tag": "p002_t1", "path": os.path.join("samples", "speaker", "test", "p002_t1.wav")}
    samples, rate = audio_io.load_16k(os.path.join(BASE, sample["path"]))
    result = matcher.match(samples, rate)
    payload = ev.profile_suggestion_payload(
        result["profile_id"], result["match_status"], similarity=result["similarity"],
        voiced_ms=result["voiced_ms"], candidates=result.get("candidates"),
        model=result["model"], reason=result.get("reason"),
        min_voiced_ms=result["min_voiced_ms"])
    print("== PROFILE_SUGGESTION ==")
    print(json.dumps(payload, ensure_ascii=False, indent=2))

    detector = sound_events.SoundEventDetector()
    samples, rate = audio_io.load_16k(os.path.join(BASE, "samples", "events", "clips", "cough_01.wav"))
    events = detector.detect(samples, rate)["events"]
    print("\n== ACOUSTIC_EVENT_RESULT ==")
    print(json.dumps(ev.acoustic_event_payload(events, "heuristic", 0.45, turn_id=1),
                     ensure_ascii=False, indent=2))
    print("\n说明：演示用仓库自带的构造样例，用于工程回归；CAM++ 权重需先运行 tools/fetch_campp.py。")


if __name__ == "__main__":
    main()
