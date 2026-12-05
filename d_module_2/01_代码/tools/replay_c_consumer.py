# -*- coding: utf-8 -*-
"""D → C 回放验收：用真实模型输出驱动一个模拟 C 消费端。

覆盖六个分支：档案确认、陌生人重说、本人咳嗽、旁人咳嗽、迟到事件、无事件。
输出事件日志与判定报告到 02_实验结果/接口回放/。

    python tools/replay_c_consumer.py
"""
from __future__ import annotations

import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io, events as ev, sound_events, speaker  # noqa: E402

OUT = os.path.join(BASE, "..", "02_实验结果", "接口回放")
SESSION = "replay-session"


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def make_matcher():
    config = json.load(open(os.path.join(BASE, "config", "speaker_campp.json"), encoding="utf-8"))
    templates = os.path.join(BASE, "config", "replay_templates.json")
    if os.path.exists(templates):
        os.remove(templates)
    store = speaker.SpeakerTemplateStore(templates)
    return speaker.SpeakerMatcher(store, config=config)


def enroll(matcher, rows):
    for row in rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        matcher.enroll(row["profile_id"], samples, rate)


def envelope(event, payload, turn_id):
    return {
        "schema_version": 1,
        "event": event,
        "session_id": SESSION,
        "turn_id": turn_id,
        "emitted_mono_ms": 1234.5,
        "payload": payload,
    }


def c_consume(event, state, answer=None):
    """模拟 C 的消费逻辑，返回 C 的下一步动作。"""
    name = event["event"]
    payload = event["payload"]
    if event["turn_id"] <= state["handled_turn"]:
        return "ignore_late_event"
    if name == ev.EVENT_PROFILE_SUGGESTION:
        status = payload["match_status"]
        if status == "matched":
            return "confirm_profile" if answer == "yes" else "ask_manual_profile"
        if status == "too_short":
            return "ask_repeat"
        if status == "below_threshold":
            return "ask_repeat"
        return "continue_without_profile"
    if name == ev.EVENT_ACOUSTIC_EVENT_RESULT:
        if not payload.get("events"):
            return "normal_flow"
        if answer == "yes":
            return "symptom_followup"
        if answer == "no":
            return "ignore_bystander"
        return "ask_owner"
    return "normal_flow"


def main():
    os.makedirs(OUT, exist_ok=True)
    matcher = make_matcher()
    enroll(matcher, load(os.path.join(BASE, "manifests", "seniortalk_enroll.jsonl")))
    detector = sound_events.SoundEventDetector()

    test = load(os.path.join(BASE, "manifests", "seniortalk_test_all.jsonl"))
    stranger = [r for r in test if not r.get("true_profile")][0]
    owner = [r for r in test if r.get("true_profile")][0]
    owner_samples, owner_rate = audio_io.load_16k(os.path.join(BASE, owner["path"]))
    stranger_samples, stranger_rate = audio_io.load_16k(os.path.join(BASE, stranger["path"]))

    cough_rows = [r for r in load(os.path.join(BASE, "manifests", "vocalsound_test.jsonl"))
                  if r["source_label"] == "Cough"]
    cough_events = []
    for row in cough_rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        events = detector.detect(samples, rate)["events"]
        if events:
            cough_events = events
            break

    scenarios = []

    match = matcher.match(owner_samples, owner_rate)
    payload = ev.profile_suggestion_payload(
        match["profile_id"], match["match_status"], match.get("similarity"),
        match.get("voiced_ms"), match.get("candidates"), match.get("model"))
    scenarios.append(("档案命中 + 本人确认", envelope(ev.EVENT_PROFILE_SUGGESTION, payload, 1),
                      {"handled_turn": 0}, "yes", "confirm_profile"))

    match = matcher.match(stranger_samples, stranger_rate)
    payload = ev.profile_suggestion_payload(
        match["profile_id"], match["match_status"], match.get("similarity"),
        match.get("voiced_ms"), match.get("candidates"), match.get("model"))
    scenarios.append(("陌生人拒识", envelope(ev.EVENT_PROFILE_SUGGESTION, payload, 2),
                      {"handled_turn": 1}, None, "ask_repeat"))

    payload = ev.acoustic_event_payload(cough_events, "heuristic", 0.45, turn_id=3)
    scenarios.append(("本人咳嗽确认", envelope(ev.EVENT_ACOUSTIC_EVENT_RESULT, payload, 3),
                      {"handled_turn": 2}, "yes", "symptom_followup"))
    scenarios.append(("旁人咳嗽否认", envelope(ev.EVENT_ACOUSTIC_EVENT_RESULT, payload, 3),
                      {"handled_turn": 2}, "no", "ignore_bystander"))
    scenarios.append(("迟到事件", envelope(ev.EVENT_ACOUSTIC_EVENT_RESULT, payload, 2),
                      {"handled_turn": 3}, None, "ignore_late_event"))

    empty = ev.acoustic_event_payload([], "heuristic", 0.45, turn_id=5)
    scenarios.append(("无事件继续问诊", envelope(ev.EVENT_ACOUSTIC_EVENT_RESULT, empty, 5),
                      {"handled_turn": 4}, None, "normal_flow"))

    log_path = os.path.join(OUT, "c_replay_events.jsonl")
    with open(log_path, "w", encoding="utf-8") as f:
        for _, event, _, _, _ in scenarios:
            f.write(json.dumps(event, ensure_ascii=False) + "\n")

    report = []
    for name, event, state, answer, expected in scenarios:
        decision = c_consume(event, dict(state), answer)
        report.append({"scenario": name, "expected": expected, "actual": decision,
                       "pass": decision == expected})
    with open(os.path.join(OUT, "c_replay_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    passed = sum(1 for item in report if item["pass"])
    for item in report:
        print("%-14s -> %-22s %s" % (item["scenario"], item["actual"],
                                     "OK" if item["pass"] else "FAIL"))
    print("%d/%d 通过，日志：%s" % (passed, len(report), log_path))


if __name__ == "__main__":
    main()
