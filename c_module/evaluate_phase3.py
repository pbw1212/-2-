"""Replay the same synthetic follow-up tasks with profile preferences on and off."""

import argparse
import json
from pathlib import Path

from .dialog import DialogService
from .nlu import make_event


PEOPLE = (
    ("王秀英", "康复科", "布洛芬", "周四", "周二"),
    ("刘志强", "骨科", "阿司匹林", "周五", "周二"),
)


def dialogue(service, session_id, texts):
    context, = service.start_session(session_id)
    replies = []
    for text in texts:
        if context is None:
            raise ValueError(f"session {session_id} closed before its scripted input was consumed")
        turn = context["turn_id"]
        response, = service.handle(make_event("ASR_FINAL", session_id, turn, {"status": "ok", "final_text": text}))
        payload = response["payload"]
        replies.append({"text": text, "action": payload["action"], "reply": payload["reply_text"]})
        after = service.handle(make_event("PLAYBACK_RESULT", session_id, turn, {
            "status": "completed", "reply_id": payload["reply_id"],
        }))
        context = after[0] if after else None
    return replies


def evaluate():
    with DialogService(phase3=True, reference_date="2026-12-09") as service:
        for index, (name, _, drug, _, _) in enumerate(PEOPLE):
            dialogue(service, f"seed-{index}", (
                "我是" + name, "是我", "记住以后周二不方便", f"我头晕两天，吃了{drug}", "对", "不交接",
            ))
        rows = []
        for enabled in (True, False):
            service.phase3.profile_features = enabled
            for index, (name, department, drug, preferred, override) in enumerate(PEOPLE):
                session_id = f"compare-{int(enabled)}-{index}"
                replies = dialogue(service, session_id, (
                    "我是" + name, "是我", f"推荐{department}复诊选项", f"推荐{department}复诊选项，这次只有周二有空",
                    "头晕三天", "用药跟上次一样",
                ))
                if replies[-1]["action"] != "restate_confirm":
                    state = service.sessions[session_id]
                    context = state.context
                    turn = context["turn_id"]
                    response, = service.handle(make_event("ASR_FINAL", session_id, turn, {
                        "status": "ok", "final_text": "吃了" + drug,
                    }))
                    replies.append({"text": "吃了" + drug, "action": response["payload"]["action"],
                                    "reply": response["payload"]["reply_text"]})
                fields = service.sessions[session_id].fields
                medication = fields.get("current_medication")
                rows.append({
                    "profile": index + 1,
                    "enabled": enabled,
                    "follow_ups": sum(row["action"] == "ask_slot" for row in replies[4:]),
                    "repeated_questions": sum(row["action"] == "ask_slot" for row in replies[5:]),
                    "correct_medication": medication is not None and medication.value == drug,
                    "correct_source": medication is not None and medication.source == (
                        "confirmed_history" if enabled else "self_report"
                    ),
                    "preference_changes_option": preferred in replies[2]["reply"],
                    "current_override_correct": override in replies[3]["reply"],
                    "replies": replies,
                })
    metrics = ("follow_ups", "repeated_questions", "correct_medication", "correct_source",
               "preference_changes_option", "current_override_correct")
    summary = {
        arm: {"cases": len(PEOPLE), **{key: sum(row[key] for row in rows if row["enabled"] == enabled)
                                      for key in metrics}}
        for arm, enabled in (("on", True), ("off", False))
    }
    return {"summary": summary, "rows": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="optional JSON with per-turn replies and metrics")
    args = parser.parse_args()
    result = evaluate()
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
