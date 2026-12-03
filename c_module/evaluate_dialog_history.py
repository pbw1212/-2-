"""对照同一末轮回复在空白会话和有历史状态的预问诊会话中的写入。"""

import argparse
import json
from pathlib import Path

from .dialog import DialogService
from .nlu import load_data, make_event


def say(service, context, text):
    event = make_event("ASR_FINAL", context["session_id"], context["turn_id"], {
        "status": "ok", "final_text": text,
    })
    reply, = service.handle(event)
    return reply


def acknowledge(service, reply):
    event = make_event("PLAYBACK_RESULT", reply["session_id"], reply["turn_id"], {
        "status": "completed", "reply_id": reply["payload"]["reply_id"],
    })
    context, = service.handle(event)
    return context


def field_pairs(fields):
    return {name: [value.value, value.status] for name, value in fields.items()}


def replay(service, session_id, prefix, final_text):
    context, = service.start_session(session_id)
    history = []
    for text in prefix:
        reply = say(service, context, text)
        history.append({"text": text, **{
            key: reply["payload"][key] for key in ("reply_text", "action")
        }})
        context = acknowledge(service, reply)

    state = service.sessions[session_id]
    before = state.fields.copy()
    final_reply = say(service, context, final_text)
    after = state.fields
    changed = {key: value for key, value in after.items() if before.get(key) != value}
    return {
        "history": history,
        "expected_slot": context["payload"]["expected_slot"],
        "draft_before": field_pairs(before),
        "draft_after": field_pairs(after),
        "changes": field_pairs(changed),
        "removed_slots": sorted(before.keys() - after.keys()),
        "final_action": final_reply["payload"]["action"],
    }


def evaluate(cases):
    rows = []
    with DialogService(reference_date="2026-12-03") as service:
        for case in cases:
            case_id = case["id"]
            with_history = replay(service, f"{case_id}-history", case["prefix"], case["reply"])
            if with_history["expected_slot"] != case["previous_field"]:
                raise ValueError(f"{case_id} 的历史未产生标注的槽位")
            without_history = replay(service, f"{case_id}-final", (), case["reply"])
            rows.append({
                "id": case_id, "reply": case["reply"], "expected_changes": case["expected"],
                "final_only": without_history, "with_history": with_history,
            })
    return {"summary": {arm: summarize(rows, arm) for arm in ("final_only", "with_history")}, "rows": rows}


def summarize(rows, arm):
    summary = {
        "turns": len(rows),
        "exact_turns": 0,
        "correct_target_slots": 0,
        "target_slots": 0,
        "unexpected_slot_writes": 0,
        "wrong_target_slot_writes": 0,
        "non_target_prior_slots": 0,
        "preserved_prior_slots": 0,
    }
    for row in rows:
        expected = row["expected_changes"]
        actual = row[arm]
        changes = actual["changes"]
        summary["exact_turns"] += changes == expected and not actual["removed_slots"]
        summary["target_slots"] += len(expected)
        summary["correct_target_slots"] += sum(changes.get(key) == value for key, value in expected.items())
        summary["unexpected_slot_writes"] += len(changes.keys() - expected.keys())
        summary["wrong_target_slot_writes"] += sum(
            changes[key] != expected[key] for key in changes.keys() & expected.keys()
        )
        for key, value in row["with_history"]["draft_before"].items():
            if key not in expected:
                summary["non_target_prior_slots"] += 1
                summary["preserved_prior_slots"] += actual["draft_after"].get(key) == value
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    output = evaluate(load_data("dialog_history_eval.json"))
    if args.out:
        args.out.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output["summary"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
