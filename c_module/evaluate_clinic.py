"""Diagnostic comparison of the four-way menu, independent of subsequent slot filling."""
import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

from .dialog import DialogService
from .nlu import load_data, make_event, normalize
from .service_model import CLARIFY, LocalServiceModel
from .services import GENERIC


def summarize_replay(path):
    """Count actual gate and side-channel events without exporting patient speech or identifiers."""
    with path.open(encoding="utf-8-sig") as source:
        events = [json.loads(line) for line in source if line.strip()]
    run = next(e for e in events if e.get("type") == "run")
    result = next(e for e in reversed(events) if e.get("type") == "result")
    gates, finals, receipts = [], [], {}
    issues, actions = [], []
    for i, event in enumerate(events):
        key = (event.get("session_id"), event.get("turn_id"))
        name, body = event.get("event"), event.get("payload", {})
        if name == "REPLY_REQUEST":
            actions.append(body["action"])
        elif name == "PLAYBACK_RESULT" and body["status"] == "completed":
            receipts[key] = i
        elif name == "LISTEN_START":
            gates.append(key)
            if (key[1] > 1 or run.get("unified_services")) and (key[0], key[1] - 1) not in receipts:
                issues.append({"turn": key[1], "issue": "missing_prior_playback"})
        elif name == "ASR_FINAL":
            finals.append(key)
            if key not in gates:
                issues.append({"turn": key[1], "issue": "missing_gate"})
    results = {}
    for consumer in ("B", "D"):
        traces = [e for e in events if e.get("type") == "side_channel" and e["consumer"] == consumer]
        results[consumer] = {"status": dict(Counter(e["status"] for e in traces)),
                             "max_wait_ms": max((e.get("wait_ms", 0) for e in traces), default=None)}
    return {"input": run["input"], "asr": run["asr_model_id"], "tts": run["tts"], "playback": run["playback"],
            "closed": result["closed"], "wakes": sum(e.get("type") == "wake" for e in events),
            "gates": len(gates), "finals": len(finals), "one_gate_per_final": bool(gates) and
            gates == finals and len(set(gates)) == len(gates), "issues": issues, "actions": actions,
            "side_channels": results, "handoff_status": [e["status"] for e in events if e.get("type") == "handoff"]}


def evaluate(model=None):
    rows = []
    with DialogService(phase3=True, unified_services=True, continuous=True) as service:
        flow = service.phase3.services
        for i, case in enumerate(load_data("service_eval.json")):
            text = case["text"]
            clean = normalize(text)[0]
            event = make_event("ASR_FINAL", "test", i + 1, {"status": "ok", "final_text": text})
            nlu = service.nlu.process(event)["payload"]
            rule = flow._route(text, clean, nlu)
            row = {**case, "rules": rule or CLARIFY, "fallback": rule is None}
            if model:
                start = perf_counter()
                label = model.classify(text, flow.menu)
                row["elapsed_ms"] = round(1000 * (perf_counter() - start), 2)
                row["model"] = label
                row["combined"] = rule or (CLARIFY if GENERIC.fullmatch(clean) else label or CLARIFY)
            rows.append(row)
    names = ["rules", "model", "combined"] if model else ["rules"]
    return {"summary": {"total": len(rows), "by_route": dict(Counter(row["route"] for row in rows)),
                        "fallback": sum(row["fallback"] for row in rows),
                        "invalid": sum(row.get("model") is None for row in rows) if model else 0,
                        "correct": {k: sum(row[k] == row["route"] for row in rows) for k in names}},
            "rows": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--port", type=int)
    modes.add_argument("--log", type=Path, help="summarize an integration.stage2 JSONL log")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    result = (summarize_replay(args.log) if args.log else
              evaluate(LocalServiceModel(args.port, timeout=10) if args.port else None))
    if args.out:
        args.out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(result.get("summary", result), ensure_ascii=False))
