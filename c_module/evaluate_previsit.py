"""Compare rules and optional loopback llama-server instances on the same field cases."""

import argparse
from collections import Counter
import json
from math import ceil
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

from .field_model import LocalFieldModel
from .nlu import load_data
from .previsit import extract_fields


def evaluate(cases, infer):
    rows = []
    for item in cases:
        start = perf_counter()
        fields, status, rejected = infer(item["text"], item.get("expected_field"), item.get("draft"))
        elapsed_ms = (perf_counter() - start) * 1000
        rows.append({
            "id": item["id"], "expected": item["expected"], "status": status,
            "rejected_fields": rejected, "elapsed_ms": elapsed_ms,
            "predicted": {key: [field.value, field.status] for key, field in fields.items()},
        })
    statuses = Counter(row["status"] for row in rows)
    latencies = sorted(row["elapsed_ms"] for row in rows)
    correct = sum(sum(row["predicted"].get(key) == value for key, value in row["expected"].items()) for row in rows)
    return {
        "samples": len(rows), "status_counts": dict(statuses),
        "exact_samples": sum(row["status"] == "ok" and row["expected"] == row["predicted"] for row in rows),
        "correct_fields": correct, "expected_fields": sum(len(row["expected"]) for row in rows),
        "extra_fields": sum(len(row["predicted"].keys() - row["expected"].keys()) for row in rows),
        "rejected_fields": sum(row["rejected_fields"] for row in rows),
        "valid_format_samples": statuses["ok"] + statuses["rejected"],
        "timeout_samples": statuses["timeout"], "first_measured_ms": rows[0]["elapsed_ms"],
        "p50_ms": median(latencies), "p90_ms": latencies[ceil(len(latencies) * .9) - 1],
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", nargs=2, action="append", default=[], metavar=("LABEL", "PORT"))
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--data", type=Path, help="alternative field diagnostic cases")
    args = parser.parse_args()
    cases = json.loads(args.data.read_text(encoding="utf-8-sig")) if args.data else load_data("previsit_eval.json")
    runs = {"rules": evaluate(cases, lambda text, field, _: (extract_fields(text, field), "ok", 0))}
    for label, port in args.model:
        if label in runs:
            parser.error(f"duplicate label: {label}")
        try:
            backend = LocalFieldModel(int(port), timeout=args.timeout)
        except ValueError as exc:
            parser.error(str(exc))
        sample = cases[0]
        _, status, _ = backend.extract(sample["text"], sample.get("expected_field"), sample.get("draft"))
        if status in ("unavailable", "timeout"):
            runs[label] = {"execution": "not_run", "probe_status": status, "port": backend.port}
        else:
            runs[label] = {"execution": "ran", "port": backend.port, "probe_status": status, **evaluate(cases, backend.extract)}
    report = {
        "platform": platform.platform(), "python": platform.python_version(),
        "dataset": str(args.data or "c_module/data/previsit_eval.json"), "data_source": "synthetic diagnostic cases",
        "model_timing": "after one unmeasured probe; no model load or process RSS measurement",
        "runs": runs,
    }
    output = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        args.out.write_text(output + "\n", encoding="utf-8")
    print(json.dumps({name: {k: v for k, v in run.items() if k != "rows"} for name, run in runs.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
