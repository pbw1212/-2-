# -*- coding: utf-8 -*-
"""把逐条事件分数汇总成混淆矩阵（四类 × 三预测）。"""
from __future__ import annotations

import csv
import json
import os

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(BASE, "..", "02_实验结果", "声音事件", "real", "real_events_scores.csv")
OUT = os.path.join(BASE, "..", "02_实验结果", "声音事件", "real")
LABELS = ["cough", "throat_clear", "other", "speech"]
PRED = ["cough", "throat_clear", "background"]
CONFIGS = {
    "heuristic": ("heuristic", 0.45, 0.45),
    "yamnet_fixed": ("yamnet", 0.50, 0.50),
    "yamnet_calibrated": ("yamnet", 0.91, 0.33),
}


def predict(row, tc, tt):
    cough = float(row["cough"]) >= tc
    throat = float(row["throat"]) >= tt
    if cough and (not throat or float(row["cough"]) >= float(row["throat"])):
        return "cough"
    if throat:
        return "throat_clear"
    return "background"


def main():
    rows = list(csv.DictReader(open(SRC, encoding="utf-8-sig")))
    summary = {}
    lines = ["# 真实事件混淆矩阵", ""]
    for name, (backend, tc, tt) in CONFIGS.items():
        matrix = {truth: {p: 0 for p in PRED} for truth in LABELS}
        for row in rows:
            if row["backend"] != backend:
                continue
            truth = row["label"]
            matrix[truth][predict(row, tc, tt)] += 1
        summary[name] = {"thresholds": {"cough": tc, "throat_clear": tt}, "matrix": matrix}
        lines.append("## %s（咳嗽 %.2f / 清嗓 %.2f）" % (name, tc, tt))
        lines.append("")
        lines.append("| 真实 \\ 预测 | cough | throat_clear | background |")
        lines.append("| --- | --- | --- | --- |")
        for truth in LABELS:
            lines.append("| %s | %d | %d | %d |" % (
                truth, matrix[truth]["cough"], matrix[truth]["throat_clear"],
                matrix[truth]["background"]))
        lines.append("")

    with open(os.path.join(OUT, "confusion_events.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "confusion_events.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    print("\n".join(lines[-14:]))


if __name__ == "__main__":
    main()
