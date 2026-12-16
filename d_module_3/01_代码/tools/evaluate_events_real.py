# -*- coding: utf-8 -*-
"""真实声音事件评测：VocalSound 正样本 + SeniorTalk 正常语音负样本。

三组同输入对照：
  1. heuristic：现有能量/谐波性规则；
  2. yamnet_fixed：YAMNet，全类固定阈值 0.5；
  3. yamnet_calibrated：YAMNet，开发集分类别校准阈值。

    python tools/evaluate_events_real.py
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io, sound_events  # noqa: E402

OUT = os.path.join(BASE, "..", "02_实验结果", "声音事件", "real")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build_manifests():
    dev = load(os.path.join(BASE, "manifests", "vocalsound_val.jsonl"))
    test = load(os.path.join(BASE, "manifests", "vocalsound_test.jsonl"))
    speech_dev = load(os.path.join(BASE, "manifests", "speech_dev.jsonl"))
    speech_test = load(os.path.join(BASE, "manifests", "speech_test.jsonl"))
    for row in speech_dev + speech_test:
        row["label"] = "speech"
    dev = dev + speech_dev
    test = test + speech_test
    for name, rows in (("events_real_dev.jsonl", dev), ("events_real_test.jsonl", test)):
        with open(os.path.join(BASE, "manifests", name), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dev, test


def make_backend(name):
    if name == "heuristic":
        return sound_events.SoundEventDetector()
    return sound_events.YamnetScorer(os.path.join(BASE, "models", "yamnet.tflite"), 42, 43)


def clip_scores(backend, scorer_obj, rows):
    scored = []
    for row in rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        start = time.perf_counter()
        if backend == "heuristic":
            events = scorer_obj.detect(samples, rate)["events"]
            cough = max([e["score"] for e in events if e["type"] == "cough"] or [0.0])
            throat = max([e["score"] for e in events if e["type"] == "throat_clear"] or [0.0])
        else:
            scores = scorer_obj.score(samples, rate)
            cough = float(scores[:, 0].max())
            throat = float(scores[:, 1].max())
        elapsed = (time.perf_counter() - start) * 1000.0
        scored.append({"row": row, "cough": cough, "throat": throat, "ms": elapsed})
    return scored


def f1_at(scored, label, threshold):
    tp = fp = fn = 0
    for item in scored:
        truth = item["row"]["label"]
        key = "throat" if label == "throat_clear" else label
        pred = item[key] >= threshold
        if truth == label and pred:
            tp += 1
        elif truth != label and pred:
            fp += 1
        elif truth == label and not pred:
            fn += 1
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, tp, fp, fn


def choose(scored, label):
    best = None
    for step in range(5, 96, 1):
        threshold = step / 100.0
        precision, recall, f1, *_ = f1_at(scored, label, threshold)
        key = (f1, threshold)
        if best is None or key > best[0]:
            best = (key, threshold)
    return best[1]


def evaluate(scored, thresholds, tag):
    result = {}
    for label in ("cough", "throat_clear"):
        precision, recall, f1, tp, fp, fn = f1_at(scored, label, thresholds[label])
        result[label] = {"precision": round(precision, 4), "recall": round(recall, 4),
                         "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn,
                         "threshold": thresholds[label]}
    correct = 0
    for item in scored:
        truth = item["row"]["label"]
        cough_ok = item["cough"] >= thresholds["cough"]
        throat_ok = item["throat"] >= thresholds["throat_clear"]
        if cough_ok and item["cough"] >= item["throat"]:
            pred = "cough"
        elif throat_ok:
            pred = "throat_clear"
        else:
            pred = "background"
        expected = truth if truth in ("cough", "throat_clear") else "background"
        correct += 1 if pred == expected else 0
    result["accuracy"] = round(correct / float(len(scored)), 4)
    result["items"] = len(scored)
    result["mean_ms"] = round(float(np.mean([s["ms"] for s in scored])), 2)
    result["p90_ms"] = round(float(np.percentile([s["ms"] for s in scored], 90)), 2)
    result["tag"] = tag
    return result


def main():
    dev, test = build_manifests()
    os.makedirs(OUT, exist_ok=True)
    summary = {}
    details = []
    for backend in ("heuristic", "yamnet"):
        scorer_obj = make_backend(backend)
        dev_scored = clip_scores(backend, scorer_obj, dev)
        test_scored = clip_scores(backend, scorer_obj, test)
        if backend == "heuristic":
            thresholds = {"cough": 0.45, "throat_clear": 0.45}
            summary["heuristic"] = evaluate(test_scored, thresholds, "heuristic")
        else:
            fixed = {"cough": 0.5, "throat_clear": 0.5}
            summary["yamnet_fixed"] = evaluate(test_scored, fixed, "yamnet_fixed")
            calibrated = {"cough": choose(dev_scored, "cough"),
                          "throat_clear": choose(dev_scored, "throat_clear")}
            summary["yamnet_calibrated"] = evaluate(test_scored, calibrated, "yamnet_calibrated")
            summary["yamnet_calibrated"]["dev_thresholds"] = calibrated
        for item in test_scored:
            details.append({"backend": backend, "tag": item["row"]["tag"],
                            "label": item["row"]["label"], "cough": round(item["cough"], 4),
                            "throat": round(item["throat"], 4), "ms": round(item["ms"], 2)})
    with open(os.path.join(OUT, "real_events_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(OUT, "real_events_scores.csv"), "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(details[0].keys()))
        writer.writeheader()
        writer.writerows(details)
    for key, value in summary.items():
        print(key, json.dumps(value, ensure_ascii=False))


if __name__ == "__main__":
    main()
