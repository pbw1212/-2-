# -*- coding: utf-8 -*-
"""第三阶段声音事件实验：阈值校准、合并策略与时间轴留出评测。

实验口径：
  1. VocalSound val + SeniorTalk 语音开发集选咳嗽/清嗓阈值；
  2. VocalSound test + SeniorTalk 语音留出集报告查准、查全、F1 与混淆矩阵；
  3. 第三阶段新构造的开发/测试连续录音各 6 条，开发集选合并间隔与最短事件；
  4. 测试连续录音只评测一次，并按统一时间容差报告漏报、误报/分钟和起止误差；
  5. 另做背景语音叠加测试，检验非现场实录之外的噪声鲁棒性。

    python tools/stage3_events.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
import platform
import sys
import time

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io, sound_events  # noqa: E402

OUT = os.path.join(BASE, "..", "02_实验结果", "第三阶段", "声音事件")
YAMNET = os.path.join(BASE, "models", "yamnet.tflite")
TOLERANCE_MS = 600
GAPS_MS = (0, 160, 320, 480, 520, 640, 800)
MIN_EVENT_MS = (100, 200, 300)


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_json(path, data):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_event_manifests():
    """与第二阶段相同：开发 90 条、测试 232 条。文件已存在时直接复用。"""
    dev_path = os.path.join(BASE, "manifests", "events_real_dev.jsonl")
    test_path = os.path.join(BASE, "manifests", "events_real_test.jsonl")
    if os.path.exists(dev_path) and os.path.exists(test_path):
        dev, test = load(dev_path), load(test_path)
        if all(os.path.exists(os.path.join(BASE, row["path"])) for row in dev[:3] + test[:3]):
            return dev, test
    dev = load(os.path.join(BASE, "manifests", "vocalsound_val.jsonl"))
    test = load(os.path.join(BASE, "manifests", "vocalsound_test.jsonl"))
    speech_dev = load(os.path.join(BASE, "manifests", "speech_dev.jsonl"))
    speech_test = load(os.path.join(BASE, "manifests", "speech_test.jsonl"))
    for row in speech_dev + speech_test:
        row["label"] = "speech"
    dev = dev + speech_dev
    test = test + speech_test
    for path, rows in ((dev_path, dev), (test_path, test)):
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dev, test


def score_clips(scorer, rows, prefix="", label_override=None):
    out = []
    for row in rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        started = time.perf_counter()
        scores = scorer.score(samples, rate)
        elapsed = (time.perf_counter() - started) * 1000.0
        item = {"row": row, "cough": float(scores[:, 0].max()),
                "throat": float(scores[:, 1].max()), "ms": elapsed,
                "tag": prefix + row.get("tag", ""),
                "label": label_override or row.get("label")}
        out.append(item)
    return out


def f1_at(scored, label, threshold):
    tp = fp = fn = 0
    key = "throat" if label == "throat_clear" else label
    for item in scored:
        truth = item["label"]
        pred = item[key] >= threshold
        if truth == label and pred:
            tp += 1
        elif truth != label and pred:
            fp += 1
        elif truth == label and not pred:
            fn += 1
    precision = tp / float(tp + fp) if tp + fp else 0.0
    recall = tp / float(tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1, tp, fp, fn


def choose_threshold(scored, label):
    best = None
    for step in range(5, 96):
        threshold = step / 100.0
        precision, recall, f1, *_ = f1_at(scored, label, threshold)
        key = (f1, threshold)
        if best is None or key > best[0]:
            best = (key, threshold)
    return best[1]


def select_stage3_thresholds(dev_clips, dev_timeline, scorer, gap_ms=520,
                             min_event_ms=100):
    """在开发集上选类别阈值。

    纯片段开发集上咳嗽/清嗓 F1 最高的阈值偏高，直接搬到连续录音会漏掉
    中间夹在语音里的短事件。因此先约束片段四类准确率不低于 0.65，再在
    开发连续录音上选事件 F1 更高的阈值；并列时取较高的阈值，避免无依据地
    降低门槛。测试集不参与这一选择。
    """
    rows = []
    best = None
    for cough_step in range(30, 96, 5):
        for throat_step in range(5, 96, 5):
            thresholds = {"cough": cough_step / 100.0,
                          "throat_clear": throat_step / 100.0}
            clip_dev = evaluate_clips(dev_clips, thresholds, "dev_clip")
            passes = clip_dev["accuracy"] >= 0.65
            timeline_dev, _, _ = timeline_metrics(
                dev_timeline, scorer, thresholds, gap_ms, min_event_ms,
                refine=True, tag="dev_timeline")
            row = {
                "cough": thresholds["cough"], "throat_clear": thresholds["throat_clear"],
                "clip_dev_accuracy": clip_dev["accuracy"],
                "clip_dev_cough_f1": clip_dev["cough"]["f1"],
                "clip_dev_throat_f1": clip_dev["throat_clear"]["f1"],
                "passes_clip_accuracy_ge_0_65": passes,
                "timeline_dev_f1": timeline_dev["f1"],
                "timeline_dev_tp": timeline_dev["tp"],
                "timeline_dev_fp": timeline_dev["fp"],
                "timeline_dev_fn": timeline_dev["fn"],
            }
            rows.append(row)
            if passes:
                key = (timeline_dev["f1"], thresholds["cough"],
                       thresholds["throat_clear"], clip_dev["accuracy"])
                if best is None or key > best[0]:
                    best = (key, row)
    return ({"cough": best[1]["cough"], "throat_clear": best[1]["throat_clear"]},
            best[1], rows)


def confusion(scored, thresholds):
    matrix = {
        "cough": {"cough": 0, "throat_clear": 0, "background": 0},
        "throat_clear": {"cough": 0, "throat_clear": 0, "background": 0},
        "other": {"cough": 0, "throat_clear": 0, "background": 0},
        "speech": {"cough": 0, "throat_clear": 0, "background": 0},
    }
    for item in scored:
        truth = item["label"]
        if truth not in ("cough", "throat_clear"):
            truth = "speech" if truth == "speech" else "other"
        cough_ok = item["cough"] >= thresholds["cough"]
        throat_ok = item["throat"] >= thresholds["throat_clear"]
        if cough_ok and item["cough"] >= item["throat"]:
            pred = "cough"
        elif throat_ok:
            pred = "throat_clear"
        else:
            pred = "background"
        matrix[truth][pred] += 1
    return matrix


def evaluate_clips(scored, thresholds, tag, model="yamnet"):
    result = {"tag": tag, "model": model, "thresholds": thresholds}
    for label in ("cough", "throat_clear"):
        precision, recall, f1, tp, fp, fn = f1_at(scored, label, thresholds[label])
        result[label] = {
            "precision": round(precision, 4), "recall": round(recall, 4),
            "f1": round(f1, 4), "tp": tp, "fp": fp, "fn": fn,
        }
    correct = sum(1 for item in scored if classify(item, thresholds) ==
                  (item["label"] if item["label"] in ("cough", "throat_clear") else "background"))
    result["accuracy"] = round(correct / float(len(scored)), 4) if scored else 0.0
    result["items"] = len(scored)
    result["mean_ms"] = round(float(np.mean([item["ms"] for item in scored])), 2) if scored else 0.0
    result["p90_ms"] = round(float(np.percentile([item["ms"] for item in scored], 90)), 2) \
        if scored else 0.0
    result["confusion"] = confusion(scored, thresholds)
    return result


def classify(item, thresholds):
    cough_ok = item["cough"] >= thresholds["cough"]
    throat_ok = item["throat"] >= thresholds["throat_clear"]
    if cough_ok and item["cough"] >= item["throat"]:
        return "cough"
    if throat_ok:
        return "throat_clear"
    return "background"


def evaluate_error_cases(scored, thresholds, tag):
    cases = []
    for item in scored:
        truth = item["label"]
        expected = truth if truth in ("cough", "throat_clear") else "background"
        predicted = classify(item, thresholds)
        if predicted != expected:
            cases.append({
                "tag": item["tag"], "truth": truth, "predicted": predicted,
                "cough_score": round(item["cough"], 4),
                "throat_score": round(item["throat"], 4),
                "error": "漏报" if expected != "background" else "误报",
            })
    return cases


def load_timeline(manifest):
    rows = []
    for row in load(os.path.join(BASE, "manifests", manifest)):
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        rows.append({"tag": row["tag"], "samples": samples, "rate": rate,
                     "annotations": row.get("annotations", []),
                     "duration_ms": row.get("duration_ms")})
    return rows


def score_timeline(scorer, rows):
    bundles = []
    for row in rows:
        started = time.perf_counter()
        scores = scorer.score(row["samples"], row["rate"])
        bundles.append({"row": row, "scores": scores,
                        "ms": (time.perf_counter() - started) * 1000.0})
    return bundles


def detect_bundle(bundle, scorer, thresholds, gap_ms, min_event_ms, refine=True):
    config = {
        "model": "yamnet", "threshold": 0.5, "thresholds": thresholds,
        "window_ms": 960, "hop_ms": 480, "merge_gap_ms": gap_ms,
        "min_event_ms": min_event_ms, "refine": refine,
    }
    detector = sound_events.SoundEventDetector(scorer=scorer, config=config)
    return detector.detect_from_scores(bundle["scores"], bundle["row"]["samples"],
                                       bundle["row"]["rate"])


def match_timeline_events(detected, annotations, tolerance_ms=TOLERANCE_MS):
    used = set()
    hits = []
    for ann in annotations:
        best = None
        for index, event in enumerate(detected):
            if index in used or event["type"] != ann["type"]:
                continue
            if abs(event["start_ms"] - ann["start_ms"]) <= tolerance_ms or (
                    event["start_ms"] <= ann["end_ms"] and
                    event["end_ms"] >= ann["start_ms"]):
                best = (index, event)
                break
        if best:
            used.add(best[0])
            hits.append((ann, best[1]))
    return hits, len(detected) - len(used)


def timeline_metrics(bundles, scorer, thresholds, gap_ms, min_event_ms,
                     refine=True, tag="", per_class=False):
    tp = fp = fn = 0
    duration_s = 0.0
    start_err, end_err = [], []
    per = {"cough": {"tp": 0, "fp": 0, "fn": 0},
           "throat_clear": {"tp": 0, "fp": 0, "fn": 0}}
    detections = []
    false_positive_cases = []
    for bundle in bundles:
        row = bundle["row"]
        result = detect_bundle(bundle, scorer, thresholds, gap_ms, min_event_ms, refine)
        hits, false_events = match_timeline_events(result["events"], row["annotations"])
        hit_ids = set(id(hit[1]) for hit in hits)
        tp += len(hits)
        fp += false_events
        fn += len(row["annotations"]) - len(hits)
        duration_s += len(row["samples"]) / float(row["rate"])
        for ann, event in hits:
            start_err.append(event["start_ms"] - ann["start_ms"])
            end_err.append(event["end_ms"] - ann["end_ms"])
            per[ann["type"]]["tp"] += 1
        for ann in row["annotations"]:
            if not any(hit[0] is ann for hit in hits):
                per[ann["type"]]["fn"] += 1
        for event in result["events"]:
            if id(event) not in hit_ids:
                false_positive_cases.append({
                    "clip": row["tag"], "type": event["type"],
                    "start_ms": event["start_ms"], "end_ms": event["end_ms"],
                    "score": event["score"], "score_threshold":
                        thresholds.get(event["type"], 0.5),
                })
        detections.append({"clip": row["tag"], "events": result["events"]})
    precision = tp / float(tp + fp) if tp + fp else 0.0
    recall = tp / float(tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    minutes = duration_s / 60.0
    result = {
        "tag": tag, "thresholds": thresholds,
        "gap_ms": gap_ms, "min_event_ms": min_event_ms, "refine": refine,
        "tp": tp, "fp": fp, "fn": fn,
        "precision": round(precision, 4), "recall": round(recall, 4),
        "f1": round(f1, 4),
        "miss_rate": round(fn / float(tp + fn), 4) if tp + fn else None,
        "false_alarms_per_min": round(fp / minutes, 3) if minutes else None,
        "start_error_mean_ms": round(float(np.mean(start_err)), 1) if start_err else None,
        "end_error_mean_ms": round(float(np.mean(end_err)), 1) if end_err else None,
        "duration_s": round(duration_s, 2),
    }
    if per_class:
        result["per_class"] = per
    return result, detections, false_positive_cases


def mix_at_snr(signal, background, snr_db):
    length = len(signal)
    if len(background) < length:
        background = np.pad(background, (0, length - len(background)), mode="wrap")
    signal = np.asarray(signal, dtype=np.float32)
    bg = np.asarray(background[:length], dtype=np.float32)
    scale = (np.sqrt(np.mean(signal.astype(np.float64) ** 2) + 1e-12) /
             (10.0 ** (snr_db / 20.0) *
              np.sqrt(np.mean(bg.astype(np.float64) ** 2) + 1e-12)))
    mixed = signal + bg * scale
    peak = float(np.max(np.abs(mixed))) if len(mixed) else 1.0
    if peak > 0.99:
        mixed = mixed * (0.99 / peak)
    return mixed.astype(np.float32)


def background_pool():
    rows = load(os.path.join(BASE, "manifests", "seniortalk_test_all.jsonl"))
    pool = []
    for row in rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        pool.append({"tag": row.get("tag"), "samples": samples, "rate": rate})
    return pool


def overlay_clips(scorer, scored, rows, pool, snr_db):
    out = []
    for index, item in enumerate(scored):
        row = item["row"]
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        background = pool[(index + 7) % len(pool)]["samples"]
        mixed = mix_at_snr(samples, background, snr_db)
        scores = scorer.score(mixed, rate)
        out.append({
            "row": row, "cough": float(scores[:, 0].max()),
            "throat": float(scores[:, 1].max()), "ms": 0.0,
            "tag": "snr%d_%s" % (snr_db, row.get("tag", "")),
            "label": row.get("label"),
        })
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    dev, test = build_event_manifests()
    scorer = sound_events.YamnetScorer(YAMNET, 42, 43)
    dev_scored = score_clips(scorer, dev)
    test_scored = score_clips(scorer, test)

    clip_calibrated = {
        "cough": choose_threshold(dev_scored, "cough"),
        "throat_clear": choose_threshold(dev_scored, "throat_clear"),
    }
    fixed = {"cough": 0.5, "throat_clear": 0.5}

    # 连续录音留出集：先用开发集选阈值，再用开发集选合并参数。
    dev_timeline = score_timeline(scorer, load_timeline("stage3_timeline_dev.jsonl"))
    test_timeline = score_timeline(scorer, load_timeline("stage3_timeline_test.jsonl"))
    stage3_thresholds, threshold_best, threshold_grid = select_stage3_thresholds(
        dev_scored, dev_timeline, scorer)
    with open(os.path.join(OUT, "stage3_event_threshold_grid.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(threshold_grid[0].keys()))
        writer.writeheader()
        writer.writerows(threshold_grid)

    clip_results = {
        "yamnet_fixed": evaluate_clips(test_scored, fixed, "yamnet_fixed"),
        "yamnet_clip_calibrated": evaluate_clips(
            test_scored, clip_calibrated, "yamnet_clip_calibrated"),
        "yamnet_stage3": evaluate_clips(
            test_scored, stage3_thresholds, "yamnet_stage3"),
    }
    clip_results["yamnet_clip_calibrated"]["dev_thresholds"] = clip_calibrated
    clip_results["yamnet_stage3"]["dev_thresholds"] = stage3_thresholds
    error_cases = evaluate_error_cases(test_scored, stage3_thresholds, "yamnet_stage3")
    with open(os.path.join(OUT, "stage3_events_error_cases.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tag", "truth", "predicted",
                                               "cough_score", "throat_score", "error"])
        writer.writeheader()
        writer.writerows(error_cases)
    with open(os.path.join(OUT, "stage3_events_clip_predictions.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tag", "label", "cough", "throat",
                                               "predicted", "ms"])
        writer.writeheader()
        for item in test_scored:
            writer.writerow({
                "tag": item["tag"], "label": item["label"],
                "cough": round(item["cough"], 5), "throat": round(item["throat"], 5),
                "predicted": classify(item, stage3_thresholds), "ms": round(item["ms"], 2),
            })

    grid = []
    for gap in GAPS_MS:
        for min_ms in MIN_EVENT_MS:
            result, _, _ = timeline_metrics(
                dev_timeline, scorer, stage3_thresholds, gap, min_ms,
                refine=True, tag="dev_gap%d_min%d" % (gap, min_ms))
            grid.append(result)
    # 小开发集上 0.01 F1 的差异不足以支持放弃原有 520/100；并列或几乎并列时
    # 保留第二阶段已使用的稳定参数。
    best_f1 = max(item["f1"] for item in grid)
    default = next(item for item in grid
                   if item["gap_ms"] == 520 and item["min_event_ms"] == 100)
    if best_f1 - default["f1"] <= 0.01:
        selected = default
    else:
        selected = max(grid, key=lambda item: (item["f1"], -item["fp"],
                                               item["gap_ms"],
                                               item["min_event_ms"]))
    selected_gap = selected["gap_ms"]
    selected_min = selected["min_event_ms"]
    best = selected
    test_metrics = {}
    detections = {}
    false_cases = {}
    for name, thresholds, gap, min_ms, refine in [
        ("yamnet_fixed", fixed, 520, 100, True),
        ("yamnet_clip_calibrated", clip_calibrated, 520, 100, True),
        ("yamnet_stage3", stage3_thresholds, selected_gap, selected_min, True),
    ]:
        result, events, cases = timeline_metrics(
            test_timeline, scorer, thresholds, gap, min_ms, refine,
            tag=name, per_class=(name == "yamnet_stage3"))
        test_metrics[name] = result
        detections[name] = events
        false_cases[name] = cases

    overlay = {}
    pool = background_pool()
    for snr in (15, 5):
        noisy = overlay_clips(scorer, test_scored, test, pool, snr)
        overlay["snr_%ddb" % snr] = evaluate_clips(
            noisy, stage3_thresholds, "overlay_snr_%ddb" % snr)
    with open(os.path.join(OUT, "stage3_timeline_grid.csv"), "w",
              encoding="utf-8-sig", newline="") as f:
        fields = ["gap_ms", "min_event_ms", "tp", "fp", "fn", "f1", "precision",
                  "recall", "miss_rate", "false_alarms_per_min", "tag"]
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in grid:
            writer.writerow(dict((key, row.get(key)) for key in fields))

    summary = {
        "protocol": {
            "clip_development": {"items": len(dev), "source": "VocalSound val + SeniorTalk speech"},
            "clip_test": {"items": len(test), "source": "VocalSound test + SeniorTalk speech"},
            "timeline_development": {"clips": len(dev_timeline), "seconds":
                                     sum(len(b["row"]["samples"]) / float(b["row"]["rate"])
                                         for b in dev_timeline)},
            "timeline_test": {"clips": len(test_timeline), "seconds":
                              sum(len(b["row"]["samples"]) / float(b["row"]["rate"])
                                  for b in test_timeline)},
            "tolerance_ms": TOLERANCE_MS,
            "clip_calibration_thresholds": clip_calibrated,
            "threshold_rule": "开发集片段四类准确率不低于 0.65 的候选中，"
                              "选开发连续录音事件 F1 最高；并列取较高阈值",
            "thresholds": stage3_thresholds,
            "best_dev_threshold_candidate": threshold_best,
            "selected_merge_gap_ms": selected_gap,
            "selected_min_event_ms": selected_min,
            "best_dev_timeline": best,
            "note": "连续录音由真实 Speech 片段与 VocalSound 事件拼接；事件归属由 C 追问，"
                    "D 不判定本人或旁人。",
        },
        "clip_test": clip_results,
        "timeline_test": test_metrics,
        "overlay_test": overlay,
        "model": {
            "name": "YAMNet (AudioSet, TensorFlow Lite)",
            "file": "models/yamnet.tflite",
            "size_mb": round(os.path.getsize(YAMNET) / 1048576.0, 2),
            "sha256": sha256(YAMNET),
        },
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
        },
    }
    write_json(os.path.join(OUT, "stage3_events_summary.json"), summary)
    write_json(os.path.join(OUT, "stage3_timeline_detections.json"), detections)
    write_json(os.path.join(OUT, "stage3_timeline_false_positives.json"), false_cases)

    # 桌面推理耗时，供与板端补测对照。
    durations = []
    for _ in range(3):
        for item in test_scored[:20]:
            samples, rate = audio_io.load_16k(os.path.join(BASE, item["row"]["path"]))
            started = time.perf_counter()
            scorer.score(samples, rate)
            durations.append((time.perf_counter() - started) * 1000.0)
    write_json(os.path.join(OUT, "stage3_event_latency.json"), {
        "device": "desktop", "repeat": 3, "clips": 20,
        "yamnet_window": {
            "mean_ms": round(float(np.mean(durations)), 2),
            "p50_ms": round(float(np.percentile(durations, 50)), 2),
            "p90_ms": round(float(np.percentile(durations, 90)), 2),
        },
        "model_size_mb": round(os.path.getsize(YAMNET) / 1048576.0, 2),
    })

    print("片段校准阈值：%s；第三阶段阈值：%s" %
          (clip_calibrated, stage3_thresholds))
    print("片段：固定 %s / 第三阶段 %s" %
          (clip_results["yamnet_fixed"]["cough"]["f1"],
           clip_results["yamnet_stage3"]["cough"]["f1"]))
    print("开发集选中：gap=%d ms，min_event=%d ms，F1=%.3f" %
          (selected_gap, selected_min, best["f1"]))
    print("测试时间轴：%s" % test_metrics["yamnet_stage3"])
    print("已写入：%s" % os.path.abspath(OUT))
    return 0


if __name__ == "__main__":
    sys.exit(main())
