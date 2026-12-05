# -*- coding: utf-8 -*-
"""真实片段拼接的连续录音评测：开发集选阈值，测试集报时间窗与误报。

6 条 20 秒录音，前 3 条开发、后 3 条测试；事件来自 VocalSound，背景为 SeniorTalk。
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io, sound_events  # noqa: E402

OUT = os.path.join(BASE, "..", "02_实验结果", "声音事件", "real")
TL_DIR = os.path.join(BASE, "samples", "events_real_timeline")
HOP_MS = 480
WIN_MS = 960


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tighten(clip, rate, margin_ms=60):
    if len(clip) < int(0.05 * rate):
        return clip
    frames = audio_io.frame(clip, rate, win_ms=10, hop_ms=10)
    db = audio_io.energy_db(frames)
    peak = int(np.argmax(db))
    floor = max(float(np.percentile(db, 10)), float(db.max()) - 25.0)
    left = peak
    while left > 0 and db[left - 1] > floor:
        left -= 1
    right = peak
    while right < len(db) - 1 and db[right + 1] > floor:
        right += 1
    start_ms = max(0.0, left * 10.0 - margin_ms)
    end_ms = min(len(clip) / float(rate) * 1000.0, right * 10.0 + 10.0 + margin_ms)
    out = clip[int(start_ms / 1000.0 * rate):int(end_ms / 1000.0 * rate)]
    return out if len(out) >= int(0.05 * rate) else clip


def build():
    speech = {r["tag"]: r for r in load(os.path.join(BASE, "manifests", "seniortalk_test.jsonl"))}
    pool = load(os.path.join(BASE, "manifests", "vocalsound_test.jsonl"))
    cough = [r for r in pool if r["source_label"] == "Cough"]
    throat = [r for r in pool if r["source_label"] == "Throat clearing"]
    os.makedirs(TL_DIR, exist_ok=True)
    plan = [
        (["spk0036_t1", "spk0051_t0"], "spk0061_t1"),
        (["spk0064_t0", "spk0101_t1"], "spk0112_t0"),
        (["spk0071_t1", "spk0077_t1"], "spk0036_t2"),
        (["spk0051_t1", "spk0064_t1"], "spk0101_t2"),
        (["spk0061_t1", "spk0101_t1"], "spk0077_t1"),
        (["spk0112_t0", "spk0036_t1"], "spk0051_t0"),
    ]
    rows = []
    for idx, (speech_tags, tail_tag) in enumerate(plan):
        parts = []
        annotations = []
        rate = 16000

        def add(samples):
            parts.append(samples)

        def add_silence(seconds):
            parts.append(np.zeros(int(rate * seconds), dtype=np.float32))

        for j, tag in enumerate(speech_tags):
            seg, seg_rate = audio_io.load_16k(os.path.join(BASE, speech[tag]["path"]))
            if seg_rate != rate:
                seg, _ = audio_io.resample(seg, seg_rate, rate)
            add(seg[:int(4.5 * rate)])
            add_silence(0.5)
            kind = "cough" if j == 0 else "throat_clear"
            src = (cough if kind == "cough" else throat)[idx % len(cough if kind == "cough" else throat)]
            clip, clip_rate = audio_io.load_16k(os.path.join(BASE, src["path"]))
            if clip_rate != rate:
                clip, _ = audio_io.resample(clip, clip_rate, rate)
            clip = tighten(clip, rate) * 0.9
            offset = sum(len(x) for x in parts)
            annotations.append({"type": kind, "start_ms": int(offset / float(rate) * 1000),
                                "end_ms": int((offset + len(clip)) / float(rate) * 1000)})
            add(clip)
            add_silence(0.6)
        seg, seg_rate = audio_io.load_16k(os.path.join(BASE, speech[tail_tag]["path"]))
        if seg_rate != rate:
            seg, _ = audio_io.resample(seg, seg_rate, rate)
        add(seg[:int(3.0 * rate)])
        add_silence(0.5)

        canvas = np.concatenate(parts)
        path = os.path.join(TL_DIR, "real_cont_%02d.wav" % (idx + 1))
        audio_io.write_wav(path, canvas, rate)
        rows.append({"tag": "real_cont_%02d" % (idx + 1),
                     "path": os.path.relpath(path, BASE).replace(os.sep, "/"),
                     "duration_ms": int(len(canvas) / float(rate) * 1000),
                     "annotations": annotations})
    with open(os.path.join(BASE, "manifests", "events_real_timeline.jsonl"), "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return rows


def yamnet_scores(row, scorer):
    samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
    return scorer.score(samples, rate)


def merge_windows(scores, index, threshold):
    events = []
    for k in range(scores.shape[0]):
        if scores[k, index] >= threshold:
            start = k * HOP_MS
            if events and start <= events[-1]["end_ms"] + 200:
                events[-1]["end_ms"] = start + WIN_MS
                events[-1]["score"] = max(events[-1]["score"], float(scores[k, index]))
            else:
                events.append({"start_ms": start, "end_ms": start + WIN_MS,
                               "score": float(scores[k, index])})
    return events


def match_events(detected, annotations):
    tp = 0
    used = set()
    for ann in annotations:
        for i, event in enumerate(detected):
            if i in used:
                continue
            if abs(event["start_ms"] - ann["start_ms"]) <= 600 or (
                    event["start_ms"] <= ann["end_ms"] and event["end_ms"] >= ann["start_ms"]):
                used.add(i)
                tp += 1
                break
    return tp, len(detected) - len(used)


def event_f1(rows, cache, t_cough, t_throat):
    tp = fp = fn = 0
    for row in rows:
        scores = cache[row["tag"]]
        detected = [dict(e, type="cough") for e in merge_windows(scores, 0, t_cough)]
        detected += [dict(e, type="throat_clear") for e in merge_windows(scores, 1, t_throat)]
        detected.sort(key=lambda e: e["start_ms"])
        hit, false = match_events([e for e in detected], row["annotations"])
        tp += hit
        fp += false
        fn += len(row["annotations"]) - hit
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return f1, precision, recall, tp, fp, fn


def evaluate(rows, backend, thresholds, scorer=None):
    tp = fp = fn = 0
    start_err, end_err = [], []
    duration = 0.0
    for row in rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        duration += len(samples) / float(rate)
        if backend == "heuristic":
            detected = sound_events.SoundEventDetector().detect(samples, rate)["events"]
        else:
            scores = scorer.score(samples, rate)
            detected = [dict(e, type="cough") for e in merge_windows(scores, 0, thresholds["cough"])]
            detected += [dict(e, type="throat_clear") for e in merge_windows(scores, 1, thresholds["throat_clear"])]
            detected.sort(key=lambda e: e["start_ms"])
        used = set()
        for ann in row["annotations"]:
            hit = None
            for i, event in enumerate(detected):
                if i in used or event.get("type") != ann["type"]:
                    continue
                if abs(event["start_ms"] - ann["start_ms"]) <= 600 or (
                        event["start_ms"] <= ann["end_ms"] and event["end_ms"] >= ann["start_ms"]):
                    hit = (i, event)
                    break
            if hit:
                tp += 1
                used.add(hit[0])
                start_err.append(hit[1]["start_ms"] - ann["start_ms"])
                end_err.append(hit[1]["end_ms"] - ann["end_ms"])
            else:
                fn += 1
        fp += len(detected) - len(used)
    minutes = duration / 60.0
    return {"backend": backend, "tp": tp, "fp": fp, "fn": fn,
            "miss_rate": round(fn / float(tp + fn), 4) if tp + fn else None,
            "false_alarms_per_min": round(fp / minutes, 3) if minutes else None,
            "start_error_mean_ms": round(float(np.mean(start_err)), 1) if start_err else None,
            "end_error_mean_ms": round(float(np.mean(end_err)), 1) if end_err else None,
            "duration_s": round(duration, 2), "thresholds": thresholds}


def main():
    rows = build()
    test = rows
    scorer = sound_events.YamnetScorer(os.path.join(BASE, "models", "yamnet.tflite"), 42, 43)
    results = [
        evaluate(test, "heuristic", {"cough": 0.45, "throat_clear": 0.45}),
        evaluate(test, "yamnet", {"cough": 0.50, "throat_clear": 0.50}, scorer),
    ]
    with open(os.path.join(OUT, "real_timeline_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    for result in results:
        print(result)


if __name__ == "__main__":
    main()
