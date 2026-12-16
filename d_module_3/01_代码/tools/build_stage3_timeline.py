# -*- coding: utf-8 -*-
"""构造第三阶段连续录音留出集（开发 6 条 / 测试 6 条）。

背景语音来自 SeniorTalk，事件来自 VocalSound，均为真实录音片段；
开发集只用 dev 说话人与 VocalSound val，测试集只用测试说话人与 VocalSound test。
每条录音含 2 次咳嗽、2 次清嗓，另有 1 个其他发声干扰片段，干扰片段不标注。

    python tools/build_stage3_timeline.py
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io  # noqa: E402

OUT_DIR = os.path.join(BASE, "samples", "events_stage3", "timeline")
RATE = audio_io.TARGET_SR


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def longest_segment(samples, max_seconds=3.0):
    stats = audio_io.voiced_stats(samples, RATE)
    segments = stats["segments"]
    if segments:
        start_ms, end_ms = max(segments, key=lambda pair: pair[1] - pair[0])
        if end_ms - start_ms >= 800:
            start = max(0, int((start_ms - 80) / 1000.0 * RATE))
            end = min(len(samples), int((start_ms + max_seconds * 1000) / 1000.0 * RATE))
            if end - start >= int(0.8 * RATE):
                return samples[start:end]
    return samples[:int(max_seconds * RATE)]


def tighten(clip, margin_ms=60):
    if len(clip) < int(0.05 * RATE):
        return clip
    frames = audio_io.frame(clip, RATE, win_ms=10, hop_ms=10)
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
    end_ms = min(len(clip) / float(RATE) * 1000.0,
                 right * 10.0 + 10.0 + margin_ms)
    out = clip[int(start_ms / 1000.0 * RATE):int(end_ms / 1000.0 * RATE)]
    return out if len(out) >= int(0.05 * RATE) else clip


def load_event_pool(manifest):
    pools = {"cough": [], "throat_clear": [], "other": []}
    for row in load(os.path.join(BASE, manifest)):
        if row.get("label") in pools:
            samples, _ = audio_io.load_16k(os.path.join(BASE, row["path"]))
            pools[row["label"]].append({
                "samples": tighten(samples),
                "source": row.get("source_label"),
                "tag": row.get("tag"),
            })
    return pools


def load_speech(manifest):
    segments = []
    for row in load(os.path.join(BASE, manifest)):
        samples, _ = audio_io.load_16k(os.path.join(BASE, row["path"]))
        segment = longest_segment(samples)
        if len(segment) >= int(0.8 * RATE):
            segments.append({"samples": segment, "tag": row.get("tag"),
                             "profile": row.get("true_profile") or row.get("profile_id")})
    return segments


def main():
    splits = [
        ("dev", ["manifests/seniortalk_dev.jsonl"], "manifests/vocalsound_val.jsonl"),
        ("test", ["manifests/seniortalk_enroll.jsonl", "manifests/seniortalk_test.jsonl",
                  "manifests/seniortalk_stranger.jsonl"], "manifests/vocalsound_test.jsonl"),
    ]
    os.makedirs(OUT_DIR, exist_ok=True)
    for split, speech_manifests, event_manifest in splits:
        speech = []
        for manifest in speech_manifests:
            speech.extend(load_speech(manifest))
        pools = load_event_pool(event_manifest)
        # 每个 split 24 个目标事件，取前 12 个咳嗽与 12 个清嗓，避免重复。
        targets = {
            "cough": pools["cough"][:12],
            "throat_clear": pools["throat_clear"][:12],
        }
        distractors = pools["other"][:6]
        if len(speech) < 30 or len(targets["cough"]) < 12 or \
                len(targets["throat_clear"]) < 12 or len(distractors) < 6:
            raise SystemExit("%s 数据不足：语音 %d，咳嗽 %d，清嗓 %d，其他 %d" % (
                split, len(speech), len(targets["cough"]), len(targets["throat_clear"]),
                len(distractors)))

        rows = []
        for clip_index in range(6):
            parts = []

            def add(samples):
                parts.append(np.asarray(samples, dtype=np.float32))

            def add_silence(seconds):
                add(np.zeros(int(RATE * seconds), dtype=np.float32))

            add_silence(0.4)
            annotations = []
            # 每次发声后插入一个目标事件；第 2 段语音后放其他发声干扰。
            event_plan = ["cough", "throat_clear", "cough", "throat_clear"]
            event_plan = event_plan[clip_index % 4:] + event_plan[:clip_index % 4]
            for i in range(5):
                speech_item = speech[(clip_index * 5 + i) % len(speech)]
                add(speech_item["samples"])
                add_silence(0.5)
                if i < 4:
                    kind = event_plan[i]
                    target = targets[kind][clip_index * 2 + (i // 2)]
                    offset = sum(len(part) for part in parts)
                    add(target["samples"])
                    annotations.append({
                        "type": kind,
                        "start_ms": int(offset * 1000.0 / RATE),
                        "end_ms": int((offset + len(target["samples"])) * 1000.0 / RATE),
                        "source": target["source"],
                    })
                    add_silence(0.4)
                if i == 2:
                    distractor = distractors[clip_index]
                    add(distractor["samples"])
                    add_silence(0.4)
            add_silence(0.4)
            canvas = np.concatenate(parts)
            relative = "samples/events_stage3/timeline/%s_cont_%02d.wav" % (
                split, clip_index + 1)
            path = os.path.join(BASE, relative)
            audio_io.write_wav(path, canvas, RATE)
            rows.append({
                "tag": "%s_cont_%02d" % (split, clip_index + 1),
                "path": relative,
                "duration_ms": int(len(canvas) * 1000.0 / RATE),
                "annotations": annotations,
                "distractor": distractors[clip_index]["tag"],
            })
        manifest = "manifests/stage3_timeline_%s.jsonl" % split
        with open(os.path.join(BASE, manifest), "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("%s: %d 条，%d 个目标事件，%.1f 秒" % (
            split, len(rows), sum(len(row["annotations"]) for row in rows),
            sum(row["duration_ms"] for row in rows) / 1000.0))


if __name__ == "__main__":
    main()
