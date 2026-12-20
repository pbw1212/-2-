# -*- coding: utf-8 -*-
"""逐条输出 YAMNet 的语音、咳嗽、清嗓最高分，作为模型实际运行的证据。

    python tools/yamnet_scores.py --clips ../manifests/events_clips.jsonl \
        --out ../02_实验结果/声音事件/yamnet_scores.csv
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io, sound_events  # noqa: E402

SPEECH_INDEX = 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--clips", default=os.path.join(BASE, "manifests", "events_clips.jsonl"))
    parser.add_argument("--timeline", default=os.path.join(BASE, "manifests", "events_timeline.jsonl"))
    parser.add_argument("--model", default=os.path.join(BASE, "models", "yamnet.tflite"))
    parser.add_argument("--out", default=os.path.join(BASE, "..", "02_实验结果", "声音事件",
                                                      "yamnet_scores.csv"))
    args = parser.parse_args()

    scorer = sound_events.YamnetScorer(args.model, 42, 43)
    rows = []
    for path in (args.clips, args.timeline):
        for line in open(path, "r", encoding="utf-8"):
            item = json.loads(line)
            samples, rate = audio_io.load_16k(item["path"])
            scores = scorer.score_all(samples, rate)
            rows.append({
                "tag": item.get("tag"),
                "label": item.get("label", "continuous"),
                "max_speech": round(float(scores[:, SPEECH_INDEX].max()), 4),
                "max_cough": round(float(scores[:, 42].max()), 4),
                "max_throat": round(float(scores[:, 43].max()), 4),
            })

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["tag", "label", "max_speech", "max_cough", "max_throat"])
        writer.writeheader()
        writer.writerows(rows)
    print("已写入：%s（%d 条）" % (args.out, len(rows)))


if __name__ == "__main__":
    main()
