# -*- coding: utf-8 -*-
"""D 模块推理耗时：声纹嵌入与事件检测的 P50/P90，可在电脑或树莓派上跑。

    python tools/benchmark_latency.py --repeat 3
    python3 tools/benchmark_latency.py --device pi --out ../02_实验结果/耗时_pi.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io, sound_events, speaker  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def percentile(values, q):
    return round(float(np.percentile(values, q)), 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--device", default="desktop")
    parser.add_argument("--out", default=os.path.join(BASE, "..", "02_实验结果", "耗时.json"))
    args = parser.parse_args()

    real_manifest = os.path.join(BASE, "manifests", "events_real_test.jsonl")
    clips = load(real_manifest) if os.path.exists(real_manifest) else []
    if not clips or not all(os.path.exists(os.path.join(BASE, row["path"])) for row in clips[:5]):
        clips = load(os.path.join(BASE, "manifests", "events_clips.jsonl"))
    clips = clips[:20]
    detector = sound_events.SoundEventDetector()
    scorer = sound_events.YamnetScorer(os.path.join(BASE, "models", "yamnet.tflite"), 42, 43)
    matcher = None
    try:
        config = json.load(open(os.path.join(BASE, "config", "speaker_campp.json"), encoding="utf-8"))
        templates = os.path.join(BASE, "config", "latency_templates.json")
        if os.path.exists(templates):
            os.remove(templates)
        store = speaker.SpeakerTemplateStore(templates)
        matcher = speaker.SpeakerMatcher(store, config=config)
        enroll = load(os.path.join(BASE, "manifests", "speaker_enroll.jsonl"))[:3]
        for row in enroll:
            samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
            matcher.enroll(row["profile_id"], samples, rate)
    except Exception as exc:
        print("声纹耗时跳过：%s" % exc)

    results = {"device": args.device, "repeat": args.repeat, "clips": len(clips)}
    for name in ("heuristic", "yamnet"):
        times = []
        for _ in range(args.repeat):
            for row in clips:
                samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
                start = time.perf_counter()
                if name == "heuristic":
                    detector.detect(samples, rate)
                else:
                    scorer.score(samples, rate)
                times.append((time.perf_counter() - start) * 1000.0)
        results[name] = {"mean_ms": round(float(np.mean(times)), 2),
                         "p50_ms": percentile(times, 50),
                         "p90_ms": percentile(times, 90)}

    if matcher is not None:
        times = []
        for _ in range(args.repeat):
            for row in clips[:5]:
                samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
                start = time.perf_counter()
                try:
                    matcher.match(samples, rate)
                except Exception:
                    continue
                times.append((time.perf_counter() - start) * 1000.0)
        if times:
            results["speaker"] = {"mean_ms": round(float(np.mean(times)), 2),
                                  "p50_ms": percentile(times, 50),
                                  "p90_ms": percentile(times, 90)}
    results["model_size_mb"] = {
        "yamnet": round(os.path.getsize(os.path.join(BASE, "models", "yamnet.tflite")) / 1048576.0, 2),
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
