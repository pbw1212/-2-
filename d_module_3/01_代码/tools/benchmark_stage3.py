# -*- coding: utf-8 -*-
"""第三阶段整轮耗时：声纹候选、事件检测与二者串联。

    python tools/benchmark_stage3.py --device desktop --repeat 3
    python3 tools/benchmark_stage3.py --device pi --repeat 3 \
        --out ../02_实验结果/第三阶段/耗时_pi.json

测量对象是已解码的 16 kHz 音频，不含麦克风采集、TTS 播放和 C 的追问。
同一批 20 条 SeniorTalk 测试语音（有声时长 >= 1.2 s），每条重复 3 次，取 P50/P90。
"""
from __future__ import annotations

import argparse
import json
import os
import platform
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


def make_matcher(config_file, tag):
    config = json.load(open(os.path.join(BASE, "config", config_file), encoding="utf-8"))
    path = os.path.join(BASE, "config", "_bench_%s_templates.json" % tag)
    if os.path.exists(path):
        os.remove(path)
    matcher = speaker.SpeakerMatcher(speaker.SpeakerTemplateStore(path), config=config)
    for row in load(os.path.join(BASE, "manifests", "seniortalk_enroll.jsonl")):
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        matcher.enroll(row["profile_id"], samples, rate)
    return matcher


def timed(fn, args, repeat):
    for _ in range(3):
        fn(*args)
    values = []
    for _ in range(repeat):
        started = time.perf_counter()
        fn(*args)
        values.append((time.perf_counter() - started) * 1000.0)
    return {"mean_ms": round(float(np.mean(values)), 2),
            "p50_ms": percentile(values, 50),
            "p90_ms": percentile(values, 90)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--device", default="desktop")
    parser.add_argument("--clips", type=int, default=20)
    parser.add_argument("--out", default=os.path.join(
        BASE, "..", "02_实验结果", "第三阶段", "耗时_desktop.json"))
    args = parser.parse_args()

    rows = []
    for row in load(os.path.join(BASE, "manifests", "seniortalk_test_all.jsonl")):
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        if audio_io.voiced_stats(samples, rate)["voiced_ms"] >= 1200:
            rows.append((row, samples, rate))
        if len(rows) >= args.clips:
            break
    if not rows:
        raise SystemExit("没有满足条件的测试语音")

    campp = make_matcher("speaker_campp.json", "campp")
    eres = make_matcher("speaker_eres2netv2.json", "eres2")
    event_config = json.load(open(os.path.join(BASE, "config",
                                               "sound_events_yamnet.json"),
                                  encoding="utf-8"))
    event_detector = sound_events.SoundEventDetector(config=event_config)

    output = {
        "stage": 3,
        "device": args.device,
        "repeat": args.repeat,
        "clips": len(rows),
        "note": "已解码音频；不含采集、C 追问和 E 播放；每条语音为一次业务轮次。",
        "environment": {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
        },
        "models": {
            "speaker_selected": "campp",
            "speaker_alternate": "eres2netv2",
            "events": "yamnet",
        },
    }
    branches = {
        "speaker_campp": (campp.match, (0, 0)),
        "speaker_eres2netv2": (eres.match, (0, 0)),
        "yamnet_events": (event_detector.detect, (0, 0)),
    }
    for name, (fn, _) in branches.items():
        times = []
        for row, samples, rate in rows:
            for _ in range(args.repeat):
                started = time.perf_counter()
                if name == "yamnet_events":
                    fn(samples, rate, turn_id=1)
                else:
                    fn(samples, rate)
                times.append((time.perf_counter() - started) * 1000.0)
        output[name] = {
            "mean_ms": round(float(np.mean(times)), 2),
            "p50_ms": percentile(times, 50),
            "p90_ms": percentile(times, 90),
        }

    combined = []
    for row, samples, rate in rows:
        for _ in range(args.repeat):
            started = time.perf_counter()
            campp.match(samples, rate)
            event_detector.detect(samples, rate, turn_id=1)
            combined.append((time.perf_counter() - started) * 1000.0)
    output["selected_chain"] = {
        "branches": "speaker_campp + yamnet_events",
        "mean_ms": round(float(np.mean(combined)), 2),
        "p50_ms": percentile(combined, 50),
        "p90_ms": percentile(combined, 90),
    }
    output["model_size_mb"] = {
        "campp": round(os.path.getsize(os.path.join(
            BASE, "models", "campplus.onnx")) / 1048576.0, 2)
        if os.path.exists(os.path.join(BASE, "models", "campplus.onnx")) else None,
        "eres2netv2": round(os.path.getsize(os.path.join(
            BASE, "models", "eres2netv2.onnx")) / 1048576.0, 2)
        if os.path.exists(os.path.join(BASE, "models", "eres2netv2.onnx")) else None,
        "yamnet": round(os.path.getsize(os.path.join(
            BASE, "models", "yamnet.tflite")) / 1048576.0, 2),
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
