# -*- coding: utf-8 -*-
"""生成声音事件支路的样例音频与清单（合成咳嗽、清嗓与连续录音）。

咳嗽和清嗓用带限噪声爆发合成，连续录音把事件插在两句语音之间，并记录真实
起止时间，用于窗口合并、时间轴评测和误报统计。换成组内实录后替换样本与标注。

    python tools/make_event_samples.py --source "<biaobei wavs 目录>"
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.signal import butter, sosfilt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io  # noqa: E402

SR = 16000
DEFAULT_SOURCE = (r"C:\Users\Lenovo\Desktop\临时工作\语音信息处理综合实践网盘"
                  r"\语音合成\tacotron2\data_mandarin\biaobei\wavs")

EVENT_SPECS = {
    "cough": {"dur": 0.45, "band": (150, 1200), "decay": 0.22},
    "throat_clear": {"dur": 0.28, "band": (1200, 3500), "decay": 0.12},
}


def load_16k(path):
    samples, rate = audio_io.read_wav(path)
    return audio_io.resample(samples, rate, SR)[0]


def burst(kind, rng):
    spec = EVENT_SPECS[kind]
    n = int(SR * spec["dur"])
    noise = rng.normal(0, 1.0, size=n)
    lo, hi = spec["band"]
    sos = butter(2, [lo / (SR / 2.0), hi / (SR / 2.0)], btype="band", output="sos")
    env = np.exp(-np.arange(n) / (SR * spec["decay"]))
    y = sosfilt(sos, noise) * env
    return (y / (np.max(np.abs(y)) or 1.0) * 0.7).astype(np.float32)


def pad(x, ms):
    return np.concatenate([np.zeros(int(SR * ms / 1000.0), dtype=np.float32), x])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.source, "*.wav")))
    if len(files) < 40:
        raise SystemExit("源音频不足 40 条：%s" % args.source)
    speech_pool = files[60:100]
    rng = np.random.default_rng(args.seed)

    clips_dir = os.path.join(BASE, "samples", "events", "clips")
    cont_dir = os.path.join(BASE, "samples", "events", "continuous")
    manifest_dir = os.path.join(BASE, "manifests")
    os.makedirs(clips_dir, exist_ok=True)
    os.makedirs(cont_dir, exist_ok=True)
    os.makedirs(manifest_dir, exist_ok=True)

    clips = []

    def add_clip(tag, samples, label):
        path = os.path.join(clips_dir, tag + ".wav")
        audio_io.write_wav(path, samples, SR)
        clips.append({"tag": tag, "path": os.path.relpath(path, BASE), "label": label})

    for i in range(6):
        add_clip("cough_%02d" % (i + 1), pad(burst("cough", rng), 500), "cough")
        add_clip("throat_%02d" % (i + 1), pad(burst("throat_clear", rng), 500), "throat_clear")

    for i in range(6):
        src = load_16k(speech_pool[i])[: int(SR * 2.0)]
        add_clip("speech_%02d" % (i + 1), src, "speech")

    for i in range(6):
        noise = rng.normal(0, 0.003, size=int(SR * 2.0)).astype(np.float32)
        add_clip("noise_%02d" % (i + 1), noise, "noise")

    timeline = []
    for idx in range(3):
        pieces, events, cursor_ms = [], [], 0
        pieces.append(np.zeros(int(SR * 0.4), dtype=np.float32))
        cursor_ms += 400
        for j in range(3):
            seg = load_16k(speech_pool[20 + idx * 3 + j])[: int(SR * 2.2)]
            pieces.append(seg)
            cursor_ms += int(len(seg) * 1000 / SR)
            if j < 2:
                gap = int(SR * 0.35)
                pieces.append(np.zeros(gap, dtype=np.float32))
                cursor_ms += 350
            if (idx + j) % 3 == 0:
                ev = burst("cough", rng)
                ev_ms = int(len(ev) * 1000 / SR)
                events.append({"type": "cough", "start_ms": cursor_ms,
                               "end_ms": cursor_ms + ev_ms})
                pieces.append(ev)
                cursor_ms += ev_ms
            elif (idx + j) % 3 == 1:
                ev = burst("throat_clear", rng)
                ev_ms = int(len(ev) * 1000 / SR)
                events.append({"type": "throat_clear", "start_ms": cursor_ms,
                               "end_ms": cursor_ms + ev_ms})
                pieces.append(ev)
                cursor_ms += ev_ms
        pieces.append(np.zeros(int(SR * 0.5), dtype=np.float32))
        audio = np.concatenate(pieces)
        path = os.path.join(cont_dir, "cont_%02d.wav" % (idx + 1))
        audio_io.write_wav(path, audio, SR)
        timeline.append({"tag": "cont_%02d" % (idx + 1),
                         "path": os.path.relpath(path, BASE),
                         "annotations": events})

    with open(os.path.join(manifest_dir, "events_clips.jsonl"), "w", encoding="utf-8") as f:
        for row in clips:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(manifest_dir, "events_timeline.jsonl"), "w", encoding="utf-8") as f:
        for row in timeline:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("已生成事件片段：%d 条，连续录音：%d 条" % (len(clips), len(timeline)))
    print("样例目录：%s" % os.path.join(BASE, "samples", "events"))


if __name__ == "__main__":
    main()
