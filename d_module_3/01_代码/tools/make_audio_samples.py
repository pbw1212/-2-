# -*- coding: utf-8 -*-
"""生成声纹支路的样例音频与清单（模拟说话人）。

没有多说话人录音时，用同一批语音做音高与频响变换，构造 3 位已登记说话人和
1 位未登记说话人，用来验证模板、阈值、拒识、时长门槛和评测脚本。换真实录音
后只需替换样本与清单，代码与阈值流程不变。

    python tools/make_audio_samples.py --source "<biaobei wavs 目录>"
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import numpy as np
from scipy.signal import butter, resample_poly, sosfilt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io  # noqa: E402

SR = 16000
DEFAULT_SOURCE = (r"C:\Users\Lenovo\Desktop\临时工作\语音信息处理综合实践网盘"
                  r"\语音合成\tacotron2\data_mandarin\biaobei\wavs")

SPEAKERS = {
    "p001": {"factor": 1.00, "band": (80, 7600), "noise_db": 45},
    "p002": {"factor": 0.70, "band": (100, 3500), "noise_db": 40},
    "p003": {"factor": 1.45, "band": (500, 7000), "noise_db": 40},
}
STRANGER_GLOB = (r"C:\Users\Lenovo\Desktop\临时工作\语音信息处理综合实践网盘"
                 r"\语音识别\wenet_expri\examples\s1\data\*.wav")


def load_16k(path):
    samples, rate = audio_io.read_wav(path)
    return audio_io.resample(samples, rate, SR)[0]


def bandpass(x, band):
    nyq = SR / 2.0
    sos = butter(4, [band[0] / nyq, band[1] / nyq], btype="band", output="sos")
    return sosfilt(sos, x)


def transform(x, cfg, rng):
    y = resample_poly(x, int(round(cfg["factor"] * 100)), 100)
    y = bandpass(y, cfg["band"])
    rms = np.sqrt(np.mean(y ** 2) + 1e-12)
    noise = rng.normal(0, rms * 10 ** (-cfg["noise_db"] / 20.0), size=len(y))
    y = y + noise
    peak = np.max(np.abs(y)) or 1.0
    return (y / peak * 0.6).astype(np.float32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--seed", type=int, default=20261124)
    args = parser.parse_args()

    files = sorted(glob.glob(os.path.join(args.source, "*.wav")))
    if len(files) < 30:
        raise SystemExit("源音频不足 30 条：%s" % args.source)
    files = files[10:70]
    rng = np.random.default_rng(args.seed)

    samples_dir = os.path.join(BASE, "samples", "speaker")
    manifest_dir = os.path.join(BASE, "manifests")
    for sub in ("enroll", "test"):
        os.makedirs(os.path.join(samples_dir, sub), exist_ok=True)
    os.makedirs(manifest_dir, exist_ok=True)

    enroll, test = [], []
    cursor = 0
    for pid, cfg in SPEAKERS.items():
        for i in range(3):
            src = load_16k(files[cursor])
            cursor += 1
            if len(src) < SR * 2:
                src = np.pad(src, (0, SR * 2 - len(src)))
            dst = os.path.join(samples_dir, "enroll", "%s_%02d.wav" % (pid, i + 1))
            audio_io.write_wav(dst, transform(src, cfg, rng), SR)
            enroll.append({"profile_id": pid, "path": os.path.relpath(dst, BASE)})
        for i in range(2):
            src = load_16k(files[cursor])
            cursor += 1
            if len(src) < SR * 2:
                src = np.pad(src, (0, SR * 2 - len(src)))
            dst = os.path.join(samples_dir, "test", "%s_t%d.wav" % (pid, i + 1))
            audio_io.write_wav(dst, transform(src, cfg, rng), SR)
            test.append({"tag": "%s_t%d" % (pid, i + 1), "path": os.path.relpath(dst, BASE),
                         "true_profile": pid})

    # 未登记者：换成另一位真实说话人的录音，避免用同一声源的变声冒充陌生人
    strangers = sorted(glob.glob(STRANGER_GLOB))
    if not strangers:
        raise SystemExit("找不到未登记说话人的样例音频：%s" % STRANGER_GLOB)
    stranger = load_16k(strangers[0])
    for i, offset in enumerate((0.2, 2.0)):
        start = int(offset * SR)
        seg = stranger[start:start + int(3.0 * SR)]
        seg = seg + rng.normal(0, 1e-3, size=len(seg)).astype(np.float32)
        dst = os.path.join(samples_dir, "test", "s999_t%d.wav" % (i + 1))
        audio_io.write_wav(dst, seg / (np.max(np.abs(seg)) or 1.0) * 0.6, SR)
        test.append({"tag": "s999_t%d" % (i + 1), "path": os.path.relpath(dst, BASE),
                     "true_profile": None})

    # 太短与静音：验证时长门槛与无模板/空输入分支
    short_src = load_16k(files[cursor])[: int(SR * 0.6)]
    short_path = os.path.join(samples_dir, "test", "too_short.wav")
    audio_io.write_wav(short_path, short_src, SR)
    test.append({"tag": "too_short", "path": os.path.relpath(short_path, BASE),
                 "true_profile": None, "kind": "too_short"})

    silence = (rng.normal(0, 1e-4, size=SR * 2)).astype(np.float32)
    silence_path = os.path.join(samples_dir, "test", "silence.wav")
    audio_io.write_wav(silence_path, silence, SR)
    test.append({"tag": "silence", "path": os.path.relpath(silence_path, BASE),
                 "true_profile": None, "kind": "silence"})

    with open(os.path.join(manifest_dir, "speaker_enroll.jsonl"), "w", encoding="utf-8") as f:
        for row in enroll:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(manifest_dir, "speaker_test.jsonl"), "w", encoding="utf-8") as f:
        for row in test:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print("已生成声纹样例：%d 条登记、%d 条测试" % (len(enroll), len(test)))
    print("样例目录：%s" % samples_dir)
    print("清单：%s" % manifest_dir)


if __name__ == "__main__":
    main()
