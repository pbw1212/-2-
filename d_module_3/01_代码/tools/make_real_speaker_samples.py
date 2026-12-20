# -*- coding: utf-8 -*-
"""从组内 A 模块的实测音频整理真实声纹样例（三种 TTS 音色）。

来源：a_module/examples/clinic/audio（dev_* 为 Huihui，test_* 为 Kangkang / Yaoyao）。
按音色划分登记与测试，测试句子不参与登记。

    python tools/make_real_speaker_samples.py --source "<repo>/a_module/examples/clinic/audio"
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

ENROLL = {
    "p001": ["dev_01-01.wav", "dev_02-01.wav", "dev_03-01.wav", "dev_04-01.wav"],
    "p002": ["test_01-01.wav", "test_04-01.wav", "test_05-01.wav", "test_12-01.wav"],
    "p003": ["test_02-01.wav", "test_03-01.wav", "test_06-01.wav", "test_07-01.wav"],
}
TEST = {
    "p001": ["dev_05-01.wav", "dev_06-01.wav", "dev_07-01.wav", "dev_08-01.wav"],
    "p002": ["test_13-01.wav", "test_15-01.wav", "test_17-01.wav", "test_19-01.wav"],
    "p003": ["test_09-01.wav", "test_11-01.wav", "test_14-01.wav",
             "test_16-01.wav", "test_18-01.wav", "test_20-01.wav"],
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True)
    args = parser.parse_args()
    src = os.path.abspath(args.source)
    if not os.path.isdir(src):
        raise SystemExit("找不到音频目录：%s" % src)

    enroll_dir = os.path.join(BASE, "samples", "speaker_real", "enroll")
    test_dir = os.path.join(BASE, "samples", "speaker_real", "test")
    os.makedirs(enroll_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    enroll_rows, test_rows = [], []
    for pid, names in ENROLL.items():
        for name in names:
            dst = os.path.join(enroll_dir, "%s_%s" % (pid, name))
            shutil.copyfile(os.path.join(src, name), dst)
            enroll_rows.append({"profile_id": pid,
                                "path": os.path.relpath(dst, BASE)})
    for pid, names in TEST.items():
        for name in names:
            dst = os.path.join(test_dir, "%s_%s" % (pid, name))
            shutil.copyfile(os.path.join(src, name), dst)
            test_rows.append({"tag": "%s_%s" % (pid, os.path.splitext(name)[0]),
                              "path": os.path.relpath(dst, BASE),
                              "true_profile": pid})

    manifest_dir = os.path.join(BASE, "manifests")
    os.makedirs(manifest_dir, exist_ok=True)
    with open(os.path.join(manifest_dir, "speaker_real_enroll.jsonl"), "w",
              encoding="utf-8") as f:
        for row in enroll_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(os.path.join(manifest_dir, "speaker_real_test.jsonl"), "w",
              encoding="utf-8") as f:
        for row in test_rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print("登记 %d 条、测试 %d 条（3 种音色）" % (len(enroll_rows), len(test_rows)))
    print("样例目录：%s" % os.path.join(BASE, "samples", "speaker_real"))


if __name__ == "__main__":
    main()
