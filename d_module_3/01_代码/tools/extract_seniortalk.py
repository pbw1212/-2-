# -*- coding: utf-8 -*-
"""从 SeniorTalk 测试分片整理真实老年语音样例。

说话人编号来自文件名（Elderly0014S0046W0003.wav → 0014）。按人划分：
5 位开发、10 位已登记测试、4 位未登记；已登记每人 3 条登记 + 3 条测试，互不重叠。
另外导出正常说话负样本，供声音事件评测使用。

    python tools/extract_seniortalk.py --parquet ".../seniortalk_test_0.parquet"
"""
from __future__ import annotations

import argparse
import json
import os
import re
import wave

import pyarrow.parquet as pq

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(BASE, "samples", "seniortalk")
PATTERN = re.compile(r"Elderly(\d+)S")


def speaker_of(path):
    match = PATTERN.search(os.path.basename(path))
    return "spk" + match.group(1) if match else None


def write_wav(path, blob):
    with open(path, "wb") as f:
        f.write(blob)
    with wave.open(path, "rb") as w:
        return round(w.getnframes() / float(w.getframerate()), 2)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parquet", required=True, nargs="+")
    args = parser.parse_args()

    by_speaker = {}
    for source in args.parquet:
        table = pq.read_table(source, columns=["path", "text"])
        pairs = list(zip(table.column("path").to_pylist(), table.column("text").to_pylist()))
        print("%s: %d 条" % (os.path.basename(source), len(pairs)))
        for item, text in pairs:
            spk = speaker_of(item["path"])
            if not spk:
                continue
            by_speaker.setdefault(spk, []).append((item["bytes"], item["path"], text))

    usable = sorted(s for s, rows in by_speaker.items() if len(rows) >= 6)
    if len(usable) < 19:
        raise SystemExit("可用说话人不足 19：%d" % len(usable))
    dev = usable[:5]
    enrolled = usable[5:15]
    strangers = usable[15:19]
    print("说话人 %d，开发 %d，已登记 %d，未登记 %d" % (len(usable), len(dev), len(enrolled), len(strangers)))

    splits = {"dev": dev, "enroll": enrolled, "test": enrolled, "stranger": strangers}
    for name in splits:
        os.makedirs(os.path.join(OUT, name), exist_ok=True)

    enroll_rows, test_rows, dev_rows, neg_rows = [], [], [], []
    for spk in enrolled:
        rows = by_speaker[spk][:6]
        for i, (blob, path, text) in enumerate(rows[:3]):
            dst = os.path.join(OUT, "enroll", "%s_%d.wav" % (spk, i))
            write_wav(dst, blob)
            enroll_rows.append({"profile_id": spk, "path": os.path.relpath(dst, BASE).replace(os.sep, "/")})
        for i, (blob, path, text) in enumerate(rows[3:6]):
            dst = os.path.join(OUT, "test", "%s_t%d.wav" % (spk, i))
            write_wav(dst, blob)
            test_rows.append({"tag": "%s_t%d" % (spk, i),
                              "path": os.path.relpath(dst, BASE).replace(os.sep, "/"),
                              "true_profile": spk})
    for spk in dev:
        for i, (blob, path, text) in enumerate(by_speaker[spk][:6]):
            dst = os.path.join(OUT, "dev", "%s_%d.wav" % (spk, i))
            write_wav(dst, blob)
            dev_rows.append({"tag": "%s_d%d" % (spk, i),
                             "path": os.path.relpath(dst, BASE).replace(os.sep, "/"),
                             "true_profile": spk, "split": "dev"})
    for spk in strangers:
        for i, (blob, path, text) in enumerate(by_speaker[spk][:3]):
            dst = os.path.join(OUT, "stranger", "%s_%d.wav" % (spk, i))
            write_wav(dst, blob)
            neg_rows.append({"tag": "%s_s%d" % (spk, i),
                             "path": os.path.relpath(dst, BASE).replace(os.sep, "/"),
                             "true_profile": None})

    # 正常说话负样本：从开发与未登记说话人里各取，供事件评测
    # 这里必须是浅拷贝：后续会改写 label/tag，不能把 seniortalk_dev 或
    # seniortalk_stranger 里的同一批字典一起改掉。
    speech_dev = [dict(r) for r in dev_rows[:10]]
    speech_test = [dict(r) for r in dev_rows[10:]] + [dict(r) for r in neg_rows[:20]]
    for i, row in enumerate(speech_dev):
        row["label"] = "speech"
        row["tag"] = "speech_dev_%02d" % i
    for i, row in enumerate(speech_test):
        row["label"] = "speech"
        row["tag"] = "speech_test_%02d" % i

    def dump(name, rows):
        path = os.path.join(BASE, "manifests", name)
        with open(path, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("%s: %d 条" % (name, len(rows)))

    dump("seniortalk_enroll.jsonl", enroll_rows)
    dump("seniortalk_test.jsonl", test_rows)
    # 第三阶段统一口径：已登记测试 + 未登记陌生人，供一次性评测全部 42 条。
    dump("seniortalk_test_all.jsonl", test_rows + neg_rows)
    dump("seniortalk_dev.jsonl", dev_rows)
    dump("seniortalk_stranger.jsonl", neg_rows)
    dump("speech_dev.jsonl", speech_dev)
    dump("speech_test.jsonl", speech_test)


if __name__ == "__main__":
    main()
