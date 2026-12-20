# -*- coding: utf-8 -*-
"""从 VocalSound parquet 抽取真实咳嗽、清嗓与其他发声，生成评测 manifest。"""
from __future__ import annotations

import json
import os
import random
import sys
import wave

import pyarrow.parquet as pq

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = r"C:\Users\Lenovo\Desktop\临时工作\_work\data"
OUT = os.path.join(BASE, "samples", "vocalsound")
PLAN = {
    "val": {"Cough": 20, "Throat clearing": 20,
            "Sneeze": 10, "Sniff": 10, "Sigh": 10, "Laughter": 10},
    "test": {"Cough": 50, "Throat clearing": 50,
             "Sneeze": 25, "Sniff": 25, "Sigh": 25, "Laughter": 25},
}
LABEL = {"Cough": "cough", "Throat clearing": "throat_clear",
         "Sneeze": "other", "Sniff": "other", "Sigh": "other", "Laughter": "other"}


def main():
    rng = random.Random(20261205)
    for split, plan in PLAN.items():
        table = pq.read_table(os.path.join(DATA, "vocalsound_%s.parquet" % split),
                              columns=["audio", "answer", "spk_id"])
        answers = table.column("answer").to_pylist()
        audio = table.column("audio").to_pylist()
        spks = table.column("spk_id").to_pylist()

        index = {}
        for i, ans in enumerate(answers):
            index.setdefault(ans, []).append(i)

        rows = []
        for ans, count in plan.items():
            picked = rng.sample(index[ans], min(count, len(index[ans])))
            for i in picked:
                blob = audio[i]["bytes"]
                rel_dir = os.path.join("samples", "vocalsound", split, LABEL[ans])
                os.makedirs(os.path.join(BASE, rel_dir), exist_ok=True)
                name = "%s_%s_%s.wav" % (LABEL[ans], ans.replace(" ", ""), spks[i])
                path = os.path.join(BASE, rel_dir, name)
                counter = 1
                while os.path.exists(path):
                    name = "%s_%s_%s_%d.wav" % (LABEL[ans], ans.replace(" ", ""), spks[i], counter)
                    path = os.path.join(BASE, rel_dir, name)
                    counter += 1
                with open(path, "wb") as f:
                    f.write(blob)
                rows.append({"tag": "%s_%s" % (split, os.path.splitext(name)[0]),
                             "path": os.path.relpath(path, BASE).replace(os.sep, "/"),
                             "label": LABEL[ans], "source_label": ans,
                             "speaker": spks[i]})
        manifest = os.path.join(BASE, "manifests", "vocalsound_%s.jsonl" % split)
        with open(manifest, "w", encoding="utf-8") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print("%s: %d 条 -> %s" % (split, len(rows), manifest))


if __name__ == "__main__":
    main()
