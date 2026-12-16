# -*- coding: utf-8 -*-
"""模板策略对照：单段登记 vs 三段登记（SeniorTalk，同一测试集）。"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io, speaker  # noqa: E402


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def build(config):
    templates = os.path.join(BASE, "config", "tmpl_compare.json")
    if os.path.exists(templates):
        os.remove(templates)
    return speaker.SpeakerMatcher(speaker.SpeakerTemplateStore(templates), config=config)


def trials(matcher, rows):
    same, diff = [], []
    for row in rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        stats = audio_io.voiced_stats(samples, rate)
        if stats["voiced_ms"] < matcher.config["min_voiced_ms"]:
            continue
        vector = matcher.backend.embed(samples, rate)
        for pid in matcher.store.profile_ids():
            centroid = matcher.store.centroid(pid)
            if centroid is None:
                continue
            score = speaker.cosine(vector, centroid)
            (same if pid == row.get("true_profile") else diff).append(score)
    return same, diff


def main():
    config = json.load(open(os.path.join(BASE, "config", "speaker_campp.json"), encoding="utf-8"))
    enroll_rows = load(os.path.join(BASE, "manifests", "seniortalk_enroll.jsonl"))
    test_rows = load(os.path.join(BASE, "manifests", "seniortalk_test_all.jsonl"))
    grouped = {}
    for row in enroll_rows:
        grouped.setdefault(row["profile_id"], []).append(row)

    results = {}
    for n in (1, 3):
        matcher = build(config)
        for pid, rows in grouped.items():
            for row in rows[:n]:
                samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
                matcher.enroll(pid, samples, rate)
        same, diff = trials(matcher, test_rows)
        scores = np.array(same + diff)
        labels = np.array([1] * len(same) + [0] * len(diff))
        eer, threshold = speaker.compute_eer(scores, labels)
        results["templates_%d" % n] = {
            "templates": n, "profiles": len(grouped),
            "same_mean": round(float(np.mean(same)), 4) if same else None,
            "diff_mean": round(float(np.mean(diff)), 4) if diff else None,
            "eer": eer, "eer_threshold": threshold,
            "trials": len(same) + len(diff),
        }
        print("templates=%d -> EER %s, same %.3f, diff %.3f" %
              (n, eer, np.mean(same), np.mean(diff)))

    out = os.path.join(BASE, "..", "02_实验结果", "声纹", "template_compare.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print("已写入：%s" % out)


if __name__ == "__main__":
    main()
