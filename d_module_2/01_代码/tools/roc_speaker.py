# -*- coding: utf-8 -*-
"""声纹 ROC / DET 曲线：CAM++ 与 MFCC 在同一批 SeniorTalk 试对上对比。"""
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io, speaker  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
OUT = os.path.join(BASE, "..", "02_实验结果", "声纹")


def load(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def trials(config, enroll_rows, test_rows):
    templates = os.path.join(BASE, "config", "roc_templates.json")
    if os.path.exists(templates):
        os.remove(templates)
    matcher = speaker.SpeakerMatcher(speaker.SpeakerTemplateStore(templates), config=config)
    for row in enroll_rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        matcher.enroll(row["profile_id"], samples, rate)
    rows = []
    for row in test_rows:
        samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
        stats = audio_io.voiced_stats(samples, rate)
        if stats["voiced_ms"] < matcher.config["min_voiced_ms"]:
            continue
        vector = matcher.backend.embed(samples, rate)
        for pid in matcher.store.profile_ids():
            centroid = matcher.store.centroid(pid)
            if centroid is None:
                continue
            rows.append({"model": config["model"], "similarity": float(speaker.cosine(vector, centroid)),
                         "label": 1 if pid == row.get("true_profile") else 0})
    return rows


def roc_curve(scores, labels):
    order = np.argsort(-scores)
    scores, labels = scores[order], labels[order]
    tp = np.cumsum(labels)
    fp = np.cumsum(1 - labels)
    tpr = tp / max(tp[-1], 1)
    fpr = fp / max(fp[-1], 1)
    return np.r_[0, fpr], np.r_[0, tpr]


def main():
    campp = json.load(open(os.path.join(BASE, "config", "speaker_campp.json"), encoding="utf-8"))
    mfcc = json.load(open(os.path.join(BASE, "config", "speaker.json"), encoding="utf-8"))
    mfcc["threshold"] = 0.95
    enroll = load(os.path.join(BASE, "manifests", "seniortalk_enroll.jsonl"))
    test = load(os.path.join(BASE, "manifests", "seniortalk_test_all.jsonl"))

    all_rows = trials(campp, enroll, test) + trials(mfcc, enroll, test)
    with open(os.path.join(OUT, "roc_trials.csv"), "w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["model", "similarity", "label"])
        writer.writeheader()
        writer.writerows(all_rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for model, color in (("campp", "#2f6fd0"), ("spectral", "#c77c0a")):
        rows = [r for r in all_rows if r["model"] == model]
        scores = np.array([r["similarity"] for r in rows])
        labels = np.array([r["label"] for r in rows])
        fpr, tpr = roc_curve(scores, labels)
        auc = float(np.trapz(tpr, fpr))
        axes[0].plot(fpr, tpr, color=color, linewidth=1.8,
                     label="%s（AUC %.3f）" % ("CAM++" if model == "campp" else "MFCC", auc))
        axes[1].plot(fpr, 1 - tpr, color=color, linewidth=1.8,
                     label="%s" % ("CAM++" if model == "campp" else "MFCC"))
    axes[0].plot([0, 1], [0, 1], "--", color="#999999", linewidth=0.8)
    axes[0].set_xlabel("误接受率 FAR"); axes[0].set_ylabel("正确接受率 TPR")
    axes[0].set_title("ROC（SeniorTalk，261 对试对）"); axes[0].legend(fontsize=8); axes[0].grid(alpha=0.3)
    axes[1].set_xlabel("误接受率 FAR"); axes[1].set_ylabel("错误拒绝率 FRR")
    axes[1].set_title("DET"); axes[1].legend(fontsize=8); axes[1].grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "图_声纹ROC_DET.png"), dpi=220, bbox_inches="tight")
    print("saved ROC/DET, trials", len(all_rows))


if __name__ == "__main__":
    main()
