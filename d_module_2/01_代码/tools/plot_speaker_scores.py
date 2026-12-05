# -*- coding: utf-8 -*-
"""按 speaker_cases.csv 重绘声纹相似度分布，换真实数据后可直接复用。

    python tools/plot_speaker_scores.py --csv ../02_实验结果/声纹/speaker_cases.csv \
        --out ../02_实验结果/声纹/图_声纹相似度分布.png
"""
from __future__ import annotations

import argparse
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="../02_实验结果/声纹/speaker_cases.csv")
    parser.add_argument("--out", default="../02_实验结果/声纹/图_声纹相似度分布.png")
    parser.add_argument("--threshold", type=float, default=0.90)
    parser.add_argument("--title", default="声纹相似度分布")
    args = parser.parse_args()

    rows = [r for r in csv.DictReader(open(args.csv, encoding="utf-8-sig"))
            if r["similarity"] not in ("", "None")]
    if not rows:
        raise SystemExit("CSV 里没有可绘制的相似度")
    rows.sort(key=lambda r: float(r["similarity"]))
    labels = ["%s（%s）" % (r["tag"], "已登记" if r["truth"] else "未登记") for r in rows]
    scores = [float(r["similarity"]) for r in rows]
    colors = ["#4a7fb5" if r["status"] == "matched" else "#d99a4a" for r in rows]

    fig, ax = plt.subplots(figsize=(9.2, 4.8))
    bars = ax.barh(labels, scores, color=colors, height=0.62, edgecolor="white")
    ax.axvline(args.threshold, color="#c0392b", linestyle="--", linewidth=1.3)
    ax.text(args.threshold + 0.002, len(rows) - 0.35,
            "阈值 %.2f" % args.threshold, color="#c0392b", fontsize=10, va="top")
    for bar, score in zip(bars, scores):
        ax.text(score + 0.004, bar.get_y() + bar.get_height() / 2,
                "%.3f" % score, va="center", fontsize=9)
    low = min(scores + [args.threshold]) - 0.05
    ax.set_xlim(low, 1.02)
    ax.set_xlabel("与最佳模板的余弦相似度")
    ax.set_title(args.title, fontsize=12)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    ax.legend(handles=[Patch(color="#4a7fb5", label="已登记，命中"),
                       Patch(color="#d99a4a", label="未登记，低于阈值")],
              loc="lower right", fontsize=9, frameon=False)
    skipped = "；其余样本判 too_short，未计分" if len(rows) < 10 else ""
    fig.text(0.01, 0.01, "数据来源：%s%s" % (args.csv, skipped),
             fontsize=8, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(args.out, dpi=220, bbox_inches="tight")
    print("已生成：%s" % args.out)


if __name__ == "__main__":
    main()
