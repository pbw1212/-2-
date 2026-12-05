# -*- coding: utf-8 -*-
"""生成第二阶段汇报用的实际数据图：架构、流程、对照、混淆矩阵、时间轴。"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Patch

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BASE)

from dmodule import audio_io, sound_events  # noqa: E402

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei"]
plt.rcParams["axes.unicode_minus"] = False
OUT = os.path.join(BASE, "..", "04_汇报材料", "图")
os.makedirs(OUT, exist_ok=True)
EDGE = "#7d8da3"


def box(ax, x, y, w, h, lines, fc="#eef3fa", dashed=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.10",
                                facecolor=fc, edgecolor=EDGE, linewidth=1.3,
                                linestyle="--" if dashed else "-"))
    for i, (text, size, color, bold) in enumerate(lines):
        ax.text(x + w / 2, y + h - 0.20 - i * 0.26, text, ha="center", va="top",
                fontsize=size, color=color, fontweight="bold" if bold else "normal")


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=12,
                                 linewidth=1.2, color=EDGE))


def architecture():
    fig, ax = plt.subplots(figsize=(11, 5.6))
    ax.set_xlim(0, 11); ax.set_ylim(0, 5.6); ax.axis("off")
    box(ax, 3.9, 4.35, 3.2, 0.75, [("A 模块：轮次音频", 12, "#1a1a1a", True),
                                   ("16 kHz 单声道 WAV", 9.5, "#444444", False)])
    box(ax, 0.5, 2.1, 4.6, 1.5, [("D1 声纹匹配", 12, "#1a1a1a", True),
                                  ("CAM++ ONNX · 192 维", 9.5, "#333333", False),
                                  ("模板均值 + 余弦 + 阈值", 9, "#555555", False)], "#e8f0fb")
    box(ax, 5.9, 2.1, 4.6, 1.5, [("D2 声音事件检测", 12, "#1a1a1a", True),
                                  ("YAMNet · 521 类", 9.5, "#333333", False),
                                  ("0.96 s 滑窗 + 合并 + 边界细化", 9, "#555555", False)], "#e8f0fb")
    box(ax, 3.0, 0.35, 5.0, 1.05, [("C 模块：候选核实", 12, "#1a1a1a", True),
                                    ("本人确认后用档案 / 确认咳嗽归属", 9, "#555555", False)], "#fdf3e7", dashed=True)
    arrow(ax, (5.5, 4.35), (5.5, 3.9))
    ax.plot([2.8, 8.2], [3.85, 3.85], color=EDGE, linewidth=1.2)
    arrow(ax, (2.8, 3.85), (2.8, 3.6)); arrow(ax, (8.2, 3.85), (8.2, 3.6))
    ax.plot([2.8, 2.8], [2.1, 1.7], color=EDGE, linewidth=1.2)
    ax.plot([8.2, 8.2], [2.1, 1.7], color=EDGE, linewidth=1.2)
    ax.plot([2.8, 8.2], [1.7, 1.7], color=EDGE, linewidth=1.2)
    arrow(ax, (5.5, 1.7), (5.5, 1.42))
    ax.text(0.5, 5.32, "D 模块双支路：声纹识别与声音事件检测", fontsize=13, color="#1a1a1a")
    ax.text(0.5, 0.08, "两支路独立推理，结果以事件交给 C，由 C 与患者确认后使用。", fontsize=8.5, color="#666666")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "图1_技术路线.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def speaker_flow():
    fig, ax = plt.subplots(figsize=(11, 3.2))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.2); ax.axis("off")
    steps = [
        ("16 kHz 音频", "25 ms / 10 ms 分帧"),
        ("Kaldi FBank", "80 维 · 去直流 + 预加重"),
        ("CAM++ ONNX", "192 维嵌入"),
        ("模板与余弦", "每人 3 条均值 · 阈值 0.61"),
        ("五种状态", "命中 / 低于阈值 / 太短 / 无模板 / 错误"),
    ]
    for i, (title, sub) in enumerate(steps):
        x = 0.2 + i * 2.16
        box(ax, x, 1.15, 1.95, 1.05, [(title, 10.5, "#1a1a1a", True), (sub, 7.8, "#555555", False)])
        if i < len(steps) - 1:
            arrow(ax, (x + 1.95, 1.67), (x + 2.14, 1.67))
    ax.text(0.2, 2.7, "声纹支路：从波形到档案候选", fontsize=12, color="#1a1a1a")
    ax.text(0.2, 0.55, "实时约束：单条有声 ≥ 1.2 s 才打分；不足判 too_short，交回对话请患者再说一次。",
            fontsize=8.2, color="#666666")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "图2_声纹流程.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def speaker_compare():
    campp = json.load(open(os.path.join(BASE, "..", "02_实验结果", "声纹",
                                        "seniortalk_campp_calibrated.json"), encoding="utf-8"))
    mfcc = json.load(open(os.path.join(BASE, "..", "02_实验结果", "声纹",
                                       "seniortalk_spectral_calibrated.json"), encoding="utf-8"))
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6))
    labels = ["CAM++", "MFCC"]
    colors = ["#2f6fd0", "#c77c0a"]
    axes[0].bar(labels, [campp["eer"] * 100, mfcc["eer"] * 100], color=colors, width=0.55)
    axes[0].set_ylabel("EER（%）"); axes[0].set_title("等错误率（越低越好）")
    for i, v in enumerate([campp["eer"] * 100, mfcc["eer"] * 100]):
        axes[0].text(i, v + 0.3, "%.1f%%" % v, ha="center", fontsize=10)
    axes[0].set_ylim(0, max(campp["eer"] * 100, mfcc["eer"] * 100) * 1.6 + 1)
    axes[1].bar(labels, [campp["false_accept"], mfcc["false_accept"]], color=colors, width=0.55)
    axes[1].set_ylabel("陌生人误接受（条）"); axes[1].set_title("35 条测试中的误接受")
    for i, v in enumerate([campp["false_accept"], mfcc["false_accept"]]):
        axes[1].text(i, v + 0.1, str(v), ha="center", fontsize=10)
    axes[1].set_ylim(0, max(campp["false_accept"], mfcc["false_accept"]) * 1.5 + 1)
    for ax in axes:
        ax.grid(axis="y", linestyle=":", alpha=0.4)
        ax.spines[["top", "right"]].set_visible(False)
    fig.suptitle("SeniorTalk 真实老年语音：CAM++ 与 MFCC 同输入对照", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "图3_声纹对照.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def event_flow():
    fig, ax = plt.subplots(figsize=(11, 3.4))
    ax.set_xlim(0, 11); ax.set_ylim(0, 3.4); ax.axis("off")
    steps = [
        ("16 kHz 音频", "整轮 PCM"),
        ("0.96 s 窗口", "步长 0.48 s"),
        ("YAMNet TFLite", "521 类 AudioSet"),
        ("取 42 / 43 类", "Cough / Throat clearing"),
        ("合并与细化", "相邻窗口合并 · 10 ms 帧收紧"),
    ]
    for i, (title, sub) in enumerate(steps):
        x = 0.2 + i * 2.16
        box(ax, x, 1.2, 1.95, 1.05, [(title, 10.2, "#1a1a1a", True), (sub, 7.6, "#555555", False)], fc="#eef7f0")
        if i < len(steps) - 1:
            arrow(ax, (x + 1.95, 1.72), (x + 2.14, 1.72))
    ax.text(0.2, 2.85, "声音事件支路：从整轮音频到事件时间窗", fontsize=12, color="#1a1a1a")
    ax.text(0.2, 0.55, "输出 label / start_audio_ms / end_audio_ms / score，不判断归属，由 C 追问患者确认。",
            fontsize=8.2, color="#666666")
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "图4_事件流程.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def event_compare():
    data = json.load(open(os.path.join(BASE, "..", "02_实验结果", "声音事件", "real",
                                       "real_events_metrics.json"), encoding="utf-8"))
    methods = [("heuristic", "规则基线"), ("yamnet_fixed", "YAMNet 0.5"), ("yamnet_calibrated", "YAMNet 校准")]
    x = np.arange(3)
    width = 0.35
    fig, ax = plt.subplots(figsize=(8.6, 3.8))
    cough = [data[m]["cough"]["f1"] for m, _ in methods]
    throat = [data[m]["throat_clear"]["f1"] for m, _ in methods]
    ax.bar(x - width / 2, cough, width, label="咳嗽 F1", color="#2f6fd0")
    ax.bar(x + width / 2, throat, width, label="清嗓 F1", color="#c77c0a")
    for i, v in enumerate(cough):
        ax.text(i - width / 2, v + 0.015, "%.3f" % v, ha="center", fontsize=9)
    for i, v in enumerate(throat):
        ax.text(i + width / 2, v + 0.015, "%.3f" % v, ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([label for _, label in methods])
    ax.set_ylabel("F1"); ax.set_ylim(0, 0.9); ax.set_title("VocalSound 真实片段：三种方法同输入对照")
    ax.legend(frameon=False); ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "图5_事件对照.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def confusion():
    data = json.load(open(os.path.join(BASE, "..", "02_实验结果", "声音事件", "real",
                                       "confusion_events.json"), encoding="utf-8"))
    matrix = data["yamnet_calibrated"]["matrix"]
    labels = ["cough", "throat_clear", "other", "speech"]
    pred = ["cough", "throat_clear", "background"]
    values = np.array([[matrix[t][p] for p in pred] for t in labels])
    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    im = ax.imshow(values, cmap="Blues")
    ax.set_xticks(range(3)); ax.set_xticklabels(pred, fontsize=9)
    ax.set_yticks(range(4)); ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("预测"); ax.set_ylabel("真实")
    for i in range(4):
        for j in range(3):
            ax.text(j, i, str(values[i, j]), ha="center", va="center",
                    color="white" if values[i, j] > values.max() * 0.6 else "#1a1a1a", fontsize=10)
    ax.set_title("YAMNet 校准阈值：混淆矩阵（232 条）", fontsize=11)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "图6_混淆矩阵.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def timeline():
    rows = [json.loads(line) for line in open(os.path.join(BASE, "manifests", "events_real_timeline.jsonl"),
                                              encoding="utf-8")]
    row = [r for r in rows if r["tag"] == "real_cont_03"][0]
    if not os.path.exists(os.path.join(BASE, row["path"])):
        print("跳过时间轴图：第三方数据音频未随仓库提供")
        return
    samples, rate = audio_io.load_16k(os.path.join(BASE, row["path"]))
    scorer = sound_events.YamnetScorer(os.path.join(BASE, "models", "yamnet.tflite"), 42, 43)
    scores = scorer.score(samples, rate)
    hop, win = 0.48, 0.96
    detections = {}
    for idx, kind, threshold in ((0, "cough", 0.91), (1, "throat_clear", 0.33)):
        merged = []
        for k in range(scores.shape[0]):
            if scores[k, idx] >= threshold:
                start_ms, end_ms = k * hop * 1000, k * hop * 1000 + win * 1000
                if merged and start_ms <= merged[-1]["end_ms"] + 200:
                    merged[-1]["end_ms"] = max(merged[-1]["end_ms"], end_ms)
                else:
                    merged.append({"start_ms": start_ms, "end_ms": end_ms})
        detections[kind] = merged

    fig, ax = plt.subplots(figsize=(10, 3.4))
    duration = row["duration_ms"] / 1000.0
    ax.set_xlim(0, duration + 0.5); ax.set_ylim(0, 2.8); ax.axis("off")
    for ann in row["annotations"]:
        start, end = ann["start_ms"] / 1000.0, ann["end_ms"] / 1000.0
        color = "#2f6fd0" if ann["type"] == "cough" else "#c77c0a"
        ax.add_patch(plt.Rectangle((start, 1.85), max(end - start, 0.12), 0.26, color=color))
        label = "真实 " + ("咳嗽" if ann["type"] == "cough" else "清嗓")
        ax.text(start + (end - start) / 2, 2.18, label, ha="center", fontsize=8)
        matched = [e for e in detections[ann["type"]] if e["start_ms"] <= ann["end_ms"] and e["end_ms"] >= ann["start_ms"]]
        if matched:
            event = matched[0]
            ax.add_patch(plt.Rectangle((event["start_ms"] / 1000.0, 1.25),
                                       max((event["end_ms"] - event["start_ms"]) / 1000.0, 0.12), 0.26,
                                       color="#9dc0ef" if ann["type"] == "cough" else "#e8b877"))
            ax.text((event["start_ms"] + event["end_ms"]) / 2000.0, 1.05,
                    "起点 %+d ms / 终点 %+d ms" % (event["start_ms"] - ann["start_ms"],
                                                 event["end_ms"] - ann["end_ms"]),
                    ha="center", fontsize=7.5, color="#555555")
    ax.text(0.1, 2.22, "真实标注", fontsize=9)
    ax.text(0.1, 1.32, "YAMNet 检出", fontsize=9)
    ax.plot([0, duration], [0.9, 0.9], color="#8a97a8", linewidth=1)
    for t in range(0, int(duration) + 1):
        ax.plot([t, t], [0.85, 0.95], color="#8a97a8", linewidth=1)
        ax.text(t, 0.66, "%ds" % t, ha="center", fontsize=8)
    ax.set_title("连续录音事件时间窗（真实片段拼接，cont_03）", fontsize=11)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "图7_事件时间轴.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def boundary():
    data = json.load(open(os.path.join(BASE, "..", "02_实验结果", "声音事件", "real",
                                       "real_timeline_metrics.json"), encoding="utf-8"))
    by = {item["backend"]: item for item in data}
    fig, ax = plt.subplots(figsize=(7.6, 3.4))
    methods = [("heuristic", "规则基线（帧级细化）"), ("yamnet", "YAMNet（窗口级）")]
    x = np.arange(2); width = 0.34
    starts = [abs(by[m]["start_error_mean_ms"]) for m, _ in methods]
    ends = [abs(by[m]["end_error_mean_ms"]) for m, _ in methods]
    ax.bar(x - width / 2, starts, width, label="起点绝对误差", color="#2f6fd0")
    ax.bar(x + width / 2, ends, width, label="终点绝对误差", color="#c77c0a")
    for i, v in enumerate(starts):
        ax.text(i - width / 2, v + 8, "%d ms" % v, ha="center", fontsize=9)
    for i, v in enumerate(ends):
        ax.text(i + width / 2, v + 8, "%d ms" % v, ha="center", fontsize=9)
    ax.set_xticks(x); ax.set_xticklabels([label for _, label in methods], fontsize=9)
    ax.set_ylabel("边界误差（ms）"); ax.set_title("真实拼接录音（6 条均值）：窗口级 vs 帧级边界")
    ax.legend(frameon=False, fontsize=8); ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(OUT, "图8_边界误差.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    architecture(); speaker_flow(); speaker_compare(); event_flow()
    event_compare(); confusion(); timeline(); boundary()
    print("figures ->", OUT)
