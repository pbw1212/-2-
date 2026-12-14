"""Generate Stage 2 publication-ready figures aligned with the team presentation visual system."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from e_module.config import OUTPUTS_DIR

FIGURES_DIR = OUTPUTS_DIR / "figures"

# Palette matching 第二组.pptx medical-blue visual system
C_NAVY = "#00467A"
C_BLUE = "#005DA2"
C_SKY = "#4B93D1"
C_LIGHT_BLUE = "#EAF2F9"
C_GOLD = "#E8A33D"
C_GOLD_DARK = "#9A5B00"
C_GREEN = "#1F7A5C"
C_RED = "#C94A4A"
C_SLATE = "#5A6378"
C_INK = "#1A2433"
C_GRID = "#DCE8F4"


def _configure_fonts() -> None:
    preferred = ["Microsoft YaHei", "Hiragino Sans GB", "Heiti TC", "Arial Unicode MS", "PingFang SC"]
    available = {f.name for f in font_manager.fontManager.ttflist}
    chosen = [name for name in preferred if name in available]
    if not chosen:
        chosen = ["sans-serif"]
    plt.rcParams["font.sans-serif"] = chosen + ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["axes.edgecolor"] = "#B8CCE0"
    plt.rcParams["axes.linewidth"] = 0.9


def _clean_ax(ax: plt.Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", color=C_GRID, linestyle="--", linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)


def plot_fig1_backend_rtf_latency(pi_data: Dict[str, Any], out_path: Path) -> None:
    backends = ["tacotron2", "matcha_vocos", "vits_aishell3"]
    b_labels = ["Tacotron2 (53 MB)", "Matcha+Vocos (124 MB)", "VITS-AISHELL3 (29 MB)"]
    b_colors = [C_SLATE, C_BLUE, C_SKY]
    ds_keys = ["short_followup", "multi_field_confirm", "long_faq", "aishell3_public"]
    ds_labels = ["短补问\n(N=6)", "多字段确认\n(N=8)", "长问答\n(N=5)", "AISHELL-3\n(N=10)"]

    x = np.arange(len(ds_keys))
    w = 0.25

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 4.9), dpi=300)
    fig.patch.set_facecolor("white")

    for i, (b, lbl, col) in enumerate(zip(backends, b_labels, b_colors)):
        rtfs = [pi_data["backends"][b]["datasets"][dk]["rtf_p50"] for dk in ds_keys]
        p50s = [pi_data["backends"][b]["datasets"][dk]["total_ms_p50"] / 1000.0 for dk in ds_keys]
        bars1 = ax1.bar(x + (i - 1) * w, rtfs, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        bars2 = ax2.bar(x + (i - 1) * w, p50s, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars1, rtfs):
            ax1.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=8.5, color=C_INK)
        for bar, v in zip(bars2, p50s):
            ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.18, f"{v:.2f}s", ha="center", va="bottom", fontsize=8.5, color=C_INK)

    ax1.axhline(1.0, color=C_GOLD, linestyle="--", linewidth=1.6, label="实时边界 RTF = 1.0")
    ax1.set_xticks(x)
    ax1.set_xticklabels(ds_labels, fontsize=9.5, color=C_INK)
    ax1.set_ylabel("实时率 RTF（合成耗时 / 音频时长）", fontsize=10, color=C_INK)
    ax1.set_ylim(0, 1.48)
    ax1.set_title("合成实时率对比（越低越快）", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    _clean_ax(ax1)

    ax2.set_xticks(x)
    ax2.set_xticklabels(ds_labels, fontsize=9.5, color=C_INK)
    ax2.set_ylabel("整句合成耗时 P50（秒）", fontsize=10, color=C_INK)
    ax2.set_ylim(0, 12.2)
    ax2.set_title("四类文本合成耗时 P50 对比", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    _clean_ax(ax2)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=4,
               fontsize=9.0, frameon=True, facecolor="white", edgecolor=C_GRID)
    fig.suptitle("树莓派 4B (aarch64 · 4 线程 · 关缓存) 三套离线后端实测对比", fontsize=13.5, fontweight="bold", color=C_NAVY, y=0.985)
    fig.tight_layout(rect=[0, 0, 1, 0.85])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig2_pipelined_underrun(pi_data: Dict[str, Any], out_path: Path) -> None:
    backends = ["tacotron2", "matcha_vocos", "vits_aishell3"]
    b_names = ["Tacotron2\n(RTF≈1.14)", "Matcha+Vocos\n(RTF≈0.47)", "VITS-AISHELL3\n(RTF≈0.29)"]
    whole_p50 = [pi_data["backends"][b]["whole_vs_pipelined"]["whole_first_ready_ms_p50"] / 1000.0 for b in backends]
    pipe_p50 = [pi_data["backends"][b]["whole_vs_pipelined"]["pipelined_first_ready_ms_p50"] / 1000.0 for b in backends]
    extra_gap = [pi_data["backends"][b]["whole_vs_pipelined"]["mean_extra_wait_gap_ms"] for b in backends]
    underruns = [pi_data["backends"][b]["whole_vs_pipelined"]["total_underrun_count"] for b in backends]

    x = np.arange(len(backends))
    w = 0.32
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=300)
    fig.patch.set_facecolor("white")

    b1 = ax1.bar(x - w / 2, whole_p50, width=w, color="#9EB8D1", label="整句合成后播 P50")
    b2 = ax1.bar(x + w / 2, pipe_p50, width=w, color=C_BLUE, label="分段首段先播 P50")
    for idx, (bar1, bar2, wv, pv) in enumerate(zip(b1, b2, whole_p50, pipe_p50)):
        drop = (1.0 - pv / wv) * 100.0
        ax1.text(bar1.get_x() + bar1.get_width() / 2, wv + 0.18, f"{wv:.2f}s", ha="center", va="bottom", fontsize=9, color=C_INK)
        ax1.text(bar2.get_x() + bar2.get_width() / 2, pv + 0.18, f"{pv:.2f}s\n(-{drop:.1f}%)", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color=C_BLUE)

    ax1.set_xticks(x)
    ax1.set_xticklabels(b_names, fontsize=9.5, color=C_INK)
    ax1.set_ylabel("首播就绪耗时 P50（秒）", fontsize=10, color=C_INK)
    ax1.set_ylim(0, 9.6)
    ax1.set_title("整句 vs 分段首播就绪时间（N=13）", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    _clean_ax(ax1)
    ax1.legend(loc="upper right", fontsize=9, frameon=True, facecolor="white", edgecolor=C_GRID)

    bar_cols = [C_RED if u > 0 else C_GREEN for u in underruns]
    b3 = ax2.bar(x, extra_gap, width=0.45, color=bar_cols)
    for bar, gap, u in zip(b3, extra_gap, underruns):
        txt = f"{gap:.1f} ms\n({u} 次欠载)" if u > 0 else "0.0 ms\n(0 次欠载)"
        col = C_RED if u > 0 else C_GREEN
        ax2.text(bar.get_x() + bar.get_width() / 2, gap + 22, txt, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=col)

    ax2.set_xticks(x)
    ax2.set_xticklabels(b_names, fontsize=9.5, color=C_INK)
    ax2.set_ylabel("额外等待空档均值（毫秒）", fontsize=10, color=C_INK)
    ax2.set_ylim(0, 880)
    ax2.set_title("分段播报连续性与欠载次数对比", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    _clean_ax(ax2)

    fig.suptitle("树莓派 4B 分段流水线加速收益与实时性边界（RTF < 1 为零卡顿前提）", fontsize=13.5, fontweight="bold", color=C_NAVY, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig3_clear_speech_styles(pi_data: Dict[str, Any], out_path: Path) -> None:
    styles = ["default", "slow_uniform", "field_protected"]
    s_labels = ["默认播报", "整句放慢", "关键字段保护"]
    st_map = pi_data["backends"]["matcha_vocos"]["speaking_styles"]

    clarity = [st_map[s]["mean_clarity_band_db"] for s in styles]
    clean_rec = [st_map[s]["zipformer_proxy_clean_field_recall"] * 100.0 for s in styles]
    noisy_rec = [st_map[s]["zipformer_proxy_elderly_noise_field_recall"] * 100.0 for s in styles]

    x = np.arange(len(styles))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.8, 4.6), dpi=300)
    fig.patch.set_facecolor("white")

    cols1 = [C_SLATE, C_SKY, C_BLUE]
    base_db = -13.5
    heights1 = [val - base_db for val in clarity]
    bars1 = ax1.bar(x, heights1, bottom=base_db, width=0.45, color=cols1)
    for bar, val in zip(bars1, clarity):
        ax1.text(bar.get_x() + bar.get_width() / 2, val + 0.22, f"{val:.2f} dB", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=C_INK)
    gain = clarity[2] - clarity[0]
    ax1.annotate(
        f"相对默认提升 +{gain:.2f} dB",
        xy=(1.88, clarity[2] + 0.72),
        xytext=(0.75, -5.45),
        arrowprops=dict(arrowstyle="->", color=C_GOLD_DARK, lw=1.7, connectionstyle="arc3,rad=-0.15"),
        fontsize=9.8,
        fontweight="bold",
        color=C_GOLD_DARK,
        ha="center",
    )
    ax1.set_xticks(x)
    ax1.set_xticklabels(s_labels, fontsize=10, color=C_INK)
    ax1.set_ylabel("1.5–4 kHz 清晰频段能量比（dB）", fontsize=10, color=C_INK)
    ax1.set_ylim(base_db, -4.5)
    ax1.set_title("辅音清晰频段能量比（越高越突出）", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    _clean_ax(ax1)

    w = 0.32
    b_clean = ax2.bar(x - w / 2, clean_rec, width=w, color=C_SKY, label="安静环境")
    b_noisy = ax2.bar(x + w / 2, noisy_rec, width=w, color=C_BLUE, label="14 dB 模拟门诊噪声")
    for bar, val in zip(b_clean, clean_rec):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, color=C_INK)
    for bar, val in zip(b_noisy, noisy_rec):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 1.0, f"{val:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold", color=C_NAVY)

    ax2.set_xticks(x)
    ax2.set_xticklabels(s_labels, fontsize=10, color=C_INK)
    ax2.set_ylabel("Zipformer 字段召回代理（%）", fontsize=10, color=C_INK)
    ax2.set_ylim(55, 96)
    ax2.set_title("关键字段识别召回代理（非真人听测）", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    _clean_ax(ax2)
    ax2.legend(loc="upper left", fontsize=8.8, frameon=True, facecolor="white", edgecolor=C_GRID)

    fig.suptitle("树莓派 4B · Matcha+Vocos 三种适老播报策略客观对照（N=8 多字段确认句）", fontsize=13.2, fontweight="bold", color=C_NAVY, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig4_ablation_equal_duration(ab_data: Dict[str, Any], out_path: Path) -> None:
    ab = ab_data["ablation"]
    ed = ab_data["equal_duration"]["comparison"]

    order = [
        "default",
        "slow_uniform",
        "only_local_slow",
        "only_semantic_pause",
        "only_clarity_eq",
        "full_minus_eq",
        "full_minus_pause",
        "full_minus_local_slow",
        "field_protected_full",
    ]
    y_pos = np.arange(len(order))
    labels = [f"{ab[k]['label']} ({ab[k]['mean_duration_s']:.2f}s)" for k in order]
    rec14 = [ab[k]["zipformer_proxy_recall"]["noise_14db"] * 100.0 for k in order]
    clar = [ab[k]["mean_clarity_band_db"] for k in order]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), dpi=300)
    fig.patch.set_facecolor("white")

    cols = [C_GOLD if k == "field_protected_full" else (C_SLATE if k == "default" else C_BLUE) for k in order]
    bars = ax1.barh(y_pos, rec14, height=0.58, color=cols)
    for bar, r_val, c_val in zip(bars, rec14, clar):
        ax1.text(r_val + 0.8, bar.get_y() + bar.get_height() / 2, f"{r_val:.1f}% | {c_val:.1f} dB", va="center", ha="left", fontsize=8.3, color=C_INK)
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(labels, fontsize=8.8, color=C_INK)
    ax1.invert_yaxis()
    ax1.set_xlim(55, 108)
    ax1.set_xlabel("14 dB 门诊噪声 Zipformer 字段召回代理（%）与清晰频段比", fontsize=9.5, color=C_INK)
    ax1.set_title("组件递增与去一消融对照", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.8, alpha=0.85)
    ax1.set_axisbelow(True)

    ch_keys = ["clean", "noise_18db", "noise_14db", "noise_10db"]
    ch_labels = ["干净信道", "18 dB 噪声", "14 dB 噪声", "10 dB 强噪声"]
    cx = np.arange(len(ch_keys))
    line_specs = [
        ("default", C_SLATE, "--", "o"),
        ("slow_uniform", C_SKY, ":", "s"),
        ("slow_uniform_matched", C_GOLD, "-", "^"),
        ("full_minus_eq", C_GREEN, "-.", "D"),
        ("field_protected_full", C_BLUE, "-", "o"),
    ]
    for k, col, ls, mk in line_specs:
        info = ed[k]
        ys = [info["zipformer_proxy_recall"][ck] * 100.0 for ck in ch_keys]
        lbl = f"{info['label']} ({info['mean_duration_s']:.2f}s)"
        lw = 2.5 if k in ("field_protected_full", "slow_uniform_matched") else 1.5
        ax2.plot(cx, ys, color=col, linestyle=ls, marker=mk, linewidth=lw, markersize=6, label=lbl)
        if k == "field_protected_full":
            for xi, yi in zip(cx, ys):
                ax2.text(xi, yi + 1.5, f"{yi:.1f}%", ha="center", va="bottom", fontsize=8.3, color=col, fontweight="bold",
                         bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82))
        elif k == "slow_uniform_matched":
            for xi, yi in zip(cx, ys):
                if xi in (0, 1):
                    ax2.text(xi, yi - 1.6, f"{yi:.1f}%", ha="center", va="top", fontsize=8.2, color=C_GOLD_DARK, fontweight="bold",
                             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82))
                elif xi == 2:
                    ax2.text(xi, yi + 1.3, f"{yi:.1f}%", ha="center", va="bottom", fontsize=8.2, color=C_GOLD_DARK, fontweight="bold",
                             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82))
                else:
                    ax2.text(xi + 0.08, yi, f"{yi:.1f}%", ha="left", va="center", fontsize=8.2, color=C_GOLD_DARK, fontweight="bold",
                             bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.82))
        elif k == "default":
            ax2.text(cx[-1], ys[-1] - 1.6, f"{ys[-1]:.1f}%", ha="center", va="top", fontsize=8.0, color=col)

    ax2.set_xticks(cx)
    ax2.set_xticklabels(ch_labels, fontsize=9.5, color=C_INK)
    ax2.set_ylabel("Zipformer 字段召回代理（%）", fontsize=10, color=C_INK)
    ax2.set_xlim(-0.25, 3.48)
    ax2.set_ylim(46, 97)
    ax2.set_title(f"等时长受控多噪声对照（|ΔT|={ab_data['equal_duration']['mean_abs_duration_diff_s']:.3f}s）", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    _clean_ax(ax2)
    ax2.legend(loc="lower left", fontsize=8.1, frameon=True, facecolor="white", edgecolor=C_GRID)

    fig.suptitle("Mac (arm64) 本地受控实验：Matcha+Vocos 消融分析与等时长对比（客观代理）", fontsize=13.2, fontweight="bold", color=C_NAVY, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig5_physical_e2e_latency(e2e_data: Dict[str, Any], out_path: Path) -> None:
    turns = e2e_data["turns"]
    y_labels = [f"第 {t['turn_id']} 轮\n「{t['stimulus_text']}」" for t in turns]
    a_s = [t["vad_and_asr_ms"] / 1000.0 for t in turns]
    c_s = [t["c_nlu_dialog_ms"] / 1000.0 for t in turns]
    e_s = [t["ttfa_ms"] / 1000.0 for t in turns]
    air_s = [t["alsa_to_air_ms"] / 1000.0 for t in turns]
    tot_s = [t["speech_end_to_speaker_onset_ms"] / 1000.0 for t in turns]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.6), dpi=300)
    fig.patch.set_facecolor("white")

    y = np.arange(len(turns))
    a_arr, c_arr, e_arr, air_arr = map(np.array, (a_s, c_s, e_s, air_s))
    ax1.barh(y, a_arr, height=0.46, color=C_SKY, label="A 判停与识别")
    ax1.barh(y, c_arr, left=a_arr, height=0.46, color=C_GREEN, label="C 对话决策 (1–9 ms)")
    ax1.barh(y, e_arr, left=a_arr + c_arr, height=0.46, color=C_BLUE, label="E 首段合成就绪 (TTFA)")
    ax1.barh(y, air_arr, left=a_arr + c_arr + e_arr, height=0.46, color=C_GOLD, label="声卡调度与空气起声")

    for yi, tv in zip(y, tot_s):
        ax1.text(tv + 0.08, yi, f"{tv:.2f} s", va="center", ha="left", fontsize=9.8, fontweight="bold", color=C_NAVY)

    mean_tot = e2e_data["summary_metrics_ms"]["mean_speech_end_to_speaker_onset_ms"] / 1000.0
    ax1.axvline(mean_tot, color=C_RED, linestyle="--", linewidth=1.4, label=f"三轮均值 {mean_tot:.2f} s")
    ax1.set_yticks(y)
    ax1.set_yticklabels(y_labels, fontsize=9.5, color=C_INK)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 6.2)
    ax1.set_xlabel("用户语音结束至扬声器物理起声耗时（秒）", fontsize=10, color=C_INK)
    ax1.set_title("逐轮真实声学端到端时延拆解", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.8, alpha=0.85)
    ax1.set_axisbelow(True)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.22), ncol=3, fontsize=8.0, frameon=True, facecolor="white", edgecolor=C_GRID)

    mean_a = float(np.mean(a_arr))
    mean_e = float(np.mean(e_arr))
    mean_air = float(np.mean(air_arr))
    mean_c = float(np.mean(c_arr))
    mean_sum = mean_a + mean_c + mean_e + mean_air
    comp_labels = ["A · 判停与语音识别", "E · 首段合成就绪", "声卡与空气出声", "C · 对话决策"]
    comp_vals = [mean_a, mean_e, mean_air, mean_c]
    comp_cols = [C_SKY, C_BLUE, C_GOLD, C_GREEN]
    cy = np.arange(len(comp_labels))
    bars2 = ax2.barh(cy, comp_vals, height=0.48, color=comp_cols)
    for bar, val in zip(bars2, comp_vals):
        pct = val / mean_sum * 100.0
        txt = f"{val*1000:.1f} ms ({pct:.1f}%)" if val < 0.05 else f"{val:.2f} s ({pct:.1f}%)"
        ax2.text(val + 0.07, bar.get_y() + bar.get_height() / 2, txt, va="center", ha="left", fontsize=9.3, fontweight="bold", color=C_INK)
    ax2.set_yticks(cy)
    ax2.set_yticklabels(comp_labels, fontsize=9.5, color=C_INK)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 4.4)
    ax2.set_xlabel("三轮均值耗时（秒）", fontsize=10, color=C_INK)
    ax2.set_title("整机延迟瓶颈分布（0 次欠载 / 0 自录）", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=10)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.8, alpha=0.85)
    ax2.set_axisbelow(True)

    fig.suptitle("树莓派 4B · A-C-E 物理声学闭环时延与瓶颈定位（ReSpeaker + 3.5 mm 外放）", fontsize=13.2, fontweight="bold", color=C_NAVY, y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig6_gating_retry_sequence(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(5.0, 9.65, "T03 早到上下文暂存与失败重试门控时序", ha="center", va="center", fontsize=13, fontweight="bold", color=C_NAVY)

    actors = [(1.3, "A\n收音识别"), (4.0, "E\n播报门控"), (6.6, "ALSA\n扬声器"), (8.8, "C\n对话管理")]
    for x, name in actors:
        box = FancyBboxPatch((x - 0.85, 8.55), 1.7, 0.72, boxstyle="round,pad=0.06,rounding_size=0.12", fc=C_NAVY, ec="none")
        ax.add_patch(box)
        ax.text(x, 8.91, name, ha="center", va="center", color="white", fontsize=9.5, fontweight="bold")
        ax.plot([x, x], [0.55, 8.52], color="#B8CCE0", linestyle="--", linewidth=1.2, zorder=1)

    def msg(x1: float, x2: float, y: float, label: str, col: str = C_BLUE, ls: str = "-") -> None:
        arr = FancyArrowPatch((x1, y), (x2, y), arrowstyle="-|>", mutation_scale=13, color=col, linewidth=1.7, linestyle=ls, zorder=3)
        ax.add_patch(arr)
        ax.text((x1 + x2) / 2, y + 0.16, label, ha="center", va="bottom", fontsize=8.7, fontweight="bold", color=col,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9))

    def note(x: float, y: float, w: float, h: float, text: str, fc: str, ec: str, tc: str) -> None:
        box = FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.05,rounding_size=0.1", fc=fc, ec=ec, linewidth=1.2, zorder=4)
        ax.add_patch(box)
        ax.text(x, y, text, ha="center", va="center", fontsize=8.4, fontweight="bold", color=tc, zorder=5)

    msg(8.8, 4.0, 7.95, "1. 第 1 轮播报请求（立即锁麦）", C_BLUE)
    msg(4.0, 6.6, 7.15, "2. 合成首段并尝试外放", C_BLUE)
    msg(6.6, 4.0, 6.35, "3. 播放失败（设备报错）", C_RED, "--")
    msg(8.8, 4.0, 5.50, "4. 第 2 轮上下文提前到达", C_GOLD_DARK)
    note(4.0, 4.65, 3.3, 0.56, "暂存第 2 轮上下文 · 保持闭麦不放行", "#FFF5E4", C_GOLD, C_GOLD_DARK)
    msg(8.8, 4.0, 3.80, "5. 同轮新编号发起重试", C_BLUE)
    msg(4.0, 6.6, 3.00, "6. 重试外放（1.06 s 首音出声）", C_GREEN)
    msg(4.0, 8.8, 2.15, "7. 回传第 1 轮播报成功回执", C_GREEN)
    msg(4.0, 1.3, 1.35, "8. 清残留缓冲 · 单次开麦进入第 2 轮", C_NAVY)
    note(5.0, 0.72, 8.6, 0.44, "同步防护：迟到旧轮丢弃 · 重复请求复用回执 · 三后端 21/21 用例全通过", C_LIGHT_BLUE, C_SKY, C_NAVY)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_fig7_system_arch_v2(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.6, 5.2), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(5.0, 9.55, "第二阶段更新：五模块协作与听说门控总装架构", ha="center", va="center", fontsize=13, fontweight="bold", color=C_NAVY)

    def card(cx: float, cy: float, w: float, h: float, title: str, body: str, fc: str, ec: str, tc: str = C_INK, hc: str = C_NAVY) -> None:
        box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.06,rounding_size=0.14", fc=fc, ec=ec, linewidth=1.5, zorder=2)
        ax.add_patch(box)
        ax.text(cx, cy + h * 0.24, title, ha="center", va="center", fontsize=10, fontweight="bold", color=hc, zorder=3)
        ax.text(cx, cy - h * 0.14, body, ha="center", va="center", fontsize=8.4, color=tc, zorder=3, linespacing=1.35)

    def arrow(x1: float, y1: float, x2: float, y2: float, lbl: str = "", col: str = C_BLUE, rad: float = 0.0, ls: str = "-", lbl_offset=(0.0, 0.25)) -> None:
        arr = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                              arrowstyle="-|>", mutation_scale=13, color=col, linewidth=1.7, linestyle=ls, zorder=4)
        ax.add_patch(arr)
        if lbl:
            mx = (x1 + x2) / 2 + lbl_offset[0]
            my = (y1 + y2) / 2 + lbl_offset[1]
            ax.text(mx, my, lbl, ha="center", va="center", fontsize=8.1, fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.94), zorder=5)

    # Top row main pipeline: A -> C -> E
    card(1.45, 6.45, 2.35, 2.0, "A · 采集、识别与判停", "阵列收音与离线唤醒\nZipformer 流式转写\n按题型动态判停交付", C_LIGHT_BLUE, C_SKY)
    card(4.95, 6.45, 2.50, 2.0, "C · 问答、预诊与档案", "离线流程 FAQ 与多轮登记\n维护可改口确认草稿\n决定话术与字段保护标记", C_LIGHT_BLUE, C_SKY)
    card(8.50, 6.45, 2.40, 2.0, "E · 播报、门控与总装", "Matcha+Vocos 分段先播\n关键字段保护与清晰增强\n听说分时门控与异常重试", "#E3EFFB", C_BLUE, C_NAVY, C_NAVY)

    arrow(2.68, 6.45, 3.64, 6.45, "最终转写", C_BLUE, lbl_offset=(0.0, 0.26))
    arrow(6.26, 6.45, 7.24, 6.45, "播报请求与\n下轮上下文", C_BLUE, lbl_offset=(0.0, 0.36))
    arrow(8.50, 7.52, 1.45, 7.52, "播完且下轮就绪后：清缓冲单次开麦", C_GREEN, rad=0.19, lbl_offset=(0.0, 0.85))

    # Middle bypass row: B & D
    card(2.60, 3.30, 3.25, 1.55, "B · 停顿、语速与情感（旁路）", "分析同轮患者音频节奏与情绪\n输出拆问或放慢线索给 C（不阻塞主链）", "#FFF8EC", C_GOLD, C_INK, C_GOLD_DARK)
    card(6.35, 3.30, 3.25, 1.55, "D · 声纹与声音事件（旁路）", "输出患者档案候选与咳嗽事件线索\n经患者核实后方可使用（隔离未核实事件）", "#FFF8EC", C_GOLD, C_INK, C_GOLD_DARK)

    arrow(1.45, 5.40, 2.25, 4.15, "轮次音频", C_SLATE, ls="--", lbl_offset=(-0.38, 0.05))
    arrow(1.45, 5.40, 5.40, 4.15, "", C_SLATE, ls="--")
    arrow(3.60, 4.15, 4.55, 5.40, "交互线索", C_GOLD_DARK, ls="--", lbl_offset=(-0.22, 0.12))
    arrow(5.95, 4.15, 5.30, 5.40, "候选/事件", C_GOLD_DARK, ls="--", lbl_offset=(0.28, 0.12))

    # Bottom right: Doctor handoff UI
    card(7.70, 1.15, 3.90, 1.45, "E · 本机只读医生端摘要页", "患者确认并授权同版本号后方可读\n支持一键清屏与撤销授权隔离", "#EAF6EF", C_GREEN, C_INK, C_GREEN)
    arrow(8.50, 5.40, 8.50, 1.95, "确认授权同步", C_GREEN, lbl_offset=(0.72, -0.35))

    # Bottom left hardware pill
    card(2.60, 1.15, 4.40, 1.45, "树莓派 4B 全离线硬件闭环", "ReSpeaker 6-Mic 收音 · 3.5 mm 外放\n全组统一 JSON 信封总装调度", "#F4F7FA", "#B8CCE0", C_INK, C_NAVY)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_p1_arch_wide(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9.6, 3.45), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(5.0, 9.50, "五模块协作架构", ha="center", va="center", fontsize=12.8, fontweight="bold", color=C_NAVY)

    def card(cx: float, cy: float, w: float, h: float, title: str, body: str, fc: str, ec: str, tc: str = C_INK, hc: str = C_NAVY, ls: str = "-") -> None:
        box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h, boxstyle="round,pad=0.06,rounding_size=0.16", fc=fc, ec=ec, linewidth=1.6, linestyle=ls, zorder=2)
        ax.add_patch(box)
        ax.text(cx, cy + h * 0.23, title, ha="center", va="center", fontsize=10.4, fontweight="bold", color=hc, zorder=3)
        ax.text(cx, cy - h * 0.16, body, ha="center", va="center", fontsize=9.0, color=tc, zorder=3, linespacing=1.42)

    def arrow(x1: float, y1: float, x2: float, y2: float, lbl: str = "", col: str = C_BLUE, rad: float = 0.0, ls: str = "-", lbl_offset=(0.0, 0.28)) -> None:
        arr = FancyArrowPatch((x1, y1), (x2, y2), connectionstyle=f"arc3,rad={rad}",
                              arrowstyle="-|>", mutation_scale=13, color=col, linewidth=1.7, linestyle=ls, zorder=4)
        ax.add_patch(arr)
        if lbl:
            mx = (x1 + x2) / 2 + lbl_offset[0]
            my = (y1 + y2) / 2 + lbl_offset[1]
            ax.text(mx, my, lbl, ha="center", va="center", fontsize=8.4, fontweight="bold", color=col,
                    bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.95), zorder=5)

    # Top row: Verified A -> C -> E hardware main pipeline
    card(1.65, 6.35, 2.40, 2.65, "A · 语音识别与判停", "离线收音与流式转写", C_LIGHT_BLUE, C_SKY)
    card(5.00, 6.35, 2.40, 2.65, "C · 问答与多轮预诊", "多轮对话与回复生成", C_LIGHT_BLUE, C_SKY)
    card(8.35, 6.35, 2.40, 2.65, "E · 播报与听说控制", "Matcha 分段先播\n字段保护 · 听说防自录", "#E3EFFB", C_BLUE, C_NAVY, C_NAVY)

    arrow(2.92, 6.35, 3.74, 6.35, "转写文本", C_BLUE, lbl_offset=(0.0, 0.42))
    arrow(6.27, 6.35, 7.09, 6.35, "播报文本", C_BLUE, lbl_offset=(0.0, 0.42))
    arrow(8.35, 7.75, 1.65, 7.75, "播完后开麦，防止播报声音被重复识别", C_GREEN, rad=0.15, lbl_offset=(0.0, 0.42))

    # Bottom row: Stage-3 bypasses B/D (dashed) + Local doctor summary UI
    card(1.95, 1.85, 2.85, 2.35, "B · 语流与情感旁路（待联调）", "停顿与语速线索", "#FFF8EC", C_GOLD, C_INK, C_GOLD_DARK, ls="--")
    card(5.15, 1.85, 2.85, 2.35, "D · 声纹与事件旁路（待联调）", "声纹与声音事件线索", "#FFF8EC", C_GOLD, C_INK, C_GOLD_DARK, ls="--")
    card(8.35, 1.85, 2.40, 2.35, "E · 本地医生端摘要", "预问诊结构化摘要展示", "#EAF6EF", C_GREEN, C_INK, C_GREEN)

    arrow(1.25, 4.92, 1.25, 3.12, "轮次音频", C_SLATE, ls="--", lbl_offset=(-0.48, 0.0))
    arrow(2.15, 4.92, 4.30, 3.12, "", C_SLATE, ls="--")
    arrow(2.80, 3.12, 4.35, 4.92, "节奏线索", C_GOLD_DARK, ls="--", lbl_offset=(0.25, 0.34))
    arrow(5.45, 3.12, 5.25, 4.92, "事件线索", C_GOLD_DARK, ls="--", lbl_offset=(0.48, 0.0))
    arrow(8.35, 4.92, 8.35, 3.12, "摘要同步", C_GREEN, lbl_offset=(0.54, 0.0))

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_p2_rtf_bars(pi_data: Dict[str, Any], out_path: Path) -> None:
    backends = ["tacotron2", "matcha_vocos", "vits_aishell3"]
    b_labels = ["Tacotron2", "Matcha+Vocos (选定)", "VITS (8 kHz)"]
    b_colors = ["#94A3B8", "#005DA2", "#80B6E4"]
    ds_keys = ["short_followup", "multi_field_confirm", "long_faq", "aishell3_public"]
    ds_labels = ["短补问\n(N=6)", "确认句\n(N=8)", "长问答\n(N=5)", "公开句\n(N=10)"]

    x = np.arange(len(ds_keys))
    w = 0.25
    fig, ax = plt.subplots(figsize=(6.4, 4.45), dpi=300)
    fig.patch.set_facecolor("white")

    for i, (b, lbl, col) in enumerate(zip(backends, b_labels, b_colors)):
        rtfs = [pi_data["backends"][b]["datasets"][dk]["rtf_p50"] for dk in ds_keys]
        bars = ax.bar(x + (i - 1) * w, rtfs, width=w, label=lbl, color=col, edgecolor="white", linewidth=0.6)
        for bar, v in zip(bars, rtfs):
            fw = "bold" if b == "matcha_vocos" else "normal"
            tc = "#005DA2" if b == "matcha_vocos" else C_INK
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.025, f"{v:.2f}", ha="center", va="bottom", fontsize=10.2, fontweight=fw, color=tc)

    ax.axhline(1.0, color="#E8A33D", linestyle="--", linewidth=1.9, label="实时边界 RTF = 1.0")
    ax.set_xticks(x)
    ax.set_xticklabels(ds_labels, fontsize=10.5, color=C_INK)
    ax.set_ylabel("合成实时率 RTF（越低越快）", fontsize=11, color=C_INK)
    ax.set_ylim(0, 1.48)
    ax.set_title("树莓派 4B 三模型实时率（RTF）对比", fontsize=13, fontweight="bold", color="#00467A", pad=28)
    _clean_ax(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.12), ncol=2, fontsize=9.2, frameon=True, facecolor="white", edgecolor=C_GRID)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_p2_pipeline_timeline(out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.4, 2.75), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 10)
    ax.axis("off")

    ax.text(5.0, 9.28, "分段流水线播报时序示意", ha="center", va="center", fontsize=11.5, fontweight="bold", color=C_NAVY)

    def block(x: float, y: float, w: float, h: float, text: str, fc: str, tc: str = "white", fs: float = 8.0, bold: bool = True) -> None:
        box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.14", fc=fc, ec="white", linewidth=1.2, zorder=3)
        ax.add_patch(box)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal", color=tc, zorder=4)

    # Upper lane: Whole-sentence baseline
    ax.text(0.10, 7.50, "整句后播", ha="left", va="center", fontsize=8.6, fontweight="bold", color="#475569")
    block(2.05, 7.00, 4.55, 1.00, "整句合成  3.94 s", "#9EB8D1", "#1E293B", 8.2)
    block(6.65, 7.00, 2.95, 1.00, "整句播报", "#CBD5E1", "#334155", 8.2)
    ax.plot([6.62, 6.62], [6.40, 8.25], color="#94A3B8", linestyle="--", linewidth=1.1, zorder=2)
    ax.text(4.32, 6.42, "需等待整句合成完成后才起声", ha="center", va="center", fontsize=7.6, color="#64748B")

    # Separator
    ax.plot([0.15, 9.75], [5.82, 5.82], color=C_GRID, linestyle="--", linewidth=1.0)

    # Lower lanes: Segmented streaming (Matcha RTF < 1)
    ax.text(0.10, 4.70, "分段合成", ha="left", va="center", fontsize=8.6, fontweight="bold", color=C_BLUE)
    block(2.05, 4.20, 1.48, 1.00, "首段 0.92s", C_BLUE, "white", 7.8)
    block(3.58, 4.20, 1.48, 1.00, "第 2 段", "#2B7BBA", "white", 7.8)
    block(5.11, 4.20, 1.48, 1.00, "第 3 段", C_SKY, "white", 7.8)

    ax.text(0.10, 3.05, "外放播报", ha="left", va="center", fontsize=8.6, fontweight="bold", color=C_GREEN)
    block(3.55, 2.55, 2.02, 1.00, "播第 1 段", C_GREEN, "white", 7.8)
    block(5.61, 2.55, 2.02, 1.00, "播第 2 段", "#2E9472", "white", 7.8)
    block(7.67, 2.55, 1.98, 1.00, "播第 3 段", "#4CAF8F", "white", 7.8)

    ax.plot([3.54, 3.54], [2.25, 5.45], color=C_BLUE, linestyle="--", linewidth=1.3, zorder=5)
    ax.text(2.76, 3.05, "0.92 s 起声", ha="center", va="center", fontsize=7.6, fontweight="bold", color=C_BLUE)

    pill = FancyBboxPatch((0.30, 0.55), 9.40, 1.15, boxstyle="round,pad=0.04,rounding_size=0.22", fc=C_LIGHT_BLUE, ec="#C5D9EC", linewidth=1.0, zorder=2)
    ax.add_patch(pill)
    ax.text(5.0, 1.12, "RTF < 1 使后续段在播完前生成，实现连续无等待播报", ha="center", va="center", fontsize=8.1, fontweight="bold", color=C_NAVY, zorder=3)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_p3_pipelined(pi_data: Dict[str, Any], out_path: Path) -> None:
    backends = ["tacotron2", "matcha_vocos", "vits_aishell3"]
    b_names = ["Tacotron2\n(11 次段间等待)", "Matcha+Vocos\n(0 次段间等待)", "VITS-AISHELL3\n(0 次段间等待)"]
    whole_p50 = [pi_data["backends"][b]["whole_vs_pipelined"]["whole_first_ready_ms_p50"] / 1000.0 for b in backends]
    pipe_p50 = [pi_data["backends"][b]["whole_vs_pipelined"]["pipelined_first_ready_ms_p50"] / 1000.0 for b in backends]

    x = np.arange(len(backends))
    w = 0.34
    fig, ax = plt.subplots(figsize=(6.0, 3.5), dpi=300)
    fig.patch.set_facecolor("white")

    b1 = ax.bar(x - w / 2, whole_p50, width=w, color="#9EB8D1", label="整句合成后播 P50")
    b2 = ax.bar(x + w / 2, pipe_p50, width=w, color=C_BLUE, label="分段首段先播 P50")
    for bar1, bar2, wv, pv in zip(b1, b2, whole_p50, pipe_p50):
        drop = (1.0 - pv / wv) * 100.0
        ax.text(bar1.get_x() + bar1.get_width() / 2, wv + 0.18, f"{wv:.2f}s", ha="center", va="bottom", fontsize=9.5, color=C_INK)
        ax.text(bar2.get_x() + bar2.get_width() / 2, pv + 0.18, f"{pv:.2f}s\n(-{drop:.1f}%)", ha="center", va="bottom", fontsize=9.2, fontweight="bold", color=C_BLUE)

    ax.set_xticks(x)
    ax.set_xticklabels(b_names, fontsize=9.8, color=C_INK)
    ax.set_ylabel("首播就绪耗时 P50（秒）", fontsize=10, color=C_INK)
    ax.set_ylim(0, 9.8)
    ax.set_title("树莓派 4B 整句 vs 分段首播对比（N=13）", fontsize=11.5, fontweight="bold", color=C_NAVY, pad=22)
    _clean_ax(ax)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.11), ncol=2, fontsize=9, frameon=True, facecolor="white", edgecolor=C_GRID)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_p3_clear_speech(pi_data: Dict[str, Any], ab_data: Dict[str, Any], out_path: Path) -> None:
    ab = ab_data["ablation"]
    eq = ab_data["equal_duration"]["comparison"]
    items = [
        ("完整方法 (7.20 s)", ab["field_protected_full"]["zipformer_proxy_recall"]["noise_14db"] * 100.0, "#005DA2"),
        ("正常播报 (6.24 s)", ab["default"]["zipformer_proxy_recall"]["noise_14db"] * 100.0, "#94A3B8"),
        ("等时长慢读 (7.21 s)", eq["slow_uniform_matched"]["zipformer_proxy_recall"]["noise_14db"] * 100.0, "#E8A33D"),
        ("去掉局部慢读 (6.06 s)", ab["full_minus_local_slow"]["zipformer_proxy_recall"]["noise_14db"] * 100.0, "#80B6E4"),
        ("去掉高频增强 (7.18 s)", ab["full_minus_eq"]["zipformer_proxy_recall"]["noise_14db"] * 100.0, "#80B6E4"),
        ("去掉停顿调整 (6.44 s)", ab["full_minus_pause"]["zipformer_proxy_recall"]["noise_14db"] * 100.0, "#80B6E4"),
    ]
    labels = [it[0] for it in items]
    vals = [it[1] for it in items]
    cols = [it[2] for it in items]
    y = np.arange(len(items))

    fig, ax = plt.subplots(figsize=(7.5, 4.65), dpi=300)
    fig.patch.set_facecolor("white")
    bars = ax.barh(y, vals, height=0.56, color=cols)
    ax.invert_yaxis()
    ax.axhline(2.5, color="#C5D9EC", linestyle="--", linewidth=1.1, zorder=1)
    for idx, (bar, v) in enumerate(zip(bars, vals)):
        fw = "bold" if idx in (0, 2) else "normal"
        tc = "#005DA2" if idx == 0 else ("#9A5B00" if idx == 2 else C_INK)
        extra = " (+10.8 pp)" if idx == 0 else ""
        ax.text(v + 1.5, bar.get_y() + bar.get_height() / 2, f"{v:.1f}%{extra}", va="center", ha="left", fontsize=10.5, fontweight=fw, color=tc)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=10.5, color=C_INK)
    ax.set_xlim(0, 118)
    ax.set_xticks([0, 20, 40, 60, 80, 100])
    ax.tick_params(axis="x", labelsize=10)
    ax.set_xlabel("SNR = 14 dB 模拟门诊噪声下重要信息识别召回率（%）", fontsize=10.5, color=C_INK, labelpad=6)
    ax.set_title("等时长对照与消融实验（Matcha + Vocos）", fontsize=13, fontweight="bold", color="#00467A", pad=12)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def plot_p4_e2e_breakdown(e2e_data: Dict[str, Any], out_path: Path) -> None:
    turns = e2e_data["turns"]
    y_labels = [f"第 {t['turn_id']} 轮" for t in turns]
    a_s = np.array([t["vad_and_asr_ms"] / 1000.0 for t in turns])
    e_s = np.array([t["ttfa_ms"] / 1000.0 for t in turns])
    other_s = np.array([(t["c_nlu_dialog_ms"] + t["alsa_to_air_ms"]) / 1000.0 for t in turns])
    tot_s = [t["speech_end_to_speaker_onset_ms"] / 1000.0 for t in turns]

    fig, ax = plt.subplots(figsize=(6.6, 3.05), dpi=300)
    fig.patch.set_facecolor("white")
    y = np.arange(len(turns))
    ax.barh(y, a_s, height=0.48, color="#80B6E4", label="判断说完与识别 (72.8%)")
    ax.barh(y, e_s, left=a_s, height=0.48, color="#005DA2", label="首段语音合成 (24.3%)")
    ax.barh(y, other_s, left=a_s + e_s, height=0.48, color="#E8A33D", label="对话决策与出声 (2.9%)")
    mean_tot = e2e_data["summary_metrics_ms"]["mean_speech_end_to_speaker_onset_ms"] / 1000.0
    ax.axvline(mean_tot, color="#9A5B00", linestyle="--", linewidth=1.6, label=f"均值 {mean_tot:.2f} s", zorder=2)
    for yi, tv in zip(y, tot_s):
        ax.text(tv + 0.13, yi, f"{tv:.2f} s", va="center", ha="left", fontsize=10.8, fontweight="bold", color="#00467A",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.9), zorder=5)
    ax.set_yticks(y)
    ax.set_yticklabels(y_labels, fontsize=10.5, color=C_INK, fontweight="bold")
    ax.set_ylim(2.55, -0.65)
    ax.set_xlim(0, 6.1)
    ax.tick_params(axis="x", labelsize=10)
    ax.set_xlabel("语音结束至扬声器出声（秒）", fontsize=10.5, color=C_INK)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", color=C_GRID, linestyle="--", linewidth=0.8, alpha=0.85)
    ax.set_axisbelow(True)
    ax.set_title("三轮实机语音交互耗时拆解（音频回放输入）", fontsize=12.5, fontweight="bold", color="#00467A", pad=30)
    ax.legend(loc="upper center", bbox_to_anchor=(0.50, 1.22), ncol=2, fontsize=9.0, frameon=True, facecolor="white", edgecolor=C_GRID)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def generate_all_stage2_figures() -> List[Path]:
    _configure_fonts()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    pi_bench = json.loads((OUTPUTS_DIR / "phase3_backend_benchmark_aarch64.json").read_text(encoding="utf-8"))
    e2e_pi = json.loads((OUTPUTS_DIR / "physical_e2e_latency_aarch64.json").read_text(encoding="utf-8"))
    ab_path = OUTPUTS_DIR / "exp_ablation_equal_duration_arm64.json"
    ab_mac = json.loads(ab_path.read_text(encoding="utf-8")) if ab_path.is_file() else None

    outputs = [
        FIGURES_DIR / "stage2_fig1_backend_rtf_latency.png",
        FIGURES_DIR / "stage2_fig2_pipelined_underrun.png",
        FIGURES_DIR / "stage2_fig3_clear_speech_styles.png",
        FIGURES_DIR / "stage2_fig5_physical_e2e_latency.png",
        FIGURES_DIR / "stage2_fig6_gating_retry_sequence.png",
        FIGURES_DIR / "stage2_fig7_system_arch_v2.png",
        FIGURES_DIR / "stage2_p1_arch_wide.png",
        FIGURES_DIR / "stage2_p2_rtf_bars.png",
        FIGURES_DIR / "stage2_p2_pipeline_timeline.png",
        FIGURES_DIR / "stage2_p3_pipelined.png",
        FIGURES_DIR / "stage2_p4_e2e_breakdown.png",
    ]
    plot_fig1_backend_rtf_latency(pi_bench, outputs[0])
    plot_fig2_pipelined_underrun(pi_bench, outputs[1])
    plot_fig3_clear_speech_styles(pi_bench, outputs[2])
    plot_fig5_physical_e2e_latency(e2e_pi, outputs[3])
    plot_fig6_gating_retry_sequence(outputs[4])
    plot_fig7_system_arch_v2(outputs[5])
    plot_p1_arch_wide(outputs[6])
    plot_p2_rtf_bars(pi_bench, outputs[7])
    plot_p2_pipeline_timeline(outputs[8])
    plot_p3_pipelined(pi_bench, outputs[9])
    plot_p4_e2e_breakdown(e2e_pi, outputs[10])

    if ab_mac is not None:
        fig4_path = FIGURES_DIR / "stage2_fig4_ablation_equal_duration.png"
        p3_cs_path = FIGURES_DIR / "stage2_p3_clear_speech.png"
        plot_fig4_ablation_equal_duration(ab_mac, fig4_path)
        plot_p3_clear_speech(pi_bench, ab_mac, p3_cs_path)
        outputs.extend([fig4_path, p3_cs_path])

    return outputs


if __name__ == "__main__":
    generated = generate_all_stage2_figures()
    for p in generated:
        print("Generated:", p)
