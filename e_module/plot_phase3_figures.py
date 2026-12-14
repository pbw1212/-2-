"""Generate 6 high-resolution (300 DPI) Chinese publication figures for Phase 3 experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from scipy.io import wavfile

from e_module.config import OUTPUTS_DIR

PHASE3_OUT_DIR = OUTPUTS_DIR / "phase3"
FIGURES_DIR = OUTPUTS_DIR / "figures" / "phase3"

plt.rcParams["font.sans-serif"] = [
    "PingFang SC",
    "Hiragino Sans GB",
    "Heiti TC",
    "Arial Unicode MS",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300

PALETTE = {
    "navy": "#1d3557",
    "blue": "#2b6cb0",
    "teal": "#0f8b8d",
    "green": "#2a9d8f",
    "amber": "#e07a16",
    "red": "#c0392b",
    "slate": "#64748b",
    "light_blue": "#90cdf4",
    "gray": "#cbd5e1",
}

SCHEME_LABELS = {
    "fp32": "FP32 基线",
    "fp16": "FP16(失败)",
    "dynamic_int8_pertensor": "Dyn-INT8(张量)",
    "dynamic_int8_perchannel": "Dyn-INT8(通道)",
    "static_int8": "Static-INT8",
    "weight_only_int4": "Weight-INT4",
    "mixed_precision_int8": "Mixed-INT8",
}

ENV_LABELS = {
    "white_noise": "白噪声",
    "device_lowfreq": "设备低频噪声",
    "multi_talker": "多人交谈",
    "public_indoor": "公共室内环境",
    "elderly_channel": "模拟老年信道",
}

ENH_LABELS = {
    "raw": "原始语音",
    "fixed_hf_eq": "固定高频 EQ",
    "multiband_eq": "固定多频带 EQ",
    "noise_aware_eq": "噪声感知 EQ",
    "drc": "动态范围压缩 DRC",
    "adaptive_clear_speech": "自适应清晰语",
}


def _load_json(path: Path) -> Dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing Phase 3 experiment JSON: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def plot_fig1_quantization(exp1: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 1: Quantization size compression, acoustic vs vocoder breakdown, and ODE steps."""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))
    fig.suptitle("方向 01-A/B：Matcha + Vocos 独立量化效率、算子拆分与流匹配步数优化", fontsize=14, fontweight="bold", y=0.98)

    # Panel A: Model Size & Compression Ratio (Matcha vs Vocos)
    ax = axes[0]
    schemes = list(exp1["exp1a_matcha_quantization"].keys())
    x = np.arange(len(schemes))
    w = 0.36
    m_sizes = [float(exp1["exp1a_matcha_quantization"][s].get("acoustic_mb") or 0.0) for s in schemes]
    v_sizes = [float(exp1["exp1a_vocos_quantization"][s].get("vocoder_mb") or 0.0) for s in schemes]
    m_ok = [bool(exp1["exp1a_matcha_quantization"][s].get("ort_runnable")) for s in schemes]
    v_ok = [bool(exp1["exp1a_vocos_quantization"][s].get("ort_runnable")) for s in schemes]

    bars1 = ax.bar(x - w / 2, m_sizes, w, label="Matcha 声学模型", color=[PALETTE["blue"] if ok else PALETTE["gray"] for ok in m_ok], edgecolor="#334155", linewidth=0.6)
    bars2 = ax.bar(x + w / 2, v_sizes, w, label="Vocos 声码器", color=[PALETTE["teal"] if ok else "#e2e8f0" for ok in v_ok], edgecolor="#334155", linewidth=0.6)
    for idx, (b1, b2) in enumerate(zip(bars1, bars2)):
        ax.text(b1.get_x() + b1.get_width() / 2, b1.get_height() + 1.2, f"{m_sizes[idx]:.1f}" + ("" if m_ok[idx] else "\n×"), ha="center", va="bottom", fontsize=7.5)
        ax.text(b2.get_x() + b2.get_width() / 2, b2.get_height() + 1.2, f"{v_sizes[idx]:.1f}" + ("" if v_ok[idx] else "\n×"), ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([SCHEME_LABELS.get(s, s) for s in schemes], fontsize=8.5, rotation=24, ha="right")
    ax.set_ylabel("模型体积 (MB)", fontsize=10)
    ax.set_ylim(0, max(max(m_sizes), max(v_sizes)) * 1.24)
    ax.set_title("(a) 7 种量化方案模型体积对比 (×=ORT 兼容失败)", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel B: Acoustic vs Vocoder Latency Breakdown (Runnable Matcha schemes + Joint)
    ax = axes[1]
    break_items: List[Tuple[str, float, float, float]] = []
    for s in schemes:
        info = exp1["exp1a_matcha_quantization"][s]
        if info.get("ort_runnable"):
            break_items.append((
                SCHEME_LABELS.get(s, s),
                float(info.get("frontend_ms_mean") or 0.0),
                float(info.get("acoustic_ms_mean") or 0.0),
                float(info.get("vocoder_plus_istft_ms_mean") or 0.0),
            ))
    j = exp1.get("exp1a_joint_optimal", {})
    if j.get("ort_runnable"):
        bm = exp1.get("best_schemes", {}).get("best_matcha_scheme", "opt")
        bv = exp1.get("best_schemes", {}).get("best_vocos_scheme", "opt")
        bm_short = "Mix-INT8" if "mixed" in bm else bm
        bv_short = "DynPC" if "perchannel" in bv else bv
        break_items.append((
            f"异构联合量化\n({bm_short}+{bv_short})",
            float(j.get("frontend_ms_mean") or 0.0),
            float(j.get("acoustic_ms_mean") or 0.0),
            float(j.get("vocoder_plus_istft_ms_mean") or 0.0),
        ))

    y = np.arange(len(break_items))
    fe_vals = np.array([it[1] for it in break_items])
    ac_vals = np.array([it[2] for it in break_items])
    voc_vals = np.array([it[3] for it in break_items])
    ax.barh(y, fe_vals, color=PALETTE["slate"], height=0.56, label="前端规范化")
    ax.barh(y, ac_vals, left=fe_vals, color=PALETTE["blue"], height=0.56, label="Matcha 声学")
    ax.barh(y, voc_vals, left=fe_vals + ac_vals, color=PALETTE["amber"], height=0.56, label="Vocos+iSTFT")
    totals = fe_vals + ac_vals + voc_vals
    for idx, tot in enumerate(totals):
        ac_pct = ac_vals[idx] / max(tot, 1e-6) * 100.0
        ax.text(tot + max(totals) * 0.02, idx, f"{tot:.1f}ms ({ac_pct:.0f}%)", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([it[0] for it in break_items], fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlabel("单句平均合成耗时 (ms)", fontsize=10)
    ax.set_xlim(0, max(totals) * 1.48 if totals.size else 100)
    ax.set_title("(b) 声学模型 vs 声码器耗时占比拆分", fontsize=11, fontweight="bold")
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=3, fontsize=8, frameon=True)

    # Panel C: Matcha Flow-Matching ODE Steps (2,3,4,6,8)
    ax = axes[2]
    steps_list = [2, 3, 4, 6, 8]
    fp32_rtf, fp32_mcd, fp32_ker = [], [], []
    q_rtf, q_mcd, valid_q_steps = [], [], []
    bm = exp1.get("best_schemes", {}).get("best_matcha_scheme", "static_int8")
    ode = exp1.get("exp1b_ode_steps", {})
    for st in steps_list:
        r_f = ode.get(f"steps_{st}_fp32", {})
        fp32_rtf.append(r_f.get("rtf_p50") or np.nan)
        fp32_mcd.append(r_f.get("mcd_vs_fp32_steps8_db") or np.nan)
        fp32_ker.append((r_f.get("dual_ker") or 0.0) * 100.0)
        r_q = ode.get(f"steps_{st}_{bm}", {})
        if r_q.get("ort_runnable"):
            valid_q_steps.append(st)
            q_rtf.append(r_q.get("rtf_p50") or np.nan)
            q_mcd.append(r_q.get("mcd_vs_fp32_steps8_db") or np.nan)

    l1 = ax.plot(steps_list, fp32_rtf, marker="o", lw=2.2, color=PALETTE["navy"], label="FP32 RTF (P50)")
    lines_leg = list(l1)
    if valid_q_steps:
        l2 = ax.plot(valid_q_steps, q_rtf, marker="s", lw=2.2, ls="--", color=PALETTE["teal"], label=f"{bm} RTF (P50)")
        lines_leg.extend(l2)
    ax.set_xlabel("流匹配 ODE 采样步数", fontsize=10)
    ax.set_ylabel("实时率 RTF (P50，越低越快)", fontsize=10, color=PALETTE["navy"])
    ax.set_xticks(steps_list)
    ax.grid(True, linestyle="--", alpha=0.35)

    ax2 = ax.twinx()
    l3 = ax2.plot(steps_list, fp32_ker, marker="^", lw=1.8, ls=":", color=PALETTE["red"], label="FP32 关键字段错误率 KER (%)")
    lines_leg.extend(l3)
    ax2.set_ylabel("双 ASR 关键字段错误率 KER (%)", fontsize=10, color=PALETTE["red"])
    ax2.set_ylim(0, max(max(fp32_ker) * 1.4, 25.0))
    labels_leg = [ln.get_label() for ln in lines_leg]
    ax.legend(lines_leg, labels_leg, loc="upper left", fontsize=8)
    ax.set_title("(c) 流匹配步数对速度与关键字段保持的影响", fontsize=11, fontweight="bold")

    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.93])
    out_path = out_dir / "p3_fig1_quantization_comparison.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig2_pareto(exp1: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 2: Speed-Quality Pareto frontier across multi-architecture models & quant configs."""
    fig, axes = plt.subplots(1, 2, figsize=(15.5, 5.8))
    fig.suptitle("方向 01-C：多架构离线 TTS 与量化配置的速度—质量 Pareto 前沿", fontsize=14, fontweight="bold", y=0.98)

    # Panel A: Multi-model RTF vs CER + Size bubble
    ax = axes[0]
    models = exp1.get("exp1c_multi_model", [])
    pareto_set = set(exp1.get("pareto_frontier_models", []))
    pts = []
    for row in models:
        rtf = row.get("med_rtf_p50")
        cer = row.get("med_cer")
        sz = max(8.0, float(row.get("model_size_mb") or 30.0))
        if rtf is None or cer is None:
            continue
        is_p = row["model_id"] in pareto_set
        color = PALETTE["teal"] if is_p else PALETTE["slate"]
        marker = "*" if is_p else "o"
        msize = max(140.0, sz * 3.8) if is_p else max(70.0, sz * 2.2)
        ax.scatter(rtf, cer * 100.0, s=msize, c=color, marker=marker, alpha=0.85, edgecolors="#1e293b", linewidth=1.0, zorder=4 if is_p else 3)
        pts.append((rtf, cer * 100.0, row["model_id"], is_p))

    # Draw Pareto frontier step/line sorted by rtf
    p_pts = sorted([(r, c, mid) for r, c, mid, isp in pts if isp], key=lambda t: t[0])
    if len(p_pts) >= 2:
        ax.plot([p[0] for p in p_pts], [p[1] for p in p_pts], color=PALETTE["teal"], lw=2.0, ls="--", label="Pareto 最优前沿", zorder=2)

    # Place labels cleanly without crowding bottom-left cluster
    cluster_offsets = {
        "piper_xiaoya_fp32": (18, 138),
        "matcha_steps2_fp32": (34, 102),
        "matcha_steps3_fp32": (145, 72),
        "matcha_steps3_mixed_precision_int8": (165, 38),
        "piper_xiaoya_int8": (95, 10),
        "tacotron2_int8": (28, -24),
        "vits_aishell3_8k": (10, -4),
        "vits_fanchen_16k": (14, 10),
        "melotts_zh_fp32": (16, 8),
        "melotts_zh_int8": (-88, 14),
    }
    for r, c, mid, isp in pts:
        dx, dy = cluster_offsets.get(mid, (8, 5))
        ax.annotate(
            mid,
            (r, c),
            xytext=(dx, dy),
            textcoords="offset points",
            fontsize=8,
            fontweight="bold" if isp else "normal",
            color=PALETTE["navy"] if isp else "#334155",
            arrowprops={"arrowstyle": "-", "color": "#94a3b8", "lw": 0.7} if mid in cluster_offsets and abs(dx) + abs(dy) > 25 else None,
        )
    ax.set_xlim(-0.10, 2.25)
    ax.set_ylim(1.0, 42.5)
    ax.set_xlabel("医疗句推理实时率 RTF (P50，越左越快)", fontsize=10)
    ax.set_ylabel("双 ASR 字符错误率 CER (%，越低越准确)", fontsize=10)
    ax.set_title("(a) 10 组模型/精度配置对比（气泡大小∝模型体积）", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9)

    # Panel B: Quantization & ODE Configs RTF vs KER Pareto
    ax = axes[1]
    q_cands: List[Tuple[str, float, float, float]] = []
    for scheme, v in exp1.get("exp1a_matcha_quantization", {}).items():
        if scheme == "fp32":
            continue  # steps_3_fp32 in exp1b_ode_steps is the identical FP32 baseline
        if v.get("ort_runnable") and v.get("rtf_p50") is not None and v.get("dual_ker") is not None:
            q_cands.append((f"matcha_{scheme}", float(v["rtf_p50"]), float(v["dual_ker"]) * 100.0, float(v["total_size_mb"])))
    for k, v in exp1.get("exp1b_ode_steps", {}).items():
        if v.get("ort_runnable") and v.get("rtf_p50") is not None and v.get("dual_ker") is not None:
            q_cands.append((f"ode_{k}", float(v["rtf_p50"]), float(v["dual_ker"]) * 100.0, float(v["total_size_mb"])))
    j = exp1.get("exp1a_joint_optimal", {})
    if j.get("ort_runnable") and j.get("rtf_p50") is not None:
        q_cands.append((f"joint_{exp1['best_schemes']['best_matcha_scheme']}+{exp1['best_schemes']['best_vocos_scheme']}", float(j["rtf_p50"]), float(j["dual_ker"]) * 100.0, float(j["total_size_mb"])))

    q_pareto = []
    for name, r, k_err, sz in q_cands:
        dom = any(r2 <= r and k2 <= k_err and (r2 < r or k2 < k_err) for n2, r2, k2, _ in q_cands if n2 != name)
        if not dom:
            q_pareto.append((r, k_err, name))
        color = PALETTE["amber"] if not dom else PALETTE["blue"]
        ax.scatter(r, k_err, s=max(75, sz * 1.6), c=color, marker=("*" if not dom else "o"), alpha=0.85, edgecolors="#1e293b", linewidth=0.9)

    q_pareto.sort(key=lambda t: t[0])
    if len(q_pareto) >= 2:
        ax.plot([p[0] for p in q_pareto], [p[1] for p in q_pareto], color=PALETTE["amber"], lw=2.0, ls="--", label="量化+步数 Pareto 前沿")

    q_offsets = {
        "ode_steps_2_mixed_precision_int8": (8, 8),
        "ode_steps_2_fp32": (8, 8),
        "ode_steps_3_fp32": (10, -2),
        "matcha_static_int8": (8, 5),
        "matcha_mixed_precision_int8": (8, -6),
        "ode_steps_8_fp32": (-72, -16),
    }
    for name, r, k_err, _ in q_cands:
        is_p = any(n == name for _, _, n in q_pareto)
        if is_p or name in q_offsets:
            dx, dy = q_offsets.get(name, (6, 6))
            lbl = "steps_3_fp32 (基线)" if name == "ode_steps_3_fp32" else name
            ax.annotate(lbl, (r, k_err), xytext=(dx, dy), textcoords="offset points", fontsize=8, fontweight="bold" if is_p else "normal")

    ax.set_xlabel("推理实时率 RTF (P50，越左越快)", fontsize=10)
    ax.set_ylabel("医疗关键字段错误率 KER (%，越低越可靠)", fontsize=10)
    ax.set_ylim(14.0, 21.5)
    ax.set_title("(b) Matcha+Vocos 量化与 ODE 步数联合 Pareto 前沿", fontsize=11, fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=9)

    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.93])
    out_path = out_dir / "p3_fig2_pareto_frontier.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig3_acoustic_eq(exp2: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 3: 6 enhancement methods, EQ frequency responses, and spectrogram/waveform comparison."""
    fig = plt.figure(figsize=(17.5, 9.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.05, 1.0], hspace=0.36, wspace=0.28)
    fig.suptitle("方向 02-A/B：6 种声学增强方法对照、自适应频带响应曲线与真实语音频谱验证", fontsize=14, fontweight="bold", y=0.98)

    # Top-left (2 cols): 6 Enhancement methods grouped bar chart
    ax_bar = fig.add_subplot(gs[0, :2])
    methods = list(exp2["exp2a_enhancement_methods"].keys())
    conds = [("clean", "安静环境"), ("multi_talker_10dB", "多人交谈 10dB"), ("public_indoor_5dB", "公共室内 5dB"), ("elderly_channel_0dB", "老年信道 0dB")]
    x = np.arange(len(methods))
    w = 0.19
    cond_colors = [PALETTE["slate"], PALETTE["blue"], PALETTE["teal"], PALETTE["amber"]]
    for idx, (ck, clbl) in enumerate(conds):
        vals = [(exp2["exp2a_enhancement_methods"][m][ck]["dual_field_recall"] or 0.0) * 100.0 for m in methods]
        bars = ax_bar.bar(x + (idx - 1.5) * w, vals, w, label=clbl, color=cond_colors[idx], alpha=0.9)
        for b in bars:
            h = b.get_height()
            if idx in (2, 3):
                ax_bar.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.0f}", ha="center", va="bottom", fontsize=7)
    ax_bar.set_xticks(x)
    ax_bar.set_xticklabels([ENH_LABELS.get(m, m) for m in methods], fontsize=8.5, rotation=10)
    ax_bar.set_ylabel("双 ASR 关键字段召回率 (%)", fontsize=10)
    ax_bar.set_ylim(0, 114)
    ax_bar.set_title("(a) 6 种声学增强方法在不同声学干扰下的字段召回对比 (统一响度对齐)", fontsize=11, fontweight="bold")
    ax_bar.grid(axis="y", linestyle="--", alpha=0.35)
    ax_bar.legend(loc="lower left", ncol=2, fontsize=8.5)

    # Top-right (2 cols): EQ frequency response curves
    ax_eq = fig.add_subplot(gs[0, 2:])
    fr = exp2["exp2a_frequency_response"]
    freqs = np.asarray(fr["freqs_hz"], dtype=np.float64)
    ax_eq.semilogx(freqs, fr["fixed_hf_eq_db"], color=PALETTE["slate"], lw=2.0, ls="--", label="固定高频 EQ (2.6 kHz)")
    ax_eq.semilogx(freqs, fr["noise_aware_talker_db"], color=PALETTE["blue"], lw=2.2, label="噪声感知 EQ (多人交谈 5 dB)")
    ax_eq.semilogx(freqs, fr["noise_aware_lowfreq_db"], color=PALETTE["amber"], lw=2.2, label="噪声感知 EQ (设备低频噪声 5 dB)")
    ax_eq.axhline(0.0, color="#94a3b8", lw=0.9, ls=":")
    ax_eq.axvspan(1000, 4500, color=PALETTE["blue"], alpha=0.08, label="汉语关键辅音/共振峰敏感区 (1-4.5 kHz)")
    ax_eq.set_xlabel("频率 (Hz，对数坐标)", fontsize=10)
    ax_eq.set_ylabel("零相位等效增益 (dB)", fontsize=10)
    ax_eq.set_xlim(60, 7800)
    ax_eq.set_title("(b) 零相位 6 频带自适应滤波器幅频响应对比", fontsize=11, fontweight="bold")
    ax_eq.grid(True, which="both", linestyle="--", alpha=0.32)
    ax_eq.legend(loc="upper left", fontsize=8.5)

    # Bottom row (4 subplots): Spectrogram & waveform comparison from saved rep wavs
    wav_map = fr.get("rep_wav_files", {})
    panels = [
        ("raw", "原始语音 (Matcha 默认)"),
        ("fixed_hf_eq", "固定高频 EQ"),
        ("noise_aware_eq", "噪声感知 EQ"),
        ("adaptive_clear_speech", "自适应清晰语 (慢读+停顿+EQ/DRC)"),
    ]
    for idx, (k, title) in enumerate(panels):
        ax_s = fig.add_subplot(gs[1, idx])
        wp = Path(wav_map.get(k, ""))
        if wp.is_file():
            sr, pcm = wavfile.read(str(wp))
            w = pcm.astype(np.float32) / 32768.0
            f_spec, t_spec, Sxx = signal.spectrogram(w, fs=sr, nperseg=512, noverlap=384)
            S_db = 10.0 * np.log10(np.maximum(Sxx, 1e-10))
            mask = f_spec <= 7500.0
            ax_s.pcolormesh(t_spec, f_spec[mask] / 1000.0, S_db[mask], shading="gouraud", cmap="magma", vmin=-85, vmax=-20)
            ax_s.set_title(f"{title}\n时长={len(w)/sr:.2f}s | Peak={np.max(np.abs(w)):.2f}", fontsize=9.5, fontweight="bold")
        else:
            ax_s.text(0.5, 0.5, "音频未生成", ha="center", va="center")
            ax_s.set_title(title, fontsize=9.5)
        ax_s.set_xlabel("时间 (s)", fontsize=9)
        if idx == 0:
            ax_s.set_ylabel("频率 (kHz)", fontsize=9.5)

    out_path = out_dir / "p3_fig3_acoustic_enhancement_and_eq.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig4_heatmap_and_corpora(exp2: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 4: Held-out Selector v2 (Blind) heatmap, delta vs Default, and 6-corpus generalization."""
    fig, axes = plt.subplots(1, 3, figsize=(18.0, 5.8))
    fig.suptitle("方向 02-B/C：留出集 5×5 噪声鲁棒性矩阵（盲感知多策略选择器 v2）与 6 语料库泛化", fontsize=14, fontweight="bold", y=0.98)

    envs = ["white_noise", "device_lowfreq", "multi_talker", "public_indoor", "elderly_channel"]
    snrs = ["clean", "20dB", "10dB", "5dB", "0dB"]
    snr_titles = ["Clean*", "20 dB", "10 dB", "5 dB", "0 dB"]

    # Panel A: Held-Out Adaptive v2 (Blind) Recall Matrix Heatmap
    ax = axes[0]
    mat_adp = np.zeros((len(envs), len(snrs)), dtype=np.float64)
    mat_box = exp2["exp2b_noise_snr_matrix"]
    adp_key = "adaptive_v2_blind" if "adaptive_v2_blind" in mat_box else (
        "adaptive_v2_oracle" if "adaptive_v2_oracle" in mat_box else "adaptive_clear_speech"
    )
    adp_raw = mat_box[adp_key]
    for i, e in enumerate(envs):
        for j, s in enumerate(snrs):
            mat_adp[i, j] = (adp_raw[e][s]["dual_field_recall"] or 0.0) * 100.0
    im1 = ax.imshow(mat_adp, cmap="YlGnBu", vmin=30, vmax=100, aspect="auto")
    for i in range(len(envs)):
        for j in range(len(snrs)):
            val = mat_adp[i, j]
            ax.text(j, i, f"{val:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color=("white" if val >= 68 else "#0f172a"))
    ax.set_xticks(np.arange(len(snrs)))
    ax.set_xticklabels(snr_titles, fontsize=9)
    ax.set_yticks(np.arange(len(envs)))
    ax.set_yticklabels([ENV_LABELS[e] for e in envs], fontsize=9)
    ax.set_title("(a) 留出集 Selector v2 (盲感知) 召回率 (*Clean 共享)", fontsize=10.5, fontweight="bold")
    fig.colorbar(im1, ax=ax, fraction=0.046, pad=0.04)

    # Panel B: Held-Out Delta (Adaptive v2 Blind - Default) Heatmap
    ax = axes[1]
    mat_delta = np.zeros((len(envs), len(snrs)), dtype=np.float64)
    d_raw = exp2.get("exp2b_delta_v2_blind_vs_default") or exp2["exp2b_delta_vs_default"]
    for i, e in enumerate(envs):
        for j, s in enumerate(snrs):
            mat_delta[i, j] = (d_raw[e][s] or 0.0) * 100.0
    vabs = max(10.0, float(np.max(np.abs(mat_delta))))
    im2 = ax.imshow(mat_delta, cmap="RdYlGn", vmin=-vabs, vmax=vabs, aspect="auto")
    for i in range(len(envs)):
        for j in range(len(snrs)):
            val = mat_delta[i, j]
            ax.text(j, i, f"{val:+.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="#0f172a")
    ax.set_xticks(np.arange(len(snrs)))
    ax.set_xticklabels(snr_titles, fontsize=9)
    ax.set_yticks(np.arange(len(envs)))
    ax.set_yticklabels([ENV_LABELS[e] for e in envs], fontsize=9)
    ax.set_title("(b) 留出集相对 Default 召回增益 Δ (Selector v2 - Default)", fontsize=10.5, fontweight="bold")
    fig.colorbar(im2, ax=ax, fraction=0.046, pad=0.04)

    # Panel C: Cross-Dataset Generalization (CER across 6 corpora)
    ax = axes[2]
    corpora = exp2.get("exp2c_cross_dataset_generalization", {})
    ds_order = ["biaobei", "aishell1", "aishell3", "thchs30", "clinic_medical", "medical_polyphone_hard"]
    ds_titles = ["Biaobei\n(源域)", "AISHELL-1", "AISHELL-3", "THCHS-30", "自建医疗", "多音字难点"]
    models_c = list(corpora.keys())
    x = np.arange(len(ds_order))
    w = 0.8 / max(len(models_c), 1)
    m_colors = [PALETTE["navy"], PALETTE["teal"], PALETTE["blue"], PALETTE["amber"]]
    for idx, ml in enumerate(models_c):
        vals = [((corpora[ml].get(d, {}).get("dual_cer")) or 0.0) * 100.0 for d in ds_order]
        bars = ax.bar(x + (idx - (len(models_c) - 1) / 2.0) * w, vals, w, label=ml, color=m_colors[idx % len(m_colors)])
        for b in bars:
            h = b.get_height()
            if h > 0:
                ax.text(b.get_x() + b.get_width() / 2, h + 1.0, f"{h:.1f}", ha="center", va="bottom", fontsize=7.0, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(ds_titles, fontsize=8.5)
    ax.set_ylim(0, 96)
    ax.set_ylabel("双 ASR 字符错误率 CER (%，越低越好)", fontsize=10)
    ax.set_title("(c) 5 大语料库 + 多音字困难集跨数据集 CER", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8, framealpha=0.92)

    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.93])
    out_path = out_dir / "p3_fig4_noise_snr_heatmap.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig5_quality_guard(exp3: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 5: Quality guard strategy trade-off + 6-category anomaly detection/recovery + real audit."""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))
    fig.suptitle("方向 03：医疗语音 TTS-ASR 闭环质量自检与重合成纠错效果（N=250 注入 + N=150 真实审计）", fontsize=14, fontweight="bold", y=0.98)

    strats = list(exp3["exp3a_injected_suite"]["strategies"].keys())
    s_labels = {
        "no_check": "不核验",
        "full_check_only": "全量核验\n仅标记",
        "selective_check_only": "选择性核验\n仅标记",
        "selective_check_resynth": "选择性核验\n+重合成",
        "full_check_resynth": "全量核验\n+重合成",
    }

    # Panel A: Strategy reliability vs Final Accuracy & Normal-Traffic Latency
    ax = axes[0]
    x = np.arange(len(strats))
    tpr = [exp3["exp3a_injected_suite"]["strategies"][s]["anomaly_detection_tpr"] * 100.0 for s in strats]
    acc = [exp3["exp3a_injected_suite"]["strategies"][s]["final_key_field_accuracy"] * 100.0 for s in strats]
    lat_norm = [exp3["exp3a_injected_suite"]["strategies"][s].get("normal_traffic_mean_latency_ms", exp3["exp3a_injected_suite"]["strategies"][s]["mean_extra_latency_ms"]) for s in strats]

    w = 0.34
    b1 = ax.bar(x - w / 2, tpr, w, color=PALETTE["blue"], label="异常检出率 TPR (%)")
    b2 = ax.bar(x + w / 2, acc, w, color=PALETTE["teal"], label="关键字段最终正确率 (%)")
    for b in list(b1) + list(b2):
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([s_labels.get(s, s) for s in strats], fontsize=8)
    ax.set_ylabel("检出率 / 字段最终正确率 (%)", fontsize=10)
    ax.set_ylim(0, 115)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax.twinx()
    l_lat = ax2.plot(x, lat_norm, color=PALETTE["red"], marker="D", lw=2.0, label="正常流量均额外延迟 (ms)")
    ax2.set_ylabel("正常样本平均额外延迟 (ms)", fontsize=10, color=PALETTE["red"])
    ax2.set_ylim(0, max(lat_norm) * 1.35 + 20)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8)
    ax.set_title("(a) 核验策略可靠性与正常流量延迟权衡", fontsize=11, fontweight="bold")

    # Panel B: Per-category performance for selective_check_resynth
    ax = axes[1]
    sel = exp3["exp3a_injected_suite"]["strategies"]["selective_check_resynth"]["by_category"]
    cats = ["truncation", "numeric_misread", "negation_omission", "medical_term_error", "signal_corruption", "normal"]
    cat_zh = {
        "truncation": "句尾截断",
        "numeric_misread": "数字/时间误读",
        "negation_omission": "否定词遗漏",
        "medical_term_error": "药名/科室错读",
        "signal_corruption": "静音/削波/拖尾",
        "normal": "正常对照(误报率)",
    }
    xc = np.arange(len(cats))
    det_r = [sel[c]["detection_or_fp_rate"] * 100.0 for c in cats]
    fin_r = [sel[c]["final_field_recall"] * 100.0 for c in cats]
    ax.bar(xc - 0.18, det_r, 0.36, color=[PALETTE["blue"] if c != "normal" else PALETTE["amber"] for c in cats], label="异常检出率 (正常列为误报率)")
    ax.bar(xc + 0.18, fin_r, 0.36, color=PALETTE["green"], label="闭环后最终字段召回率 (%)")
    for idx in range(len(cats)):
        ax.text(xc[idx] - 0.18, det_r[idx] + 1.2, f"{det_r[idx]:.1f}%", ha="center", va="bottom", fontsize=7.5)
        ax.text(xc[idx] + 0.18, fin_r[idx] + 1.2, f"{fin_r[idx]:.1f}%", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xc)
    ax.set_xticklabels([cat_zh[c] for c in cats], fontsize=8, rotation=14)
    ax.set_ylabel("百分比 (%)", fontsize=10)
    ax.set_ylim(0, 122)
    ax.set_title("(b) 选择性核验+重合成 各类别细则", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8)

    # Panel C: Exp 3B Real Uninjected Audit Breakdown
    ax = axes[2]
    r3b = exp3["exp3b_real_uninjected_audit"]
    tot = r3b["total_samples"]
    passed_clean = tot - r3b["total_flagged_count"]
    dual_err = r3b["dual_asr_agreed_error_count"]
    single_err = r3b["single_asr_disagreement_count"]
    resolved = r3b["resynth_resolved_count"]
    labels = ["一次通过\n双核验无异常", "双ASR一致判错\n(高置信TTS异常)", "单ASR转写分歧\n(待人工复核)", "重合成后通过\n核验解决"]
    counts = [passed_clean, dual_err, single_err, resolved]
    colors = [PALETTE["green"], PALETTE["red"], PALETTE["amber"], PALETTE["teal"]]
    xb = np.arange(len(labels))
    bars = ax.bar(xb, counts, 0.56, color=colors)
    for b in bars:
        h = int(b.get_height())
        ax.text(b.get_x() + b.get_width() / 2, h + 2.0, f"{h}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    ax.set_xticks(xb)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("样本数 (总计 N=150 真实合成)", fontsize=10)
    ax.set_ylim(0, max(counts) * 1.18)
    ax.set_title("(c) 真实未注入语音独立审计（与 3A 严格分离）", fontsize=11, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.93])
    out_path = out_dir / "p3_fig5_quality_guard_tradeoff.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_fig6_system_and_stress(exp4: Dict[str, Any], out_dir: Path) -> Path:
    """Figure 6: Serial vs Parallel scheduling, 5-module concurrency, and 50-turn stress stability."""
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.6))
    fig.suptitle("方向 04：多模态协同调度、五模块并发资源开销与 50 轮连续稳定性压力测试", fontsize=14, fontweight="bold", y=0.98)

    # Panel A: Serial vs Parallel TTFA + Audio-only vs Multimodal
    ax = axes[0]
    e4c = exp4["exp4c_serial_vs_parallel"]
    cats = ["顺序整句 P50", "并行流水 P50", "顺序整句 P90", "并行流水 P90"]
    vals = [
        e4c["serial"]["e2e_ttfa_p50_ms"],
        e4c["parallel_pipelined"]["e2e_ttfa_p50_ms"],
        e4c["serial"]["e2e_ttfa_p90_ms"],
        e4c["parallel_pipelined"]["e2e_ttfa_p90_ms"],
    ]
    cols = [PALETTE["slate"], PALETTE["teal"], PALETTE["navy"], PALETTE["green"]]
    bars = ax.bar(np.arange(len(cats)), vals, 0.56, color=cols)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + max(vals) * 0.02, f"{b.get_height():.1f}ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(np.arange(len(cats)))
    ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("局部调度 + 首段合成就绪延迟 (ms)", fontsize=10)
    ax.set_ylim(0, max(vals) * 1.22)
    ax.set_title(f"(a) 局部调度与首段就绪延迟 (P50 降幅 {e4c['p50_reduction_pct']}%)", fontsize=10.5, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    # Panel B: Single E vs 5-Module Concurrent (threads=2, 4)
    ax = axes[1]
    e4d = exp4["exp4d_single_vs_5module"]
    groups = ["threads=2\n单模块 E", "threads=2\n五模块并发", "threads=4\n单模块 E", "threads=4\n五模块并发"]
    cpus = [
        e4d["threads_2"]["single_e"]["mean_cpu_pct"],
        e4d["threads_2"]["concurrent_5modules"]["mean_cpu_pct"],
        e4d["threads_4"]["single_e"]["mean_cpu_pct"],
        e4d["threads_4"]["concurrent_5modules"]["mean_cpu_pct"],
    ]
    rtfs = [
        e4d["threads_2"]["single_e"]["rtf_p50"],
        e4d["threads_2"]["concurrent_5modules"]["rtf_p50"],
        e4d["threads_4"]["single_e"]["rtf_p50"],
        e4d["threads_4"]["concurrent_5modules"]["rtf_p50"],
    ]
    xb = np.arange(len(groups))
    b_cpu = ax.bar(xb, cpus, 0.52, color=[PALETTE["blue"], PALETTE["amber"], PALETTE["blue"], PALETTE["amber"]], alpha=0.88, label="进程 CPU 利用率 (%)")
    for b in b_cpu:
        h = b.get_height()
        ax.text(b.get_x() + b.get_width() / 2, h * 0.45, f"{h:.1f}%", ha="center", va="center", fontsize=8.5, fontweight="bold", color="white")
    ax.set_xticks(xb)
    ax.set_xticklabels(groups, fontsize=8.5)
    ax.set_ylabel("CPU 利用率 (%)", fontsize=10, color=PALETTE["blue"])
    ax.set_ylim(0, max(cpus) * 1.28)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax.twinx()
    ax2.plot(xb, rtfs, color=PALETTE["red"], marker="o", lw=2.2, label="E 合成 RTF (P50)")
    for idx, r in enumerate(rtfs):
        ax2.text(xb[idx], r + 0.005, f"RTF {r:.2f}", color=PALETTE["red"], ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax2.set_ylabel("E 模块合成实时率 RTF (P50)", fontsize=10, color=PALETTE["red"])
    ax2.set_ylim(0, max(rtfs) * 1.40 + 0.015)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper left", fontsize=8)
    ax.set_title("(b) 单模块 E vs 五模块代理负载并发开销", fontsize=10.5, fontweight="bold")

    # Panel C: 50-turn stress test latency & RSS
    ax = axes[2]
    e4e = exp4["exp4e_50turn_stress_test"]
    turns = np.arange(1, len(e4e["turn_latencies_ms"]) + 1)
    lats = e4e["turn_latencies_ms"]
    rss = e4e["turn_rss_mb"]
    ax.plot(turns, lats, color=PALETTE["blue"], marker=".", lw=1.6, label="单轮总耗时 (ms)")
    ax.set_xlabel("连续压力测试轮次 (10 会话 × 5 轮)", fontsize=10)
    ax.set_ylabel("单轮响应与播报准备耗时 (ms)", fontsize=10, color=PALETTE["blue"])
    ax.set_ylim(0, max(lats) * 1.35 + 50)
    ax.grid(True, linestyle="--", alpha=0.35)

    ax2 = ax.twinx()
    ax2.plot(turns, rss, color=PALETTE["teal"], lw=2.0, ls="--", label="进程常驻内存 RSS (MB)")
    ax2.set_ylabel("进程 RSS 内存 (MB)", fontsize=10, color=PALETTE["teal"])
    ax2.set_ylim(min(rss) * 0.85, max(rss) * 1.15)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8)
    ax.set_title(f"(c) 50 轮连续回归（MockPlayer {e4e['completed_turns']}/50，RSS+{e4e['rss_growth_mb']:.1f}MB）", fontsize=10.5, fontweight="bold")

    fig.tight_layout(rect=[0.0, 0.02, 1.0, 0.93])
    out_path = out_dir / "p3_fig6_system_and_stress.png"
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)
    return out_path


def generate_all_phase3_figures(out_dir: Path = FIGURES_DIR) -> List[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    exp1 = _load_json(PHASE3_OUT_DIR / "exp1_quantization_and_models.json")
    exp2 = _load_json(PHASE3_OUT_DIR / "exp2_adaptive_and_robustness.json")
    exp3 = _load_json(PHASE3_OUT_DIR / "exp3_quality_guard.json")
    exp4 = _load_json(PHASE3_OUT_DIR / "exp4_system_eval.json")

    paths = [
        plot_fig1_quantization(exp1, out_dir),
        plot_fig2_pareto(exp1, out_dir),
        plot_fig3_acoustic_eq(exp2, out_dir),
        plot_fig4_heatmap_and_corpora(exp2, out_dir),
        plot_fig5_quality_guard(exp3, out_dir),
        plot_fig6_system_and_stress(exp4, out_dir),
    ]
    return paths


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate all 6 Phase 3 Chinese publication figures.")
    parser.add_argument("--out-dir", type=Path, default=FIGURES_DIR)
    args = parser.parse_args(argv)
    paths = generate_all_phase3_figures(args.out_dir)
    for p in paths:
        print(f"Generated figure: {p} ({p.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
