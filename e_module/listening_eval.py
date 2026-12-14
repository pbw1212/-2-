"""Blind listening-test pack generator and scorer for Phase 3 speaking-style comparison."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.io import wavfile

from e_module.benchmark_sets import MULTI_FIELD_CONFIRM_SAMPLES
from e_module.clear_speech import simulate_elderly_clinic_channel
from e_module.config import OUTPUTS_DIR
from e_module.tts_backends import create_tts_engine
from e_module.tts_common import _save_normalized_int16_wav

STYLES = ("default", "slow_uniform", "field_protected")
CONDITIONS = ("clean", "clinic_noise")


def _align_rms(wav: np.ndarray, target_rms: float = 0.14) -> Tuple[np.ndarray, float]:
    """Align non-silent speech RMS so clean/noisy clips play at matched perceived loudness."""
    x = wav.astype(np.float32, copy=True)
    if x.size == 0:
        return x, -99.0
    peak = float(np.max(np.abs(x)))
    if peak > 1e-5:
        active = x[np.abs(x) > 0.01 * peak]
        if active.size == 0:
            active = x
        rms = float(np.sqrt(np.mean(np.square(active.astype(np.float64))) + 1e-12))
        if rms > 1e-5:
            x = x * (target_rms / rms)
        new_peak = float(np.max(np.abs(x)))
        if new_peak > 0.92:
            x = x * (0.92 / new_peak)
    final_rms = float(np.sqrt(np.mean(np.square(x.astype(np.float64))) + 1e-12))
    rms_dbfs = round(20.0 * float(np.log10(max(final_rms, 1e-9))), 2)
    return x.astype(np.float32), rms_dbfs


def _build_blind_html(clips: List[Dict[str, Any]]) -> str:
    clips_json = json.dumps(clips, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>离线复诊播报 · 去标签盲听对照评估表</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Microsoft YaHei", sans-serif; margin: 24px; background: #f4f7f9; color: #162430; line-height: 1.5; }}
    .wrap {{ max-width: 900px; margin: 0 auto; }}
    .card {{ background: #fff; border: 1px solid #d8e2ec; border-radius: 10px; padding: 16px 18px; margin-bottom: 14px; }}
    .guide {{ background: #f0f6fc; border: 1px solid #c5d9ec; border-radius: 10px; padding: 14px 18px; margin-bottom: 16px; font-size: 14px; }}
    h1 {{ font-size: 21px; margin: 0 0 8px 0; color: #00467A; }}
    .muted {{ color: #5a6b7b; font-size: 13px; }}
    label {{ font-weight: 600; font-size: 14px; display: block; margin-top: 8px; }}
    input[type="text"], select {{ width: 100%; padding: 8px 10px; margin-top: 4px; border: 1px solid #cbd5df; border-radius: 6px; font-size: 14px; box-sizing: border-box; }}
    button {{ padding: 10px 18px; border: 0; border-radius: 8px; background: #005DA2; color: #fff; font-weight: 600; cursor: pointer; font-size: 14px; }}
    audio {{ width: 100%; margin: 8px 0; }}
    .warn {{ color: #9a5b00; font-size: 13px; margin-top: 8px; display: none; }}
    .meta-row {{ display: flex; justify-content: space-between; align-items: center; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>老年适老播报盲听对照表（去标签 · 响度对齐）</h1>
    <div class="guide">
      <strong>测试说明：</strong>共 <span id="clipCountHint">12</span> 段打乱顺序的语音，包含安静与多种真实背景声学条件。请佩戴耳机或以固定外放音量逐条收听，尽量仅听 1–2 遍后写出听清的关键信息（如科室、医生、日期时段、天数或药名），并按 1–5 分评价自然清晰程度。完成后点击页面底部按钮导出 JSON 结果。
    </div>
    <div class="card">
      <label>听者编号 / 昵称：</label>
      <input type="text" id="listenerId" placeholder="例如 L01" />
      <label>听者人群分组：</label>
      <select id="cohort">
        <option value="teammate_pilot">组员及同龄初测（teammate_pilot）</option>
        <option value="elderly">老年听者（elderly）</option>
        <option value="other">其他受试者（other）</option>
      </select>
    </div>
    <div id="clips"></div>
    <div class="card">
      <button id="exportBtn">导出评分 JSON</button>
      <div class="warn" id="exportWarn"></div>
    </div>
  </div>
  <script>
    const CLIPS = {clips_json};
    document.getElementById("clipCountHint").textContent = String(CLIPS.length);
    const root = document.getElementById("clips");
    const playCounts = {{}};
    CLIPS.forEach((c, idx) => {{
      playCounts[c.clip_id] = 0;
      const condText = c.condition === "clean" ? "安静环境" : (c.condition === "clinic_noise" ? "诊室背景噪声" : c.condition);
      const div = document.createElement("div");
      div.className = "card";
      div.innerHTML = `
        <div class="meta-row">
          <div><strong>音频 #${{idx + 1}}</strong>（编号：<code>${{c.clip_id}}</code> · 声学条件：${{condText}}）</div>
          <span class="muted" id="cnt_${{c.clip_id}}">已播放 0 次</span>
        </div>
        <audio controls src="clips/${{c.filename}}" id="aud_${{c.clip_id}}"></audio>
        <label>听辨复述出的关键字段（用空格或逗号隔开）：</label>
        <input type="text" id="recall_${{c.clip_id}}" placeholder="例如：康复科 张医生 12月5日 下午两点半" />
        <label>自然度评分（1=很难听清，5=非常自然清晰）：</label>
        <select id="nat_${{c.clip_id}}">
          <option value="5">5 分（非常自然清晰）</option>
          <option value="4" selected>4 分（比较自然清晰）</option>
          <option value="3">3 分（一般）</option>
          <option value="2">2 分（较生硬或含糊）</option>
          <option value="1">1 分（很难听清）</option>
        </select>
      `;
      root.appendChild(div);
      const aud = document.getElementById("aud_" + c.clip_id);
      aud.addEventListener("play", () => {{
        playCounts[c.clip_id] += 1;
        document.getElementById("cnt_" + c.clip_id).textContent = `已播放 ${{playCounts[c.clip_id]}} 次`;
      }});
    }});

    document.getElementById("exportBtn").addEventListener("click", () => {{
      const listenerId = document.getElementById("listenerId").value.trim() || "listener_anon";
      const cohort = document.getElementById("cohort").value;
      const missing = CLIPS.filter(c => !document.getElementById("recall_" + c.clip_id).value.trim()).map(c => c.clip_id);
      const warn = document.getElementById("exportWarn");
      if (missing.length > 0) {{
        warn.style.display = "block";
        warn.textContent = `提示：以下音频尚未填写复述字段（${{missing.join(", ")}}），已按空值一并导出。`;
      }} else {{
        warn.style.display = "none";
      }}
      const responses = CLIPS.map(c => ({{
        clip_id: c.clip_id,
        recalled_text: document.getElementById("recall_" + c.clip_id).value.trim(),
        naturalness: Number(document.getElementById("nat_" + c.clip_id).value),
        play_count: playCounts[c.clip_id]
      }}));
      const payload = {{ listener_id: listenerId, cohort, submitted_at: new Date().toISOString(), responses }};
      const blob = new Blob([JSON.stringify(payload, null, 2)], {{ type: "application/json" }});
      const a = document.createElement("a");
      a.href = URL.createObjectURL(blob);
      a.download = `listening_response_${{listenerId}}.json`;
      a.click();
    }});
  </script>
</body>
</html>
"""


def generate_listening_pack(
    backend: str = "matcha_vocos",
    out_dir: Path = OUTPUTS_DIR / "listening_pack",
    threads: int = 2,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Generate a Latin-square rotated, loudness-matched blind listening evaluation pack."""
    out_dir = Path(out_dir)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)

    engine = create_tts_engine(backend=backend, num_threads=threads)
    engine.warmup()

    # Use first 6 multi-field confirm samples with balanced style rotation across (clean, clinic_noise)
    selected_samples = MULTI_FIELD_CONFIRM_SAMPLES[:6]
    raw_entries: List[Dict[str, Any]] = []
    temp_dir = out_dir / "_tmp_synth"
    temp_dir.mkdir(parents=True, exist_ok=True)

    for s_idx, sp in enumerate(selected_samples):
        for cond_idx, cond in enumerate(CONDITIONS):
            # Latin-square rotation: all 3 styles appear equally without playing same sentence 6x in a row
            style = STYLES[(s_idx + cond_idx) % len(STYLES)]
            raw_wav = temp_dir / f"{sp.sample_id}_{style}.wav"
            engine.synthesize(
                sp.text,
                raw_wav,
                mode="tn_psp_ec",
                action=sp.action,
                cacheable=False,
                use_cache=False,
                clear_speech=(style == "field_protected"),
                trim_silence=(style == "field_protected"),
                speech_hints=sp.speech_hints,
                speaking_style=style,
            )
            sr, pcm = wavfile.read(str(raw_wav))
            wav_f, _ = _align_rms(pcm.astype(np.float32) / 32768.0, target_rms=0.14)
            if cond == "clinic_noise":
                wav_f = simulate_elderly_clinic_channel(wav_f, sr=sr, snr_db=14.0, lpf_hz=3400.0, seed=seed + s_idx)
            wav_f, rms_dbfs = _align_rms(wav_f, target_rms=0.14)

            raw_entries.append(
                {
                    "sample_id": sp.sample_id,
                    "text": sp.text,
                    "target_fields": list(sp.target_fields),
                    "style": style,
                    "condition": cond,
                    "sr": sr,
                    "rms_dbfs": rms_dbfs,
                    "duration_s": round(float(len(wav_f) / sr), 3),
                    "wav": wav_f,
                }
            )

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(raw_entries)).tolist()

    key_records: List[Dict[str, Any]] = []
    public_clips: List[Dict[str, Any]] = []
    for idx, perm_idx in enumerate(order, start=1):
        entry = raw_entries[perm_idx]
        clip_id = f"clip_{idx:02d}"
        filename = f"{clip_id}.wav"
        _save_normalized_int16_wav(entry["wav"], clips_dir / filename, entry["sr"], preserve_level=True)
        key_records.append(
            {
                "clip_id": clip_id,
                "filename": filename,
                "sample_id": entry["sample_id"],
                "backend": backend,
                "style": entry["style"],
                "condition": entry["condition"],
                "rms_dbfs": entry["rms_dbfs"],
                "duration_s": entry["duration_s"],
                "target_fields": entry["target_fields"],
                "reference_text": entry["text"],
            }
        )
        public_clips.append(
            {
                "clip_id": clip_id,
                "filename": filename,
                "condition": entry["condition"],
            }
        )

    # Clean temp raw wavs
    for p in temp_dir.glob("*.wav"):
        p.unlink()
    temp_dir.rmdir()

    key_path = out_dir / "answer_key.json"
    key_path.write_text(json.dumps({"backend": backend, "clips": key_records}, ensure_ascii=False, indent=2), encoding="utf-8")

    html_path = out_dir / "index.html"
    html_path.write_text(_build_blind_html(public_clips), encoding="utf-8")

    csv_path = out_dir / "listening_sheet.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["clip_id", "condition", "listener_id", "cohort", "recalled_text", "naturalness_1_to_5"])
        for c in public_clips:
            writer.writerow([c["clip_id"], c["condition"], "", "teammate_pilot", "", ""])

    guide_path = out_dir / "README_听测说明.md"
    guide_path.write_text(
        "\n".join(
            [
                "# 离线复诊播报 · 去标签盲听实验说明",
                "",
                f"- **合成后端**：`{backend}`（共 {len(public_clips)} 段音频，覆盖 6 句多字段确认句 × 2 种声学条件）",
                "- **盲听设计**：采用拉丁方轮换（`default` / `slow_uniform` / `field_protected` 各占 4 段，安静与 14 dB 模拟门诊噪声各半），随机打乱播放顺序，文件名与页面隐藏全部策略标签。",
                "- **响度对齐**：所有片段统一对齐至有效语音 RMS 0.14（防削波保存），避免音量差异干扰清晰度评价。",
                "",
                "## 操作流程",
                "1. 打开同目录 `index.html`（或本地静态服务访问），填写听者编号与人群分组（`teammate_pilot` / `elderly`）。",
                "2. 逐条收听后填写复述出的关键字段并给出 1–5 分自然度评分，点击底部 **导出评分 JSON**。",
                "3. 收集全部受试者的 JSON 文件后，执行以下命令自动计算分组字段复述正确率、自然度均值/标准差与高频听错字段：",
                "",
                "```bash",
                "conda run -n speech-e python e_module/listening_eval.py --score listening_response_*.json --key e_module/outputs/listening_pack/answer_key.json",
                "```",
                "",
            ]
        ),
        encoding="utf-8",
    )

    return {
        "backend": backend,
        "clip_count": len(public_clips),
        "out_dir": str(out_dir),
        "html_path": str(html_path),
        "answer_key_path": str(key_path),
        "csv_path": str(csv_path),
        "guide_path": str(guide_path),
    }


def score_listening_responses(response_paths: List[Path], key_path: Path) -> Dict[str, Any]:
    """Score exported JSON listening sheets against answer_key.json, split by cohort/style/condition."""
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    by_clip = {c["clip_id"]: c for c in key_data["clips"]}

    agg: Dict[str, Dict[str, Any]] = {}
    listeners: List[str] = []
    missed_counter: Counter[str] = Counter()

    for rp in response_paths:
        doc = json.loads(rp.read_text(encoding="utf-8"))
        listeners.append(str(doc.get("listener_id") or rp.stem))
        cohort = doc.get("cohort", "teammate_pilot")
        for item in doc.get("responses", []):
            cid = item.get("clip_id")
            if cid not in by_clip:
                continue
            meta = by_clip[cid]
            recalled = str(item.get("recalled_text") or "")
            nat = float(item.get("naturalness", 0))
            targets = meta["target_fields"]
            hits = 0
            missed: List[str] = []
            for tf in targets:
                if tf in recalled:
                    hits += 1
                else:
                    missed.append(tf)
                    missed_counter[tf] += 1
            bucket_key = f"{cohort}|{meta['condition']}|{meta['style']}"
            b = agg.setdefault(
                bucket_key,
                {
                    "cohort": cohort,
                    "condition": meta["condition"],
                    "style": meta["style"],
                    "clips": 0,
                    "target_total": 0,
                    "target_hits": 0,
                    "nat_scores": [],
                    "missed": Counter(),
                },
            )
            b["clips"] += 1
            b["target_total"] += len(targets)
            b["target_hits"] += hits
            b["nat_scores"].append(nat)
            b["missed"].update(missed)

    summary = []
    for k in sorted(agg):
        b = agg[k]
        scores = np.asarray(b["nat_scores"], dtype=np.float64)
        summary.append(
            {
                "cohort": b["cohort"],
                "condition": b["condition"],
                "style": b["style"],
                "clips": b["clips"],
                "field_recall_accuracy": round(b["target_hits"] / max(b["target_total"], 1), 4),
                "target_hits": b["target_hits"],
                "target_total": b["target_total"],
                "naturalness_mos": round(float(np.mean(scores)), 3),
                "naturalness_mos_std": round(float(np.std(scores)), 3),
                "top_missed_fields": [{"field": f, "misses": c} for f, c in b["missed"].most_common(5)],
            }
        )
    return {
        "backend": key_data.get("backend"),
        "listener_count": len(listeners),
        "listeners": listeners,
        "top_missed_fields": [{"field": f, "misses": c} for f, c in missed_counter.most_common(10)],
        "summary": summary,
    }


def generate_phase3_listening_pack(
    out_dir: Path = OUTPUTS_DIR / "phase3" / "listening_pack_phase3",
    threads: int = 2,
    seed: int = 2026,
) -> Dict[str, Any]:
    """Generate a 24-clip Latin-square blind listening pack comparing default / fixed / adaptive styles."""
    from e_module.adaptive_speech import AdaptiveSpeechController, SemanticContext, UserProfile
    from e_module.exp_phase3_adaptive_speech import _sample_env_noise_clip, _synth_from_plan
    from e_module.phase3_datasets import load_noise_manifest, load_phase3_datasets, mix_noise_from_pool

    out_dir = Path(out_dir)
    clips_dir = out_dir / "clips"
    clips_dir.mkdir(parents=True, exist_ok=True)
    temp_dir = out_dir / "_tmp_p3"
    temp_dir.mkdir(parents=True, exist_ok=True)

    datasets = load_phase3_datasets(auto_prepare=False)
    noise_manifest = load_noise_manifest(auto_prepare=False)
    selected = [s for s in datasets["clinic_medical"] if s.tier == 2][:8]

    styles = ("default", "fixed_clear_speech", "adaptive_clear_speech")
    conditions = (
        ("clean", "white_noise", None, "安静环境"),
        ("multi_talker_10dB", "multi_talker", 10.0, "多人交谈背景 (10 dB)"),
        ("public_indoor_5dB", "public_indoor", 5.0, "公共室内嘈杂环境 (5 dB)"),
    )

    engine = create_tts_engine(backend="matcha_vocos", num_threads=threads)
    engine.warmup()
    ctrl = AdaptiveSpeechController()
    user_p = UserProfile(profile_id="blind_eval")

    raw_entries: List[Dict[str, Any]] = []
    for s_idx, sp in enumerate(selected):
        for c_idx, (cond_id, env_type, snr_db, cond_zh) in enumerate(conditions):
            style = styles[(s_idx + c_idx) % len(styles)]
            env_prof = _sample_env_noise_clip(env_type, snr_db, noise_manifest, seed=seed + s_idx)
            if style == "adaptive_clear_speech":
                kf = (sp.speech_hints or {}).get("key_fields", []) if isinstance(sp.speech_hints, dict) else []
                sem = SemanticContext(
                    reply_type="correction_restate" if sp.has_correction else "multi_field_confirm",
                    tier=2,
                    key_fields=kf,
                    corrected_fields=list(sp.corrected_fields),
                    has_negation=bool(sp.negation_terms),
                    char_count=len(sp.text),
                )
                plan = ctrl.decide(env_prof, user_p, sem)
                wav_clean = _synth_from_plan(engine, sp, sem, plan, env_prof, temp_dir)
                sr = engine.sample_rate
            else:
                raw_w = temp_dir / f"{sp.sample_id}_{style}.wav"
                engine.synthesize(
                    sp.text,
                    raw_w,
                    mode="tn_psp_ec",
                    action=sp.action,
                    cacheable=False,
                    use_cache=False,
                    clear_speech=(style == "fixed_clear_speech"),
                    trim_silence=(style == "fixed_clear_speech"),
                    speech_hints=sp.speech_hints,
                    speaking_style="field_protected" if style == "fixed_clear_speech" else "default",
                )
                sr, pcm = wavfile.read(str(raw_w))
                wav_clean = pcm.astype(np.float32) / 32768.0

            wav_aligned, _ = _align_rms(wav_clean, target_rms=0.14)
            if snr_db is not None:
                wav_aligned = mix_noise_from_pool(wav_aligned, sr, env_type, snr_db, seed=seed + s_idx, noise_manifest=noise_manifest)
            wav_aligned, rms_dbfs = _align_rms(wav_aligned, target_rms=0.14)
            raw_entries.append(
                {
                    "sample_id": sp.sample_id,
                    "text": sp.text,
                    "target_fields": list(sp.target_fields),
                    "style": style,
                    "condition": cond_id,
                    "condition_zh": cond_zh,
                    "sr": sr,
                    "rms_dbfs": rms_dbfs,
                    "duration_s": round(float(len(wav_aligned) / sr), 3),
                    "wav": wav_aligned,
                }
            )

    rng = np.random.default_rng(seed)
    order = rng.permutation(len(raw_entries)).tolist()
    key_records: List[Dict[str, Any]] = []
    public_clips: List[Dict[str, Any]] = []
    for idx, perm_idx in enumerate(order, start=1):
        entry = raw_entries[perm_idx]
        cid = f"p3_clip_{idx:02d}"
        fname = f"{cid}.wav"
        _save_normalized_int16_wav(entry["wav"], clips_dir / fname, entry["sr"], preserve_level=True)
        key_records.append(
            {
                "clip_id": cid,
                "filename": fname,
                "sample_id": entry["sample_id"],
                "backend": "matcha_vocos",
                "style": entry["style"],
                "condition": entry["condition"],
                "rms_dbfs": entry["rms_dbfs"],
                "duration_s": entry["duration_s"],
                "target_fields": entry["target_fields"],
                "reference_text": entry["text"],
            }
        )
        public_clips.append({"clip_id": cid, "filename": fname, "condition": entry["condition_zh"]})

    for p in temp_dir.glob("*.wav"):
        p.unlink()
    temp_dir.rmdir()

    key_path = out_dir / "answer_key.json"
    key_path.write_text(json.dumps({"backend": "matcha_vocos", "phase": 3, "clips": key_records}, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path = out_dir / "index.html"
    html_path.write_text(_build_blind_html(public_clips), encoding="utf-8")
    return {
        "clip_count": len(public_clips),
        "out_dir": str(out_dir),
        "html_path": str(html_path),
        "answer_key_path": str(key_path),
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or score Phase 3 blind listening tests.")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--phase3", action="store_true", help="Generate extended 24-clip Phase 3 listening pack")
    parser.add_argument("--score", nargs="*", type=Path, default=[])
    parser.add_argument("--backend", choices=("tacotron2", "matcha_vocos", "vits_aishell3"), default="matcha_vocos")
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "listening_pack")
    parser.add_argument("--key", type=Path, default=OUTPUTS_DIR / "listening_pack" / "answer_key.json")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)

    if args.phase3:
        info = generate_phase3_listening_pack(threads=args.threads)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    if args.generate:
        info = generate_listening_pack(backend=args.backend, out_dir=args.out_dir, threads=args.threads)
        print(json.dumps(info, ensure_ascii=False, indent=2))
        return 0
    if args.score:
        res = score_listening_responses(args.score, args.key)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0
    parser.print_help()
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
