"""Blind listening-test pack generator and scorer for Phase 3 speaking-style comparison."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from scipy.io import wavfile

from e_module.benchmark_sets import MULTI_FIELD_CONFIRM_SAMPLES
from e_module.clear_speech import simulate_elderly_clinic_channel
from e_module.config import OUTPUTS_DIR
from e_module.tts_backends import create_tts_engine
from e_module.tts_engine import _save_normalized_int16_wav

STYLES = ("default", "slow_uniform", "field_protected")
CONDITIONS = ("clean", "clinic_noise")


def _build_blind_html(clips: List[Dict[str, Any]]) -> str:
    clips_json = json.dumps(clips, ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>离线复诊播报 · 盲听对照评估表</title>
  <style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", sans-serif; margin: 24px; background: #f6f8fa; color: #1b2733; }}
    .wrap {{ max-width: 900px; margin: 0 auto; }}
    .card {{ background: #fff; border: 1px solid #d8e1e8; border-radius: 10px; padding: 16px; margin-bottom: 14px; }}
    h1 {{ font-size: 21px; margin-bottom: 6px; }}
    .muted {{ color: #5b6b7a; font-size: 13px; }}
    label {{ font-weight: 600; font-size: 14px; display: block; margin-top: 8px; }}
    input[type="text"], select {{ width: 100%; padding: 8px; margin-top: 4px; border: 1px solid #cbd5df; border-radius: 6px; font-size: 14px; }}
    button {{ padding: 10px 16px; border: 0; border-radius: 8px; background: #185abc; color: #fff; font-weight: 600; cursor: pointer; font-size: 14px; }}
    audio {{ width: 100%; margin: 8px 0; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>老年适老播报盲听对照表（无模型/风格标签）</h1>
    <p class="muted">请按顺序播放每段音频，在不知道版本的情况下复述您听到的关键字段（如科室、医生、日期时段、持续天数或药名），并给出 1–5 分自然度评分。</p>
    <div class="card">
      <label>听者编号 / 昵称：</label>
      <input type="text" id="listenerId" placeholder="例如 L01" />
      <label>听者人群分组：</label>
      <select id="cohort">
        <option value="teammate_pilot">组员初测（teammate_pilot）</option>
        <option value="elderly">老年听者（elderly）</option>
        <option value="other">其他受试者（other）</option>
      </select>
    </div>
    <div id="clips"></div>
    <button id="exportBtn">导出评分 JSON</button>
  </div>
  <script>
    const CLIPS = {clips_json};
    const root = document.getElementById("clips");
    CLIPS.forEach((c, idx) => {{
      const div = document.createElement("div");
      div.className = "card";
      div.innerHTML = `
        <div><strong>音频 #${{idx + 1}}</strong>（编号：<code>${{c.clip_id}}</code> · 声学条件：${{c.condition === "clean" ? "安静环境" : "诊室背景噪声"}}）</div>
        <audio controls src="clips/${{c.filename}}"></audio>
        <label>听辨复述出的关键字段（用空格或逗号隔开）：</label>
        <input type="text" id="recall_${{c.clip_id}}" placeholder="例如：康复科 张医生 12月5日 下午两点半" />
        <label>自然度评分（1=很生硬，5=清晰自然）：</label>
        <select id="nat_${{c.clip_id}}">
          <option value="5">5 分（非常自然清晰）</option>
          <option value="4" selected>4 分（比较自然）</option>
          <option value="3">3 分（一般）</option>
          <option value="2">2 分（较生硬）</option>
          <option value="1">1 分（很难听清）</option>
        </select>
      `;
      root.appendChild(div);
    }});

    document.getElementById("exportBtn").addEventListener("click", () => {{
      const listenerId = document.getElementById("listenerId").value.trim() || "listener_anon";
      const cohort = document.getElementById("cohort").value;
      const responses = CLIPS.map(c => ({{
        clip_id: c.clip_id,
        recalled_text: document.getElementById("recall_" + c.clip_id).value.trim(),
        naturalness: Number(document.getElementById("nat_" + c.clip_id).value)
      }}));
      const payload = {{ listener_id: listenerId, cohort, responses }};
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
            wav_f = pcm.astype(np.float32) / 32768.0
            if cond == "clinic_noise":
                wav_f = simulate_elderly_clinic_channel(wav_f, sr=sr, snr_db=14.0, lpf_hz=3400.0, seed=seed + s_idx)

            raw_entries.append(
                {
                    "sample_id": sp.sample_id,
                    "text": sp.text,
                    "target_fields": list(sp.target_fields),
                    "style": style,
                    "condition": cond,
                    "sr": sr,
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
        _save_normalized_int16_wav(entry["wav"], clips_dir / filename, entry["sr"])
        key_records.append(
            {
                "clip_id": clip_id,
                "filename": filename,
                "sample_id": entry["sample_id"],
                "backend": backend,
                "style": entry["style"],
                "condition": entry["condition"],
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

    return {
        "backend": backend,
        "clip_count": len(public_clips),
        "out_dir": str(out_dir),
        "html_path": str(html_path),
        "answer_key_path": str(key_path),
        "csv_path": str(csv_path),
    }


def score_listening_responses(response_paths: List[Path], key_path: Path) -> Dict[str, Any]:
    """Score exported JSON listening sheets against answer_key.json, split by cohort/style/condition."""
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    by_clip = {c["clip_id"]: c for c in key_data["clips"]}

    agg: Dict[str, Dict[str, Any]] = {}
    for rp in response_paths:
        doc = json.loads(rp.read_text(encoding="utf-8"))
        cohort = doc.get("cohort", "teammate_pilot")
        for item in doc.get("responses", []):
            cid = item.get("clip_id")
            if cid not in by_clip:
                continue
            meta = by_clip[cid]
            recalled = str(item.get("recalled_text") or "")
            nat = float(item.get("naturalness", 0))
            targets = meta["target_fields"]
            hits = sum(1 for tf in targets if tf in recalled)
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
                },
            )
            b["clips"] += 1
            b["target_total"] += len(targets)
            b["target_hits"] += hits
            b["nat_scores"].append(nat)

    summary = []
    for k in sorted(agg):
        b = agg[k]
        summary.append(
            {
                "cohort": b["cohort"],
                "condition": b["condition"],
                "style": b["style"],
                "clips": b["clips"],
                "field_recall_accuracy": round(b["target_hits"] / max(b["target_total"], 1), 4),
                "target_hits": b["target_hits"],
                "target_total": b["target_total"],
                "naturalness_mos": round(float(np.mean(b["nat_scores"])), 3),
            }
        )
    return {"backend": key_data.get("backend"), "summary": summary}


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Generate or score Phase 3 blind listening tests.")
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--score", nargs="*", type=Path, default=[])
    parser.add_argument("--backend", choices=("tacotron2", "matcha_vocos", "vits_aishell3"), default="matcha_vocos")
    parser.add_argument("--out-dir", type=Path, default=OUTPUTS_DIR / "listening_pack")
    parser.add_argument("--key", type=Path, default=OUTPUTS_DIR / "listening_pack" / "answer_key.json")
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args(argv)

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
