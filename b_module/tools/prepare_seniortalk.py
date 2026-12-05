"""从 SeniorTalk 里切出"同一说话人、带内部停顿"的轮次（第二、三阶段真实语流样本）。

SeniorTalk 的对话转写格式（制表符分隔）：

    start  end  speaker_id  gender  location  accent  transcription

同一说话人连续几句话之间的间隔，就是我们要量的"句中停顿"。本工具：

1. 解析转写，按说话人切成连续段；
2. 选出内部间隔 ≥ ``--min-gap-ms``、且时长 ≤ ``--max-turn-s`` 的段；
3. 从原始 wav 里裁出该段（前后留 ``--pad-ms``），写成 16 kHz 单声道 wav；
4. 生成 ``manifest.json``：每轮的音频、绝对起止、逐句文本，以及**以转写为准的参考停顿**。

只读原始数据，产物写到 ``--out``（默认 ``.cache/datasets/SeniorTalk/turns``）。
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from b_module import audio, paths

SAMPLE_RATE_HZ = 16_000


@dataclass
class Utterance:
    start_ms: float
    end_ms: float
    speaker: str
    text: str


def parse_transcript(path: Path) -> List[Utterance]:
    """解析一份对话转写；跳过表头与非数值行。"""
    rows: List[Utterance] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) < 7:
            continue
        try:
            start = float(parts[0]) * 1000.0
            end = float(parts[1]) * 1000.0
        except ValueError:
            continue
        rows.append(Utterance(start, end, parts[2].strip(), parts[-1].strip()))
    return rows


def speaker_runs(rows: Sequence[Utterance]) -> List[List[Utterance]]:
    """把相邻的同说话人句子合成一段；换人就断开。"""
    runs: List[List[Utterance]] = []
    for row in rows:
        if runs and runs[-1][-1].speaker == row.speaker:
            runs[-1].append(row)
        else:
            runs.append([row])
    return runs


def gaps_within(run: Sequence[Utterance]) -> List[float]:
    return [b.start_ms - a.end_ms for a, b in zip(run, run[1:])]


def candidate_turns(
    rows: Sequence[Utterance], *, min_gap_ms: float, max_turn_s: float, min_utterances: int = 2
) -> List[Dict[str, Any]]:
    """挑出符合条件的轮次（未裁音频）。"""
    picked: List[Dict[str, Any]] = []
    for run in speaker_runs(rows):
        if len(run) < min_utterances:
            continue
        gaps = gaps_within(run)
        if not gaps or max(gaps) < min_gap_ms:
            continue
        duration = run[-1].end_ms - run[0].start_ms
        if duration > max_turn_s * 1000.0:
            continue
        picked.append({
            "speaker": run[0].speaker,
            "start_ms": run[0].start_ms,
            "end_ms": run[-1].end_ms,
            "gaps_ms": [round(g, 1) for g in gaps],
            "max_gap_ms": round(max(gaps), 1),
            "utterances": [
                {"start_ms": round(u.start_ms, 1), "end_ms": round(u.end_ms, 1), "text": u.text}
                for u in run
            ],
        })
    return picked


def cut_turn(
    samples, *, start_ms: float, end_ms: float, pad_ms: float, out_path: Path
) -> Dict[str, float]:
    """按绝对时间裁一段，前后留 pad；返回**按采样点对齐**的偏移与时长。"""
    total_ms = len(samples) * 1000.0 / SAMPLE_RATE_HZ
    left = max(start_ms - pad_ms, 0.0)
    right = min(end_ms + pad_ms, total_ms)
    a = int(round(left * SAMPLE_RATE_HZ / 1000.0))
    b = int(round(right * SAMPLE_RATE_HZ / 1000.0))
    audio.write_wav(out_path, samples[a:b], SAMPLE_RATE_HZ)
    offset_ms = a * 1000.0 / SAMPLE_RATE_HZ
    return {
        "offset_ms": offset_ms,
        "audio_start_ms": offset_ms,
        "audio_end_ms": b * 1000.0 / SAMPLE_RATE_HZ,
        "duration_ms": (b - a) * 1000.0 / SAMPLE_RATE_HZ,
    }


def build_turns(
    transcript: Path,
    wav: Path,
    out_dir: Path,
    *,
    min_gap_ms: float,
    max_turn_s: float,
    pad_ms: float,
    limit: int,
) -> List[Dict[str, Any]]:
    rows = parse_transcript(transcript)
    picks = candidate_turns(rows, min_gap_ms=min_gap_ms, max_turn_s=max_turn_s)
    if not picks:
        return []
    picks.sort(key=lambda item: item["max_gap_ms"], reverse=True)
    picks = picks[:limit] if limit else picks

    samples, rate = audio.read_wav(wav)
    if rate != SAMPLE_RATE_HZ:
        raise SystemExit(f"采样率不是 16 kHz：{wav} ({rate})")

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = wav.stem.replace("&", "_").replace(" ", "_")
    turns: List[Dict[str, Any]] = []
    for index, pick in enumerate(picks):
        name = f"{stem}__{pick['speaker']}__{int(pick['start_ms'])}_{index:02d}.wav"
        target = out_dir / name
        cut = cut_turn(samples, start_ms=pick["start_ms"], end_ms=pick["end_ms"],
                       pad_ms=pad_ms, out_path=target)
        offset = cut["offset_ms"]
        pauses = []
        for gap in pick["gaps_ms"]:
            # 停顿区间 = 上一句结束 → 下一句开始（裁后坐标）
            pass
        for prev, cur in zip(pick["utterances"], pick["utterances"][1:]):
            pauses.append({
                "start_ms": round(prev["end_ms"] - offset, 1),
                "end_ms": round(cur["start_ms"] - offset, 1),
            })
        try:
            audio_ref = target.relative_to(paths.REPO_ROOT).as_posix()
        except ValueError:  # 输出目录在仓库外（测试或临时目录）
            audio_ref = str(target)
        turns.append({
            "turn_id": f"{stem}__{index:02d}",
            "conversation": wav.name,
            "transcript": transcript.name,
            "speaker": pick["speaker"],
            "audio": audio_ref,
            "audio_duration_ms": round(cut["duration_ms"], 1),
            "turn_start_in_conversation_ms": pick["start_ms"],
            "turn_end_in_conversation_ms": pick["end_ms"],
            "max_gap_ms": pick["max_gap_ms"],
            "utterances": [
                {"start_ms": round(u["start_ms"] - offset, 1),
                 "end_ms": round(u["end_ms"] - offset, 1),
                 "text": u["text"]}
                for u in pick["utterances"]
            ],
            "pauses": pauses,
        })
    return turns


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.tools.prepare_seniortalk")
    parser.add_argument("--transcript", type=Path, required=True)
    parser.add_argument("--wav", type=Path, required=True)
    parser.add_argument("--out", type=Path,
                        default=paths.CACHE_DIR / "datasets" / "SeniorTalk" / "turns")
    parser.add_argument("--min-gap-ms", type=float, default=400.0)
    parser.add_argument("--max-turn-s", type=float, default=25.0)
    parser.add_argument("--pad-ms", type=float, default=300.0)
    parser.add_argument("--limit", type=int, default=10)
    args = parser.parse_args(argv)

    turns = build_turns(args.transcript, args.wav, args.out,
                        min_gap_ms=args.min_gap_ms, max_turn_s=args.max_turn_s,
                        pad_ms=args.pad_ms, limit=args.limit)
    manifest = args.out / "manifest.json"
    existing: List[Dict[str, Any]] = []
    if manifest.is_file():
        existing = json.loads(manifest.read_text(encoding="utf-8")).get("turns", [])
    merged = {t["turn_id"]: t for t in existing}
    for turn in turns:
        merged[turn["turn_id"]] = turn
    manifest.write_text(
        json.dumps({"schema_version": 1, "source": "SeniorTalk dialogue_data",
                    "turns": list(merged.values())}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(f"切出 {len(turns)} 轮 → {args.out}")
    for turn in turns:
        print(f"  {turn['turn_id']}  {turn['audio_duration_ms']:.0f} ms  "
              f"最长间隔 {turn['max_gap_ms']:.0f} ms  {turn['utterances'][0]['text'][:18]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
