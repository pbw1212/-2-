"""T11：情感模型对照（SenseVoiceSmall vs emotion2vec+ base）。

口径（照组内方案）：

* 两只模型映射到同一套四类（happy / sad / angry / neutral），另加 unknown；
* **unknown 按漏分计**——预测 unknown 一律算错，不单列成一类；
* 报宏平均 F1、混淆矩阵、unknown 占比；
* 说话人划分：开发集 0011–0015（调阈值用，本次不参与），测试集 0016–0020。

ESD 是 44.1 kHz，读入后重采样到 16 kHz 再送模型。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import numpy as np

from b_module import audio, paths
from b_module.emotion import analyze

LABELS = ("happy", "sad", "angry", "neutral")
MANIFEST = paths.RESULTS_DIR / "stage2" / "esd_manifest.json"
OUT = paths.RESULTS_DIR / "stage2" / "emotion_compare.json"


def load_manifest(path: Path = MANIFEST) -> Dict[str, Any]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"缺少 {path}，先跑 python -m b_module.tools.prepare_esd")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def load_clip(entry: Dict[str, Any]) -> np.ndarray:
    wav = Path(entry["audio"])
    if not wav.is_absolute():
        wav = paths.REPO_ROOT / wav
    samples, rate = audio.read_wav(wav)
    if rate != 16_000:
        samples = audio.resample_linear(samples, rate, 16_000)
    return samples


def confusion_matrix(pairs: Sequence[tuple[str, str]]) -> Dict[str, Dict[str, int]]:
    """行是真值（四类），列是预测（四类 + unknown）。"""
    matrix = {gold: {pred: 0 for pred in LABELS + ("unknown",)} for gold in LABELS}
    for gold, pred in pairs:
        if gold not in LABELS:
            continue
        matrix[gold][pred if pred in LABELS or pred == "unknown" else "unknown"] += 1
    return matrix


def per_class_scores(matrix: Dict[str, Dict[str, int]], label: str) -> Dict[str, float]:
    tp = matrix[label][label]
    predicted = sum(matrix[gold][label] for gold in LABELS)
    actual = sum(matrix[label].values())
    precision = tp / predicted if predicted else 0.0
    recall = tp / actual if actual else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4)}


def summarize(pairs: Sequence[tuple[str, str]]) -> Dict[str, Any]:
    matrix = confusion_matrix(pairs)
    scores = {label: per_class_scores(matrix, label) for label in LABELS}
    macro = sum(s["f1"] for s in scores.values()) / len(LABELS)
    total = sum(sum(row.values()) for row in matrix.values())
    unknown = sum(row["unknown"] for row in matrix.values())
    return {
        "samples": total,
        "accuracy": round(sum(matrix[l][l] for l in LABELS) / total, 4) if total else None,
        "macro_f1": round(macro, 4),
        "per_class": scores,
        "unknown_ratio": round(unknown / total, 4) if total else None,
        "confusion": matrix,
    }


def evaluate(entries: Iterable[Dict[str, Any]], backend: str, config: Dict[str, Any]) -> Dict[str, Any]:
    pairs: List[tuple[str, str]] = []
    errors: List[Dict[str, Any]] = []
    for entry in entries:
        samples = load_clip(entry)
        result = analyze(samples, 16_000, backend, config)
        pairs.append((entry["gold_emotion"], result.label))
        if result.label != entry["gold_emotion"]:
            errors.append({"utt_id": entry["utt_id"], "speaker": entry["speaker"],
                           "gold": entry["gold_emotion"], "pred": result.label})
    report = summarize(pairs)
    report["errors"] = errors[:20]
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.emotion.compare")
    parser.add_argument("--manifest", type=Path, default=MANIFEST)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument("--limit", type=int, default=0, help="只跑前 N 条（调试用）")
    args = parser.parse_args(argv)

    data = load_manifest(args.manifest)
    entries = data[args.split]
    if args.limit:
        entries = entries[: args.limit]
    config = paths.load_paralinguistic_config()

    report: Dict[str, Any] = {
        "split": args.split,
        "speakers": data.get(f"{args.split}_speakers"),
        "samples": len(entries),
        "models": {},
    }
    for backend in ("sensevoice", "emotion2vec"):
        report["models"][backend] = evaluate(entries, backend, config)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"# T11 情感模型对照（{args.split} 集，{len(entries)} 条）\n")
    print("| 模型 | 宏 F1 | 准确率 | unknown 占比 |" + "".join(f" {l} F1 |" for l in LABELS))
    print("| :--- | ---: | ---: | ---: |" + " ---: |" * len(LABELS))
    for backend, block in report["models"].items():
        row = (f"| {backend} | {block['macro_f1']:.3f} | {block['accuracy']:.3f} "
               f"| {block['unknown_ratio']:.3f} |")
        row += "".join(f" {block['per_class'][l]['f1']:.3f} |" for l in LABELS)
        print(row)
    print(f"\n已写出 {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
