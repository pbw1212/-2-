"""T16：数据矩阵表（数据集 × 方法），按实际跑过的结果填。

组内方案要求"每个已跑单元格带样本数、配置和结果路径，待跑项标待跑"。
本工具从各对照的 JSON 里读数字，不手填，避免表格与结果脱节。

    python -m b_module.tools.data_matrix
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from b_module import paths

RESULTS = paths.RESULTS_DIR / "stage2"
OUT_MD = RESULTS / "data_matrix.md"
OUT_CSV = RESULTS / "data_matrix.csv"

COLUMNS = ("第一阶段合成回放", "组内 ReSpeaker 实录", "SeniorTalk", "ESD 中文子集")
NOTES = """**读法**：\n\n- “检出”多于“参考”属正常：参考只标句子之间的停顿，句内的自然停顿也会被检出；\n- 停顿参考取数据集转写的句子起止时间，不是人耳听辨；\n- 情感 unknown 按错处理；拆问的“应拆”按设计停顿是否达到 800 ms 判定。"""

ROWS = (
    "能量阈值 + 停顿规则",
    "Silero VAD + 停顿规则",
    "情感模型（SenseVoice / emotion2vec+）",
    "三种问法策略",
)


def _load(name: str) -> Optional[Dict[str, Any]]:
    path = RESULTS / name
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def cell_flow(summary: Optional[Dict[str, Any]], *, label: str) -> str:
    """分段对照的单元格文字。"""
    if not summary:
        return "待跑"
    s = summary["summary"]
    recall = "—" if s["recall"] is None else f"{s['recall']:.0%}"
    return (f"参考停顿 {s['pauses_ref']} 个，检出 {s['pauses_detected']} 个，召回 {recall}\n"
            f"结果：`results/stage2/{label}`")


def build() -> Dict[str, Dict[str, str]]:
    synthetic = _load("flow_compare.json")
    real = _load("real_flow_compare.json")
    offset = _load("flow_offset.json")
    emotion = _load("emotion_compare.json")
    advisory = _load("c_sim_compare.json")

    table: Dict[str, Dict[str, str]] = {row: {col: "不适用" for col in COLUMNS} for row in ROWS}

    # 分段：合成
    for backend, row in (("energy", ROWS[0]), ("silero", ROWS[1])):
        block = synthetic["backends"].get(backend) if synthetic else None
        table[row][COLUMNS[0]] = (cell_flow({"summary": block["summary"]},
                                            label="flow_compare.md")
                                  if block and not block.get("skipped") else "待跑")
        real_block = real["backends"].get(backend) if real else None
        table[row][COLUMNS[2]] = (cell_flow({"summary": real_block["summary"]},
                                            label="real_flow_compare.md")
                                  if real_block and not real_block.get("skipped") else "待跑")
        table[row][COLUMNS[1]] = "待跑（等 ReSpeaker 现场录音）"

    if offset:
        note = (f"偏移：起点 {offset['variants']['energy-45']['start']['mean_ms']:+.0f} ms、"
                f"终点 {offset['variants']['energy-45']['end']['mean_ms']:+.0f} ms（energy-45）\n"
                "结果：`results/stage2/flow_offset.md`")
        table[ROWS[0]][COLUMNS[2]] = table[ROWS[0]][COLUMNS[2]] + "\n" + note

    # 情感
    table[ROWS[2]][COLUMNS[0]] = "不适用（合成音情感单调）"
    table[ROWS[2]][COLUMNS[1]] = "待跑（等有情感标注的实录）"
    table[ROWS[2]][COLUMNS[2]] = "不适用（数据集无情感标签）"
    if emotion:
        models = emotion["models"]
        table[ROWS[2]][COLUMNS[3]] = (
            f"{emotion['samples']} 条测试；宏 F1：emotion2vec {models['emotion2vec']['macro_f1']:.3f}，"
            f"SenseVoice {models['sensevoice']['macro_f1']:.3f}\n"
            "结果：`results/stage2/emotion_compare.json`"
        )
    else:
        table[ROWS[2]][COLUMNS[3]] = "待跑"

    # 问法策略
    if advisory:
        flow_only = advisory["configs"]["flow_only"]["summary"]
        table[ROWS[3]][COLUMNS[0]] = (
            f"{flow_only['cases']} 条回放；应拆 {flow_only['splits_needed']}，"
            f"拆对 {flow_only['splits_correct']}，多拆 {flow_only['splits_unnecessary']}\n"
            "结果：`results/stage2/c_sim_compare.json`"
        )
        table[ROWS[3]][COLUMNS[2]] = "可选（未做）"
    else:
        table[ROWS[3]][COLUMNS[0]] = "待跑"
    table[ROWS[3]][COLUMNS[1]] = "待跑（等现场录音）"
    table[ROWS[3]][COLUMNS[3]] = "不适用"

    return table


def render_markdown(table: Dict[str, Dict[str, str]]) -> str:
    lines = [
        "# 数据矩阵（数据集 × 方法）",
        "",
        "> 已跑单元格带样本数与结果路径；未跑的标「待跑」并注明等什么。",
        "",
        "| 方法 | " + " | ".join(COLUMNS) + " |",
        "| :--- | " + " | ".join(":---" for _ in COLUMNS) + " |",
    ]
    for row in ROWS:
        cells = [table[row][col].replace("\n", "<br>") for col in COLUMNS]
        lines.append(f"| **{row}** | " + " | ".join(cells) + " |")
    lines += ["", NOTES]
    return "\n".join(lines) + "\n"


def write_csv(table: Dict[str, Dict[str, str]], path: Path = OUT_CSV) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.writer(handle)
        writer.writerow(["方法"] + list(COLUMNS))
        for row in ROWS:
            writer.writerow([row] + [table[row][col] for col in COLUMNS])
    return path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.tools.data_matrix")
    parser.add_argument("--md", type=Path, default=OUT_MD)
    parser.add_argument("--csv", type=Path, default=OUT_CSV)
    args = parser.parse_args(argv)

    table = build()
    md = render_markdown(table)
    args.md.parent.mkdir(parents=True, exist_ok=True)
    args.md.write_text(md, encoding="utf-8")
    write_csv(table, args.csv)
    print(md)
    print(f"已写出 {args.md} 与 {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())



