"""把 SeniorTalk 切好的轮次清单转成停顿参考（与 :mod:`b_module.flow.annotate` 同格式）。

这样 ``python -m b_module.flow compare --refs <本文件>`` 就能直接跑真实老年语音的对照。

**参考口径**：数据集转写里每句的起止时间（``[start, end]``）就是人工/工具标出的
语音边界，句间间隔即停顿；只保留 ≥ ``--min-pause-ms`` 的间隔（与指标口径一致）。
注意这是"按分段边界"的参考，不是逐帧听辨的结果——报告里要注明。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

from b_module import paths

DEFAULT_MANIFEST = paths.CACHE_DIR / "datasets" / "SeniorTalk" / "turns" / "manifest.json"
DEFAULT_OUT = paths.RESULTS_DIR / "stage2" / "real_pause_refs.json"


def convert(manifest: Dict[str, Any], *, min_pause_ms: float) -> Dict[str, Any]:
    cases: List[Dict[str, Any]] = []
    for turn in manifest.get("turns", []):
        pauses = [p for p in turn.get("pauses", [])
                  if p["end_ms"] - p["start_ms"] >= min_pause_ms]
        cases.append({
            "case_id": turn["turn_id"],
            "group": "seniortalk",
            "question_type": None,
            "audio": turn["audio"],
            "sample_rate": 16000,
            "duration_ms": turn["audio_duration_ms"],
            "designed_pause_ms": turn.get("max_gap_ms"),
            "pauses": pauses,
            "utterances": turn.get("utterances", []),
        })
    return {
        "schema_version": 1,
        "source": "seniortalk-transcript-bounds",
        "note": "停顿由数据集转写里的句子起止时间给出；不是逐帧听辨，弱尾音边界需人工复核",
        "min_pause_ms": min_pause_ms,
        "cases": cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.tools.make_real_refs")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--min-pause-ms", type=float, default=200.0)
    args = parser.parse_args(argv)

    if not args.manifest.is_file():
        raise SystemExit(f"缺少切好的轮次清单 {args.manifest}，先跑 tools/prepare_seniortalk")
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    data = convert(manifest, min_pause_ms=args.min_pause_ms)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    total = sum(len(case["pauses"]) for case in data["cases"])
    with_pause = sum(1 for case in data["cases"] if case["pauses"])
    print(f"写出 {args.out}：{len(data['cases'])} 轮，{with_pause} 轮含停顿，共 {total} 个参考停顿")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
