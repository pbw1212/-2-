"""语流分析的命令行：停顿参考与分段对照。

    python -m b_module.flow refs                  # 生成 data/flow/pause_refs.json
    python -m b_module.flow compare               # 能量 vs Silero，写 results/stage2/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .. import paths
from . import annotate, compare


def _cmd_refs(args: argparse.Namespace) -> int:
    data = annotate.build_references()
    out = annotate.write_references(data, Path(args.out) if args.out else annotate.DEFAULT_OUT)
    total = sum(len(case["pauses"]) for case in data["cases"])
    print(f"写出 {out}：{len(data['cases'])} 条用例，{total} 个停顿")
    for case in data["cases"][:5]:
        spans = ", ".join(f"{p['start_ms']:.0f}-{p['end_ms']:.0f}" for p in case["pauses"])
        print(f"  {case['case_id']}（{case['group']}）：{spans} ms")
    return 0


def _cmd_compare(args: argparse.Namespace) -> int:
    config = paths.load_paralinguistic_config()
    references = None
    if args.refs:
        references = annotate.load_references(Path(args.refs))
    report = compare.compare(tuple(args.backends), config=config,
                             tolerance_ms=args.tolerance, references=references)
    out = Path(args.out or (paths.RESULTS_DIR / "stage2" / "flow_compare.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    md = compare.render_markdown(report)
    md_path = out.with_suffix(".md")
    md_path.write_text(md, encoding="utf-8")
    print(md)
    print(f"已写出 {out} 与 {md_path}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.flow")
    sub = parser.add_subparsers(dest="command", required=True)

    refs = sub.add_parser("refs", help="生成句中停顿参考（合成样本按构造）")
    refs.add_argument("--out", default=None)
    refs.set_defaults(func=_cmd_refs)

    cmp_ = sub.add_parser("compare", help="分段方法对照")
    cmp_.add_argument("--backends", nargs="+", default=["energy", "silero"])
    cmp_.add_argument("--tolerance", type=float, default=compare.MATCH_TOLERANCE_MS)
    cmp_.add_argument("--refs", default=None, help="用另一份停顿参考（如 SeniorTalk 轮次）")
    cmp_.add_argument("--out", default=None)
    cmp_.set_defaults(func=_cmd_compare)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
