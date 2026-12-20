"""C 的模拟接收端（T12）：读 ``PARALINGUISTIC_RESULT``，决定下一问怎么问。

组内方案允许"用 C 的模拟接收端或实际接口"演示拆问，这里就是那个接收端。
它**不实现对话状态机**，只回答一个问题：拿着本轮线索，下一句该用哪种问法。

三种配置（对应 B 方案里的问法对照）：

* ``fixed``：不管线索，永远问"科室、日期和时段"一句；
* ``flow_only``：只看语流（长停顿 → 拆开；语速慢 → 重述）；
* ``flow_emotion``：在 ``flow_only`` 之上，再用高置信负向情感触发重述。

注意：**三条配置都在 C 侧按原始线索重新判断**，不直接吃 B 给的 ``interaction_hint``，
这样三者的差别才是"策略差别"，而不是"B 内部规则差别"。
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

from . import paths

CONFIGS = ("fixed", "flow_only", "flow_emotion")
BELOW_PAR = "below_par"
ACTIONS = ("combined", "split_first", "split_second", "restate")


@dataclass(frozen=True)
class Question:
    text: str
    info_points: Tuple[str, ...]

    @property
    def point_count(self) -> int:
        return len(self.info_points)


QUESTIONS: Dict[str, Question] = {
    "combined": Question("请问要复诊的科室、日期和时段？", ("科室", "日期", "时段")),
    "split_first": Question("请问要复诊哪个科室？", ("科室",)),
    "split_second": Question("那想约哪一天、上午还是下午？", ("日期", "时段")),
    "restate": Question("请慢慢说：您主要想复诊哪个科室？", ("科室",)),
}


@dataclass(frozen=True)
class Decision:
    action: str
    question: Question
    used_clue: bool
    reason: str
    needs_second_turn: bool = False

    def to_dict(self) -> Dict[str, Any]:
        return {
            "action": self.action,
            "question": self.question.text,
            "info_points": list(self.question.info_points),
            "used_clue": self.used_clue,
            "reason": self.reason,
            "second_turn": QUESTIONS["split_second"].text if self.needs_second_turn else None,
        }


def _payload(payload: Mapping[str, Any]) -> Mapping[str, Any]:
    return payload


def decide(payload: Mapping[str, Any], config: str, thresholds: Mapping[str, Any]) -> Decision:
    """按指定配置给出下一问。"""
    if config not in CONFIGS:
        raise ValueError(f"未知问法配置：{config!r}（可选 {CONFIGS}）")
    if config == "fixed":
        return Decision("combined", QUESTIONS["combined"], False, "固定问法，不用本轮线索")

    pause = payload.get("pause_ms_max")
    rate = payload.get("speech_rate_chars_per_s")
    split_ms = float(thresholds["split_pause_ms"])
    if pause is not None and float(pause) >= split_ms:
        return Decision(
            "split_first", QUESTIONS["split_first"], True,
            f"最长停顿 {float(pause):.0f} ms ≥ {split_ms:.0f} ms",
            needs_second_turn=True,
        )

    rate_floor = float(thresholds["restate_rate_chars_per_s"])
    min_chars = int(thresholds.get("rate_min_chars", 4))
    char_count = int(payload.get("detail", {}).get("char_count") or 0)
    if rate is not None and float(rate) < rate_floor and char_count >= min_chars:
        return Decision("restate", QUESTIONS["restate"], True,
                        f"语速 {float(rate):.1f} 字/秒 < {rate_floor:.1f}")

    if config == "flow_emotion":
        emotion = payload.get("emotion") or {}
        label = emotion.get("label")
        score = emotion.get("score")
        floor = float(thresholds.get("emotion_min_score", 0.6))
        min_speech = float(thresholds.get("emotion_min_speech_ms", 300.0))
        speech_ms = float(payload.get("speech_ms") or 0.0)
        if (speech_ms >= min_speech and label in set(thresholds.get("restate_emotions", ("sad", "angry")))
                and score is not None and float(score) >= floor):
            return Decision("restate", QUESTIONS["restate"], True,
                            f"情感 {label} 置信 {float(score):.2f} ≥ {floor:.2f}")

    return Decision("combined", QUESTIONS["combined"], False, "未触发拆问或重述")


@dataclass
class CaseOutcome:
    case_id: str
    config: str
    decision: Decision
    needs_split: bool

    @property
    def did_split(self) -> bool:
        return self.decision.action == "split_first"

    @property
    def turns(self) -> int:
        return 2 if self.needs_second_turn else 1

    @property
    def info_points_total(self) -> int:
        return self.decision.question.point_count + (2 if self.needs_second_turn else 0)

    @property
    def needs_second_turn(self) -> bool:
        return self.decision.needs_second_turn

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "config": self.config,
            "needs_split": self.needs_split,
            "did_split": self.did_split,
            "turns": self.turns,
            "info_points_total": self.info_points_total,
            **self.decision.to_dict(),
        }


def case_id_of(event: Mapping[str, Any]) -> str:
    """优先用批量回放写在 detail 里的 case_id，其次退回 turn_id。"""
    detail = event.get("payload", {}).get("detail") or {}
    return str(detail.get("case_id") or event.get("turn_id"))


def replay(
    results: Iterable[Mapping[str, Any]],
    config: str,
    *,
    thresholds: Mapping[str, Any],
    needs_split: Mapping[str, bool],
) -> List[CaseOutcome]:
    """对一批轮次结果跑一种问法配置。"""
    outcomes: List[CaseOutcome] = []
    for event in results:
        payload = event["payload"]
        if payload.get("status") != "ok":
            continue
        case_id = case_id_of(event)
        decision = decide(payload, config, thresholds)
        outcomes.append(CaseOutcome(case_id=case_id, config=config, decision=decision,
                                    needs_split=bool(needs_split.get(case_id, False))))
    return outcomes


def summarize(outcomes: Sequence[CaseOutcome]) -> Dict[str, Any]:
    total = len(outcomes)
    splits = sum(1 for o in outcomes if o.did_split)
    needed = sum(1 for o in outcomes if o.needs_split)
    correct = sum(1 for o in outcomes if o.did_split and o.needs_split)
    unnecessary = sum(1 for o in outcomes if o.did_split and not o.needs_split)
    missed = sum(1 for o in outcomes if o.needs_split and not o.did_split)
    turns = sum(o.turns for o in outcomes)
    points = sum(o.info_points_total for o in outcomes)
    first_questions = total
    return {
        "cases": total,
        "splits": splits,
        "splits_needed": needed,
        "splits_correct": correct,
        "splits_unnecessary": unnecessary,
        "splits_missed": missed,
        "turns": turns,
        "extra_turns": turns - total,
        "info_points": points,
        "info_points_per_question": round(points / first_questions, 2) if first_questions else None,
    }


def compare(
    results: Iterable[Mapping[str, Any]],
    *,
    thresholds: Mapping[str, Any],
    needs_split: Mapping[str, bool],
    configs: Sequence[str] = CONFIGS,
) -> Dict[str, Any]:
    """三种问法策略的对照报告。"""
    results = list(results)
    report: Dict[str, Any] = {"configs": {}, "thresholds": dict(thresholds)}
    for config in configs:
        outcomes = replay(results, config, thresholds=thresholds, needs_split=needs_split)
        report["configs"][config] = {
            "summary": summarize(outcomes),
            "cases": [o.to_dict() for o in outcomes],
        }
    return report


def render_markdown(report: Dict[str, Any]) -> str:
    lines = [
        "# T12 三种问法策略对照（C 模拟接收端）",
        "",
        "> C 侧按原始线索重新判断；`fixed` 不看线索，`flow_only` 只看语流，"
        "`flow_emotion` 再加高置信负向情感。",
        "",
        "| 配置 | 用例 | 拆问次数 | 应拆 | 拆对 | 不该拆却拆 | 该拆没拆 | 总轮次 | 多问轮次 | 每问信息点 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for config, block in report["configs"].items():
        s = block["summary"]
        lines.append(
            f"| {config} | {s['cases']} | {s['splits']} | {s['splits_needed']} | "
            f"{s['splits_correct']} | {s['splits_unnecessary']} | {s['splits_missed']} | "
            f"{s['turns']} | {s['extra_turns']} | {s['info_points_per_question']} |"
        )
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------ 命令行
def load_turns(path: Path) -> Dict[str, Any]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"缺少批量回放结果 {path}，先跑 python -m b_module.tools.run_batch")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cmd_compare(args: argparse.Namespace) -> int:
    data = load_turns(args.turns)
    thresholds = paths.load_paralinguistic_config()["advisory"]
    report = compare(data["turns"], thresholds=thresholds,
                     needs_split=data["cases"], configs=tuple(args.configs))
    report["meta"] = data.get("meta", {})
    out = Path(args.out or (paths.RESULTS_DIR / "stage2" / "c_sim_compare.json"))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    md = render_markdown(report)
    out.with_suffix(".md").write_text(md, encoding="utf-8")
    print(md)
    print(f"已写出 {out} 与 {out.with_suffix('.md')}")
    return 0


def _cmd_demo(args: argparse.Namespace) -> int:
    data = load_turns(args.turns)
    thresholds = paths.load_paralinguistic_config()["advisory"]
    for event in data["turns"]:
        if case_id_of(event) != args.case:
            continue
        payload = event["payload"]
        print(f"用例 {args.case}：最长停顿 {payload.get('pause_ms_max')} ms，"
              f"语速 {payload.get('speech_rate_chars_per_s')} 字/秒，"
              f"情感 {payload.get('emotion')}")
        print(f"B 给出的提示：{payload.get('interaction_hint')}"
              f"（{payload.get('detail', {}).get('interaction_reason')}）")
        for config in args.configs:
            decision = decide(payload, config, thresholds)
            print(f"\n[{config}] 用本轮线索={decision.used_clue}  依据={decision.reason}")
            print(f"  下一问：{decision.question.text}"
                  f"（{decision.question.point_count} 个信息点）")
            if decision.needs_second_turn:
                print(f"  第二轮：{QUESTIONS['split_second'].text}")
        return 0
    print(f"结果里没有 {args.case}", file=sys.stderr)
    return 1


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.c_sim")
    sub = parser.add_subparsers(dest="command", required=True)

    cmp_ = sub.add_parser("compare", help="三种问法策略对照")
    cmp_.add_argument("--turns", type=Path,
                      default=paths.RESULTS_DIR / "stage2" / "all_turns.json")
    cmp_.add_argument("--configs", nargs="+", default=list(CONFIGS))
    cmp_.add_argument("--out", default=None)
    cmp_.set_defaults(func=_cmd_compare)

    demo = sub.add_parser("demo", help="单条用例的拆问演示（答辩用）")
    demo.add_argument("--turns", type=Path,
                      default=paths.RESULTS_DIR / "stage2" / "all_turns.json")
    demo.add_argument("--case", default="dev_01")
    demo.add_argument("--configs", nargs="+", default=list(CONFIGS))
    demo.set_defaults(func=_cmd_demo)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
