"""使用固定问答库比较分词和检索策略，在开发集校准阈值。"""

import argparse
import json
from itertools import product
from pathlib import Path

from .faq import LEXICAL_RETRIEVERS, STAGE2_SEGMENTERS, FaqIndex, retrieval_status
from .nlu import load_data, normalize


# The two scorers use different scales. Both grids include a zero margin.
THRESHOLD_GRID = {
    "tfidf": ([n / 100 for n in range(5, 85, 5)], [n / 100 for n in range(0, 19, 3)]),
    "bm25": ([n / 2 for n in range(1, 31)], [n / 4 for n in range(0, 13)]),
}
STAGE2_GRID = {
    **THRESHOLD_GRID,
    "bm25": ([n / 2 for n in range(1, 97)], THRESHOLD_GRID["bm25"][1]),
    "edit": ([n / 100 for n in range(10, 101, 5)], THRESHOLD_GRID["tfidf"][1]),
    "pinyin": ([n / 100 for n in range(20, 101)], [n / 1000 for n in range(0, 31, 5)]),
}
LEXICAL_METHODS = tuple(product(STAGE2_SEGMENTERS, LEXICAL_RETRIEVERS))


def validate_cases(entries, splits, replay_cases):
    if set(splits) != {"development", "test"} or not all(splits.values()):
        raise ValueError("评测数据需包含非空的 development 和 test")
    faq_ids = {entry["faq_id"] for entry in entries}
    seen = {
        normalize(question)[0].lower()
        for entry in entries
        for question in [entry["question"], *entry["variants"]]
    }
    replay_keys = {normalize(case["text"])[0].lower() for case in replay_cases}
    for split, cases in splits.items():
        for case in cases:
            key = normalize(case["text"])[0].lower()
            if not key or key in seen or (split == "test" and key in replay_keys):
                raise ValueError(f"评测问句为空或与入库问句、其他样例或回放重复：{case['text']}")
            if case["faq_id"] is not None and case["faq_id"] not in faq_ids:
                raise ValueError(f"未知 FAQ 标注：{case['faq_id']}")
            seen.add(key)


def measure(cases, min_score, min_margin):
    summary = {
        "total": len(cases),
        "in_scope": 0,
        "top1_correct": 0,
        "answered": 0,
        "answered_correct": 0,
        "wrong_answers": 0,
        "out_of_scope": 0,
        "out_of_scope_rejected": 0,
    }
    details = []
    for case, ranked in cases:
        expected = case["faq_id"]
        top_id, score = ranked[0] if ranked else (None, 0.0)
        status = retrieval_status(ranked, min_score, min_margin)
        answered = status == "ok"
        correct = expected is not None and score > 0 and top_id == expected
        summary["in_scope"] += expected is not None
        summary["top1_correct"] += correct
        summary["answered"] += answered
        summary["answered_correct"] += answered and correct
        summary["wrong_answers"] += answered and not correct
        summary["out_of_scope"] += expected is None
        summary["out_of_scope_rejected"] += expected is None and not answered
        details.append({
            "text": case["text"],
            "expected_faq_id": expected,
            "top_faq_id": top_id if score > 0 else None,
            "score": round(score, 4),
            "status": status,
        })
    return summary, details


def matches_replay(expected, ranked, min_score, min_margin):
    status = retrieval_status(ranked, min_score, min_margin)
    return status == expected["status"] and (
        status != "ok" or ranked[0][0] == expected["faq_id"]
    )


def answer_quality(summary):
    return (
        summary["answered_correct"] + summary["out_of_scope_rejected"],
        -summary["wrong_answers"],
        summary["answered_correct"],
    )


def calibrate(cases, regression, retriever, *, grid=THRESHOLD_GRID):
    def calibration_quality(thresholds):
        min_score, min_margin = thresholds
        summary, _ = measure(cases, min_score, min_margin)
        return (*answer_quality(summary), -min_score, -min_margin)

    eligible = [
        (min_score, min_margin)
        for min_score, min_margin in product(*grid[retriever])
        if all(matches_replay(expected, ranked, min_score, min_margin) for expected, ranked in regression)
    ]
    if not eligible:
        raise ValueError(f"{retriever} 的参数网格无解，无法保留第一阶段 FAQ 回放结果")
    return max(eligible, key=calibration_quality)


def fit_index(index, cases, replay_cases=(), *, grid=THRESHOLD_GRID):
    development = [(case, index.rank(case["text"])) for case in cases]
    regression = [(case["expected"], index.rank(case["text"])) for case in replay_cases]
    method = "pinyin" if index.pinyin_assist else index.retriever
    min_score, min_margin = calibrate(development, regression, method, grid=grid)
    dev_summary, _ = measure(development, min_score, min_margin)
    return {"min_score": min_score, "min_margin": min_margin, "development": dev_summary}


def evaluate_index(index, cases, fitted, *, with_details):
    test = [(case, index.rank(case["text"])) for case in cases]
    test_summary, details = measure(test, fitted["min_score"], fitted["min_margin"])
    default_summary, _ = measure(test, index.min_score, index.min_margin)
    result = {
        **fitted,
        "test": test_summary,
        "default_test": {
            "min_score": index.min_score,
            "min_margin": index.min_margin,
            **default_summary,
        },
    }
    if with_details:
        result["test_details"] = details
    return result


def evaluate(entries, splits, replay_cases, segmenter, *, with_details=False):
    results = {}
    for retriever in LEXICAL_RETRIEVERS:
        index = FaqIndex(entries, retriever=retriever, segmenter=segmenter)
        fitted = fit_index(index, splits["development"], replay_cases)
        results[retriever] = evaluate_index(index, splits["test"], fitted, with_details=with_details)
    return results


def fit_stage2(entries, development, pkuseg_model):
    lexical = {}
    for segmenter, retriever in LEXICAL_METHODS:
        index = FaqIndex(entries, segmenter=segmenter, retriever=retriever, pkuseg_model=pkuseg_model)
        lexical[(segmenter, retriever)] = (
            index, fit_index(index, development, grid=STAGE2_GRID),
        )

    best_segmenter, best_retriever = max(
        lexical,
        key=lambda method: (
            *answer_quality(lexical[method][1]["development"]),
            lexical[method][1]["development"]["top1_correct"],
        ),
    )
    best_key = f"{best_segmenter}/{best_retriever}"
    _, best_fitted = lexical[(best_segmenter, best_retriever)]
    edit = FaqIndex(entries, retriever="edit")
    pinyin = FaqIndex(
        entries, segmenter=best_segmenter, retriever=best_retriever, pinyin_assist=True,
        pkuseg_model=pkuseg_model, lexical_min_score=best_fitted["min_score"],
    )
    methods = {f"{segmenter}/{retriever}": fitted for (segmenter, retriever), fitted in lexical.items()}
    methods["edit"] = (edit, fit_index(edit, development, grid=STAGE2_GRID))
    methods[f"{best_key}+pinyin"] = (pinyin, fit_index(pinyin, development, grid=STAGE2_GRID))
    return best_key, methods


def evaluate_stage2(entries, splits, pkuseg_model, *, with_details=False):
    best_key, methods = fit_stage2(entries, splits["development"], pkuseg_model)
    return {
        "pinyin_base": best_key,
        "results": {
            name: evaluate_index(index, splits["test"], fitted, with_details=with_details)
            for name, (index, fitted) in methods.items()
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--segmenter", choices=("builtin", "jieba", "both", "stage2"), default="builtin")
    parser.add_argument("--pkuseg-model", type=Path, help="本地 PKUSEG 医药模型目录")
    parser.add_argument("--data", type=Path, help="阶段二自定义 development/test 问句 JSON")
    parser.add_argument("--plan", action="store_true", help="仅列出阶段二对照配置")
    parser.add_argument("--details", action="store_true", help="同时输出每条留出问句的首选和状态")
    args = parser.parse_args()
    stage2 = args.segmenter == "stage2"
    if not stage2 and (args.plan or args.pkuseg_model or args.data):
        parser.error("--plan、--pkuseg-model 和 --data 仅适用于 --segmenter stage2")
    if args.plan:
        methods = [f"{segmenter}/{retriever}" for segmenter, retriever in LEXICAL_METHODS]
        print(json.dumps([*methods, "edit", "best_on_development+pinyin"], indent=2))
        return
    if stage2 and args.pkuseg_model is None:
        parser.error("--segmenter stage2 需要通过 --pkuseg-model 指定医药模型目录")

    try:
        entries = load_data("faq.json")
        splits = json.loads(args.data.read_text(encoding="utf-8-sig")) if args.data else load_data("faq_eval.json")
        replay_cases = [
            case for case in load_data("replay.json")["cases"] if case["expected"]["intent"] == "faq"
        ]
        validate_cases(entries, splits, replay_cases)
        if stage2:
            output = evaluate_stage2(entries, splits, args.pkuseg_model, with_details=args.details)
        elif args.segmenter == "both":
            output = {
                segmenter: evaluate(entries, splits, replay_cases, segmenter, with_details=args.details)
                for segmenter in ("builtin", "jieba")
            }
        else:
            output = evaluate(entries, splits, replay_cases, args.segmenter, with_details=args.details)
    except (ImportError, ValueError, OSError) as exc:
        parser.error(str(exc))

    print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
