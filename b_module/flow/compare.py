"""T10：分段方法对照（能量阈值 vs Silero VAD）。

同一批音频、同一份停顿参考、同一套合并规则与匹配容差，只换后端：

* 匹配：检测到的停顿与参考停顿按中心距离配对（默认 300 ms），一对一；
* **最长停顿绝对误差**：每例 |检测最长停顿 − 参考最长停顿|；
* **边界偏差**：配对上的停顿，起/止时间差（带符号，另报绝对值分位数）；
* **漏检**：参考里有、检测没有；**误检**：检测有、参考没有。

参考来自 :mod:`b_module.flow.annotate`（合成样本按构造已知）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .. import audio, paths
from .annotate import PauseRef, load_references, reference_pauses
from .metrics import pause_intervals
from .segments import Segment, detect

MATCH_TOLERANCE_MS = 300.0

SOURCE_LABELS = {
    "constructed": "合成样本按构造已知",
    "seniortalk-transcript-bounds": "SeniorTalk 转写句界（非听辨，仅作召回参考）",
}


@dataclass
class CaseResult:
    case_id: str
    group: str
    backend: str
    detected_pauses: List[Tuple[float, float]]
    max_ref_ms: Optional[float]
    max_det_ms: Optional[float]
    start_errors: List[float] = field(default_factory=list)
    end_errors: List[float] = field(default_factory=list)
    missed: int = 0
    spurious: int = 0
    refs: int = 0

    @property
    def max_pause_abs_error(self) -> Optional[float]:
        if self.max_ref_ms is None or self.max_det_ms is None:
            return None
        return abs(self.max_det_ms - self.max_ref_ms)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "group": self.group,
            "backend": self.backend,
            "refs": self.refs,
            "detected": [{"start_ms": round(a, 1), "end_ms": round(b, 1)}
                         for a, b in self.detected_pauses],
            "max_ref_ms": None if self.max_ref_ms is None else round(self.max_ref_ms, 1),
            "max_det_ms": None if self.max_det_ms is None else round(self.max_det_ms, 1),
            "max_pause_abs_error": None if self.max_pause_abs_error is None
            else round(self.max_pause_abs_error, 1),
            "start_errors": [round(v, 1) for v in self.start_errors],
            "end_errors": [round(v, 1) for v in self.end_errors],
            "missed": self.missed,
            "spurious": self.spurious,
        }


def match_pauses(
    refs: Sequence[PauseRef],
    detected: Sequence[Tuple[float, float]],
    tolerance_ms: float = MATCH_TOLERANCE_MS,
) -> Tuple[List[Tuple[PauseRef, Tuple[float, float]]], List[PauseRef], List[Tuple[float, float]]]:
    """按中心距离一对一配对；返回 ``(配对, 漏检的参考, 误检的检测)``。"""
    unmatched = list(detected)
    matches: List[Tuple[PauseRef, Tuple[float, float]]] = []
    missed: List[PauseRef] = []

    for ref in refs:
        ref_center = (ref.start_ms + ref.end_ms) / 2.0
        best_index, best_distance = None, tolerance_ms
        for index, (start, end) in enumerate(unmatched):
            distance = abs((start + end) / 2.0 - ref_center)
            if distance <= best_distance:
                best_index, best_distance = index, distance
        if best_index is None:
            missed.append(ref)
        else:
            matches.append((ref, unmatched.pop(best_index)))
    return matches, missed, unmatched


def evaluate_case(
    case: Dict[str, Any],
    segments: Sequence[Segment],
    backend: str,
    *,
    config: Dict[str, Any],
    tolerance_ms: float = MATCH_TOLERANCE_MS,
) -> CaseResult:
    refs = reference_pauses(case)
    detected = pause_intervals(segments, float(config["flow"]["min_pause_ms"]))
    matches, missed, spurious = match_pauses(refs, detected, tolerance_ms)

    result = CaseResult(
        case_id=str(case["case_id"]),
        group=str(case.get("group", "")),
        backend=backend,
        detected_pauses=[(round(a, 1), round(b, 1)) for a, b in detected],
        max_ref_ms=max((r.duration_ms for r in refs), default=None),
        max_det_ms=max((b - a for a, b in detected), default=None),
        missed=len(missed),
        spurious=len(spurious),
        refs=len(refs),
    )
    for ref, (start, end) in matches:
        result.start_errors.append(start - ref.start_ms)
        result.end_errors.append(end - ref.end_ms)
    return result


def _quantiles(values: Sequence[float]) -> Dict[str, Optional[float]]:
    if not values:
        return {"mean": None, "p50": None, "p90": None, "max": None}
    ordered = sorted(values)
    return {
        "mean": round(mean(ordered), 1),
        "p50": round(float(np.percentile(ordered, 50)), 1),
        "p90": round(float(np.percentile(ordered, 90)), 1),
        "max": round(ordered[-1], 1),
    }


def summarize(results: Iterable[CaseResult]) -> Dict[str, Any]:
    results = list(results)
    start_abs = [abs(v) for r in results for v in r.start_errors]
    end_abs = [abs(v) for r in results for v in r.end_errors]
    max_errors = [v for r in results if (v := r.max_pause_abs_error) is not None]
    matched = sum(len(r.start_errors) for r in results)
    refs = sum(r.refs for r in results)
    return {
        "cases": len(results),
        "pauses_ref": refs,
        "pauses_detected": sum(len(r.detected_pauses) for r in results),
        "matched": matched,
        "missed": sum(r.missed for r in results),
        "spurious": sum(r.spurious for r in results),
        "recall": round(matched / refs, 3) if refs else None,
        "max_pause_abs_error": _quantiles(max_errors),
        "start_abs_error": _quantiles(start_abs),
        "end_abs_error": _quantiles(end_abs),
    }


def load_case_audio(case: Dict[str, Any]) -> np.ndarray:
    wav = Path(case["audio"])
    if not wav.is_absolute():
        wav = paths.REPO_ROOT / wav
    samples, rate = audio.read_wav(wav)
    if rate != 16_000:
        samples = audio.resample_linear(samples, rate, 16_000)
    return samples


def compare(
    backends: Sequence[str] = ("energy", "silero"),
    *,
    config: Dict[str, Any],
    tolerance_ms: float = MATCH_TOLERANCE_MS,
    references: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """跑完整对照，返回可直接落盘的报告。"""
    references = references or load_references()
    cases = references["cases"]
    report: Dict[str, Any] = {
        "reference_source": references.get("source"),
        "tolerance_ms": tolerance_ms,
        "min_pause_ms": config["flow"]["min_pause_ms"],
        "backends": {},
    }
    for backend in backends:
        results: List[CaseResult] = []
        skipped: List[str] = []
        for case in cases:
            samples = load_case_audio(case)
            try:
                segments = detect(samples, 16_000, backend, config=config)
            except RuntimeError as exc:
                skipped.append(f"{case['case_id']}: {exc}")
                continue
            results.append(evaluate_case(case, segments, backend,
                                         config=config, tolerance_ms=tolerance_ms))
        report["backends"][backend] = {
            "summary": summarize(results),
            "cases": [r.to_dict() for r in results],
            "skipped": skipped,
        }
    return report


def render_markdown(report: Dict[str, Any]) -> str:
    source = report["reference_source"]
    label = SOURCE_LABELS.get(source, source)
    lines = [
        "# T10 分段方法对照（能量阈值 vs Silero VAD）",
        "",
        f"- 停顿参考来源：`{source}`（{label}）",
        f"- 匹配容差：{report['tolerance_ms']:.0f} ms；停顿最小长度：{report['min_pause_ms']:.0f} ms",
        "",
        "| 后端 | 用例 | 参考停顿 | 检出 | 匹配 | 漏检 | 误检 | 召回 |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for backend, block in report["backends"].items():
        s = block["summary"]
        lines.append(
            f"| {backend} | {s['cases']} | {s['pauses_ref']} | {s['pauses_detected']} "
            f"| {s['matched']} | {s['missed']} | {s['spurious']} | "
            f"{'—' if s['recall'] is None else f'{s['recall']:.0%}'} |"
        )
    lines += [
        "",
        "## 误差（毫秒）",
        "",
        "| 后端 | 最长停顿绝对误差 mean / p90 / max | 起点偏差 mean / p90 | 终点偏差 mean / p90 |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for backend, block in report["backends"].items():
        s = block["summary"]
        def fmt(q: Dict[str, Optional[float]]) -> str:
            if q["mean"] is None:
                return "—"
            return f"{q['mean']} / {q['p90']} / {q['max']}"
        def fmt2(q: Dict[str, Optional[float]]) -> str:
            return "—" if q["mean"] is None else f"{q['mean']} / {q['p90']}"
        lines.append(f"| {backend} | {fmt(s['max_pause_abs_error'])} | "
                     f"{fmt2(s['start_abs_error'])} | {fmt2(s['end_abs_error'])} |")
    if any(block["skipped"] for block in report["backends"].values()):
        lines += ["", "## 跳过的用例", ""]
        for backend, block in report["backends"].items():
            for row in block["skipped"]:
                lines.append(f"- {backend}：{row}")
    return "\n".join(lines) + "\n"
