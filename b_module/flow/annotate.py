"""T9：句中停顿的参考标注（合成样本按构造导出，人工可核对）。

第一阶段的重建音频是按"段 + 插入停顿"拼出来的，所以每段起始时间 ``part_offsets_ms``
与插入长度 ``pause_ms`` 直接给出停顿的精确区间：

    第 i 个停顿 = [offsets[i+1] − pause_ms, offsets[i+1]]

这比人耳标注更准（人耳本来就要在 ±30–50 ms 上犹豫），也不需要麻烦别人。代价是：
**只有合成样本能用这个办法**，真实实录（弱尾音、底噪）仍需人工标，那部分标"待测"。

产物：``data/flow/pause_refs.json``，每条停顿可追溯到用例与音频。
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

from .. import dataset, paths

REFERENCE_SOURCE = "constructed"
DEFAULT_OUT = paths.DATA_DIR / "flow" / "pause_refs.json"


@dataclass(frozen=True)
class PauseRef:
    start_ms: float
    end_ms: float

    @property
    def duration_ms(self) -> float:
        return self.end_ms - self.start_ms

    def to_dict(self) -> Dict[str, float]:
        return {"start_ms": round(self.start_ms, 1), "end_ms": round(self.end_ms, 1)}


def pauses_from_offsets(part_offsets_ms: Sequence[float], pause_ms: float) -> List[PauseRef]:
    """按构造方式还原停顿区间；``pause_ms<=0`` 或只有一段时返回空。"""
    if len(part_offsets_ms) < 2 or pause_ms <= 0:
        return []
    refs: List[PauseRef] = []
    for previous, current in zip(part_offsets_ms, part_offsets_ms[1:]):
        start = current - pause_ms
        if start < previous:  # 元数据自相矛盾时宁可报错，不编数字
            raise ValueError(f"停顿起点早于上一段起点：{start} < {previous}")
        refs.append(PauseRef(start, current))
    return refs


def build_references(
    specs: Iterable[dataset.CaseSpec] | None = None,
    *,
    only_with_pauses: bool = False,
) -> Dict[str, Any]:
    """遍历清单，生成每条用例的停顿参考。"""
    specs = list(specs) if specs is not None else dataset.load_cases()
    cases: List[Dict[str, Any]] = []
    for spec in specs:
        try:
            wav, meta = dataset.latest_rebuild(spec.case_id)
        except FileNotFoundError:
            continue
        refs = pauses_from_offsets(meta["part_offsets_ms"], float(meta["pause_ms"]))
        if only_with_pauses and not refs:
            continue
        cases.append({
            "case_id": spec.case_id,
            "group": spec.group,
            "question_type": spec.question_type,
            "audio": wav.relative_to(paths.REPO_ROOT).as_posix(),
            "sample_rate": meta["sample_rate"],
            "duration_ms": meta["duration_ms"],
            "designed_pause_ms": float(meta["pause_ms"]),
            "pauses": [ref.to_dict() for ref in refs],
        })
    return {"schema_version": 1, "source": REFERENCE_SOURCE,
            "note": "合成样本的停顿由构造已知；真实实录需人工标注后替换",
            "cases": cases}


def write_references(data: Dict[str, Any], path: Path = DEFAULT_OUT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def load_references(path: Path = DEFAULT_OUT) -> Dict[str, Any]:
    if not Path(path).is_file():
        raise FileNotFoundError(f"缺少停顿参考 {path}，先跑 python -m b_module.flow refs")
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reference_pauses(case: Dict[str, Any]) -> List[PauseRef]:
    return [PauseRef(float(p["start_ms"]), float(p["end_ms"])) for p in case.get("pauses", [])]
