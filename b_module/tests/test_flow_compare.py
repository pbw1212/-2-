"""T9/T10：停顿参考与分段对照的测试。"""

from __future__ import annotations

import pytest

from b_module import paths
from b_module.flow import annotate, compare
from b_module.flow.annotate import PauseRef, pauses_from_offsets, reference_pauses
from b_module.flow.segments import Segment


@pytest.fixture(scope="module")
def config():
    return paths.load_paralinguistic_config()


# ------------------------------------------------------------ T9 参考停顿
def test_pauses_from_offsets_reconstructs_inserted_pause():
    refs = pauses_from_offsets([0.0, 2420.0], 1000.0)
    assert refs == [PauseRef(1420.0, 2420.0)]
    assert refs[0].duration_ms == pytest.approx(1000.0)


def test_pauses_from_offsets_handles_multiple_parts():
    refs = pauses_from_offsets([0.0, 1500.0, 3200.0], 500.0)
    assert [r.start_ms for r in refs] == [1000.0, 2700.0]


def test_pauses_from_offsets_without_pause():
    assert pauses_from_offsets([0.0, 2000.0], 0.0) == []
    assert pauses_from_offsets([0.0], 1000.0) == []


def test_pauses_from_offsets_rejects_inconsistent_offsets():
    with pytest.raises(ValueError):
        pauses_from_offsets([0.0, 500.0], 800.0)


def test_build_references_covers_manifest(config):
    data = annotate.build_references()
    assert data["schema_version"] == 1
    assert data["source"] == "constructed"
    assert len(data["cases"]) >= 29
    with_pauses = [c for c in data["cases"] if c["pauses"]]
    assert len(with_pauses) == 6
    for case in data["cases"]:
        assert case["audio"].startswith("b_module/")
        assert case["pauses"] == sorted(case["pauses"], key=lambda p: p["start_ms"])


def test_reference_pauses_parses():
    case = {"pauses": [{"start_ms": 1400, "end_ms": 2400}]}
    assert reference_pauses(case) == [PauseRef(1400.0, 2400.0)]


# ------------------------------------------------------------ T10 对照
def test_match_pauses_pairs_by_center():
    refs = [PauseRef(1000.0, 2000.0)]
    matches, missed, spurious = compare.match_pauses(refs, [(1040.0, 2020.0)], 300.0)
    assert len(matches) == 1
    assert missed == [] and spurious == []


def test_match_pauses_reports_missed_and_spurious():
    refs = [PauseRef(1000.0, 2000.0)]
    matches, missed, spurious = compare.match_pauses(
        refs, [(120.0, 300.0), (5000.0, 5400.0)], 300.0
    )
    assert matches == []
    assert len(missed) == 1
    assert len(spurious) == 2


def test_match_pauses_is_one_to_one():
    refs = [PauseRef(1000.0, 1500.0), PauseRef(1100.0, 1600.0)]
    matches, _, spurious = compare.match_pauses(refs, [(1000.0, 1500.0)], 300.0)
    assert len(matches) == 1
    assert spurious == []


def _case(pauses):
    return {"case_id": "x", "group": "open_pause", "audio": "x.wav",
            "pauses": [{"start_ms": a, "end_ms": b} for a, b in pauses]}


def test_evaluate_case_counts_missed():
    # 只有一段有声：参考停顿没有对应的间隔
    result = compare.evaluate_case(_case([(1000.0, 2000.0)]), [Segment(0, 3000)],
                                   "energy", config=paths.load_paralinguistic_config())
    assert result.refs == 1
    assert result.missed == 1
    assert result.max_det_ms is None


def test_evaluate_case_measures_errors(config):
    segments = [Segment(0, 1000), Segment(2000, 3000)]
    result = compare.evaluate_case(_case([(1000.0, 2000.0)]), segments, "energy", config=config)
    assert result.missed == 0 and result.spurious == 0
    assert result.start_errors == pytest.approx([0.0])
    assert result.end_errors == pytest.approx([0.0])
    assert result.max_pause_abs_error == pytest.approx(0.0)


def test_summarize_reports_quantiles():
    segments = [Segment(0, 1000), Segment(2100, 3000)]
    result = compare.evaluate_case(_case([(1000.0, 2000.0)]), segments, "energy",
                                   config=paths.load_paralinguistic_config())
    summary = compare.summarize([result])
    assert summary["cases"] == 1
    assert summary["recall"] == 1.0
    assert summary["start_abs_error"]["max"] == pytest.approx(0.0)
    assert summary["end_abs_error"]["max"] == pytest.approx(100.0)


def test_render_markdown_contains_tables():
    segments = [Segment(0, 1000), Segment(2000, 3000)]
    result = compare.evaluate_case(_case([(1000.0, 2000.0)]), segments, "energy",
                                   config=paths.load_paralinguistic_config())
    report = {
        "reference_source": "constructed", "tolerance_ms": 300.0, "min_pause_ms": 200.0,
        "backends": {"energy": {"summary": compare.summarize([result]),
                                "cases": [result.to_dict()], "skipped": []}},
    }
    md = compare.render_markdown(report)
    assert "| energy |" in md
    assert "T10" in md
