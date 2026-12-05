"""T11：情感对照指标与 ESD 清单工具的测试（不跑模型）。"""

from __future__ import annotations

import json

import pytest

from b_module.emotion import compare
from b_module.tools import prepare_esd


# ------------------------------------------------------------ 指标
def test_confusion_matrix_shape():
    matrix = compare.confusion_matrix([("happy", "happy"), ("sad", "unknown")])
    assert set(matrix) == set(compare.LABELS)
    assert matrix["happy"]["happy"] == 1
    assert matrix["sad"]["unknown"] == 1


def test_unknown_counts_as_miss():
    # 4 条：happy 对、happy 猜 unknown、sad 对、sad 猜 neutral
    pairs = [("happy", "happy"), ("happy", "unknown"), ("sad", "sad"), ("sad", "neutral")]
    summary = compare.summarize(pairs)
    assert summary["samples"] == 4
    assert summary["per_class"]["happy"]["recall"] == 0.5
    assert summary["per_class"]["sad"]["recall"] == 0.5
    assert summary["unknown_ratio"] == 0.25
    assert summary["accuracy"] == 0.5


def test_perfect_predictions():
    pairs = [(label, label) for label in compare.LABELS]
    summary = compare.summarize(pairs)
    assert summary["macro_f1"] == 1.0
    assert summary["accuracy"] == 1.0
    assert summary["unknown_ratio"] == 0.0


def test_unknown_prediction_is_not_a_class():
    summary = compare.summarize([("sad", "unknown")])
    # unknown 不算单独类别：sad 的 precision 分母为 0
    assert summary["per_class"]["sad"]["precision"] == 0.0
    assert summary["per_class"]["sad"]["recall"] == 0.0


def test_all_wrong_predictions():
    pairs = [("happy", "sad"), ("sad", "angry"), ("angry", "neutral"), ("neutral", "happy")]
    summary = compare.summarize(pairs)
    assert summary["accuracy"] == 0.0
    assert summary["macro_f1"] == 0.0


# ------------------------------------------------------------ ESD 清单
def make_tree(root):
    for speaker in ("0015", "0016"):
        for emotion in ("Happy", "Surprise"):
            folder = root / speaker / emotion
            folder.mkdir(parents=True)
            for i in range(3):
                (folder / f"{speaker}_{i:06d}.wav").write_bytes(b"RIFF")
    return root


def test_scan_maps_surprise_to_unknown(tmp_path):
    root = make_tree(tmp_path)
    rows = prepare_esd.scan(root, ("0016",), per_emotion=2, seed=1)
    assert len(rows) == 4
    labels = {row["esd_emotion"]: row["gold_emotion"] for row in rows}
    assert labels == {"Happy": "happy", "Surprise": "unknown"}


def test_scan_is_reproducible(tmp_path):
    root = make_tree(tmp_path)
    a = prepare_esd.scan(root, ("0016",), per_emotion=2, seed=7)
    b = prepare_esd.scan(root, ("0016",), per_emotion=2, seed=7)
    assert [r["utt_id"] for r in a] == [r["utt_id"] for r in b]


def test_prepare_esd_cli_writes_split(tmp_path, capsys):
    root = make_tree(tmp_path)
    out = tmp_path / "manifest.json"
    code = prepare_esd.main(["--root", str(root), "--out", str(out),
                             "--per-emotion", "1"])
    assert code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["dev_speakers"][0] == "0011"
    assert set(data) >= {"dev", "test", "note"}
