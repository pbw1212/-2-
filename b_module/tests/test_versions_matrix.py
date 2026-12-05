"""版本记录与数据矩阵工具的测试。"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from b_module.emotion import versions
from b_module.tools import data_matrix, model_versions


# ------------------------------------------------------------ 版本记录
def test_describe_file_hashes(tmp_path):
    target = tmp_path / "model.pt"
    target.write_bytes(b"x" * 1024)
    info = model_versions.describe_file(target)
    assert info["size_mb"] == pytest.approx(0.001, abs=0.001)
    assert len(info["sha256"]) == 64


def test_collect_reports_model_version(tmp_path):
    folder = tmp_path / "iic--SenseVoiceSmall" / "snapshots" / "master"
    folder.mkdir(parents=True)
    (folder / "model.pt").write_bytes(b"weights")
    report = model_versions.collect(tmp_path)
    info = report["models"]["iic/SenseVoiceSmall"]
    assert info["available"] is True
    assert info["version"].startswith("iic/SenseVoiceSmall@")
    assert len(info["version"].split("@")[1]) == 12


def test_collect_marks_missing_model(tmp_path):
    report = model_versions.collect(tmp_path)
    assert report["models"]["iic/emotion2vec_plus_base"]["available"] is False


def test_render_markdown_lists_libraries(tmp_path):
    folder = tmp_path / "iic--SenseVoiceSmall" / "snapshots" / "master"
    folder.mkdir(parents=True)
    (folder / "model.pt").write_bytes(b"w")
    md = model_versions.render_markdown(model_versions.collect(tmp_path))
    assert "iic/SenseVoiceSmall" in md
    assert "torch" in md


def test_version_of_reads_registry(tmp_path):
    registry = tmp_path / "versions.json"
    registry.write_text(json.dumps({"models": {
        "iic/SenseVoiceSmall": {"available": True, "version": "iic/SenseVoiceSmall@abcdef123456"},
    }}), encoding="utf-8")
    assert versions.version_of("iic/SenseVoiceSmall", registry) == "iic/SenseVoiceSmall@abcdef123456"
    assert versions.version_of("SenseVoiceSmall", registry) == "iic/SenseVoiceSmall@abcdef123456"
    assert versions.version_of("iic/emotion2vec_plus_base", registry) is None


# ------------------------------------------------------------ 数据矩阵
@pytest.fixture
def fake_results(tmp_path, monkeypatch):
    def write(name, payload):
        (tmp_path / name).write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    write("flow_compare.json", {"backends": {
        "energy": {"summary": {"pauses_ref": 6, "pauses_detected": 6, "recall": 1.0}, "skipped": []},
        "silero": {"summary": {"pauses_ref": 6, "pauses_detected": 6, "recall": 1.0}, "skipped": []},
    }})
    write("real_flow_compare.json", {"backends": {
        "energy": {"summary": {"pauses_ref": 27, "pauses_detected": 101, "recall": 1.0}, "skipped": []},
        "silero": {"summary": {"pauses_ref": 27, "pauses_detected": 63, "recall": 1.0}, "skipped": []},
    }})
    write("flow_offset.json", {"variants": {
        "energy-45": {"start": {"mean_ms": -320.0}, "end": {"mean_ms": 338.0}},
    }})
    write("emotion_compare.json", {"samples": 500, "models": {
        "sensevoice": {"macro_f1": 0.564}, "emotion2vec": {"macro_f1": 0.924},
    }})
    write("c_sim_compare.json", {"configs": {"flow_only": {"summary": {
        "cases": 29, "splits_needed": 4, "splits_correct": 4, "splits_unnecessary": 0,
    }}}})
    monkeypatch.setattr(data_matrix, "RESULTS", tmp_path)
    return tmp_path


def test_matrix_fills_ran_cells(fake_results):
    table = data_matrix.build()
    assert "召回 100%" in table["能量阈值 + 停顿规则"]["第一阶段合成回放"]
    assert "27" in table["能量阈值 + 停顿规则"]["SeniorTalk"]
    assert "0.924" in table["情感模型（SenseVoice / emotion2vec+）"]["ESD 中文子集"]
    assert "4" in table["三种问法策略"]["第一阶段合成回放"]


def test_matrix_marks_waiting_cells(fake_results):
    table = data_matrix.build()
    assert table["能量阈值 + 停顿规则"]["组内 ReSpeaker 实录"].startswith("待跑")
    assert "ReSpeaker" in table["能量阈值 + 停顿规则"]["组内 ReSpeaker 实录"]


def test_matrix_markdown_has_notes(fake_results):
    md = data_matrix.render_markdown(data_matrix.build())
    assert "读法" in md
    assert "不适用" in md


def test_matrix_csv_header(fake_results, tmp_path):
    path = data_matrix.write_csv(data_matrix.build(), tmp_path / "m.csv")
    header = path.read_text(encoding="utf-8-sig").splitlines()[0]
    assert header.startswith("方法,")
