"""板端耗时工具的测试（纯统计部分，不跑模型）。"""

from __future__ import annotations

import pytest

from b_module.emotion.backends import resolve_model_path
from b_module.emotion.versions import version_of
from b_module.tools.board_bench import percentiles


def test_percentiles_basic():
    stats = percentiles([10.0, 20.0, 30.0, 40.0, 50.0])
    assert stats["n"] == 5
    assert stats["p50"] == pytest.approx(30.0)
    assert stats["max"] == 50.0
    assert stats["p90"] == pytest.approx(50.0)


def test_percentiles_even_count():
    stats = percentiles([10.0, 20.0, 30.0, 40.0])
    assert stats["p50"] == pytest.approx(25.0)


def test_percentiles_empty():
    assert percentiles([]) == {"mean": None, "p50": None, "p90": None, "max": None, "n": 0}


def test_resolve_model_path_keeps_model_id(tmp_path):
    # "iic/SenseVoiceSmall" 不是仓库里的目录，按模型 ID 原样返回
    assert resolve_model_path("iic/SenseVoiceSmall") == "iic/SenseVoiceSmall"


def test_resolve_model_path_resolves_existing_relative_dir(tmp_path, monkeypatch):
    from b_module import paths as paths_module

    monkeypatch.setattr(paths_module, "REPO_ROOT", tmp_path)
    (tmp_path / "model_dir").mkdir()
    assert resolve_model_path("model_dir") == str((tmp_path / "model_dir").resolve())


def test_version_of_matches_directory_path(tmp_path):
    import json

    registry = tmp_path / "versions.json"
    registry.write_text(json.dumps({"models": {
        "iic/emotion2vec_plus_base": {"available": True,
                                      "version": "iic/emotion2vec_plus_base@abcdef123456"},
    }}), encoding="utf-8")
    path = r"D:\x\iic--emotion2vec_plus_base\snapshots\master"
    assert version_of(path, registry) == "iic/emotion2vec_plus_base@abcdef123456"


def test_board_config_points_to_local_directories():
    from b_module import paths

    config = paths.load_config(str(paths.MODULE_DIR / "config" / "paralinguistic.board.json"))
    for key in ("sensevoice_model", "emotion2vec_model"):
        value = config["emotion"][key]
        assert value.endswith("snapshots/master"), value
        assert "/" in value or "\\" in value
