"""T8：命令行一轮分析的测试。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from b_module.paralinguistic.__main__ import main

SR = 16_000


def tone(ms: float) -> np.ndarray:
    n = int(round(SR * ms / 1000.0))
    t = np.arange(n) / SR
    return (0.3 * np.sin(2 * np.pi * 220.0 * t)).astype(np.float32)


def silence(ms: float) -> np.ndarray:
    return np.zeros(int(round(SR * ms / 1000.0)), dtype=np.float32)


@pytest.fixture
def pcm_path(tmp_path):
    samples = np.concatenate([tone(500), silence(1000), tone(500)])
    pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2")
    path = tmp_path / "turn1.pcm"
    path.write_bytes(pcm.tobytes())
    return path, len(samples) * 1000.0 / SR


def test_cli_analyze_pcm(pcm_path, capsys):
    path, end_ms = pcm_path
    code = main(["analyze", "--audio", str(path), "--end-ms", str(end_ms),
                 "--transcript", "我想约康复科下周四下午", "--emotion", "none"])
    assert code == 0
    out = capsys.readouterr().out.strip().splitlines()
    assert len(out) == 1
    result = json.loads(out[0])
    payload = result["payload"]
    assert result["event"] == "PARALINGUISTIC_RESULT"
    assert payload["status"] == "ok"
    assert payload["speech_ms"] == pytest.approx(1000, abs=40)
    assert payload["pause_ms_max"] == pytest.approx(1000, abs=40)
    assert payload["interaction_hint"] == "split_question"
    assert payload["speech_rate_chars_per_s"] > 0


def test_cli_writes_jsonl(pcm_path, tmp_path, capsys):
    path, end_ms = pcm_path
    out = tmp_path / "results" / "turn.jsonl"
    code = main(["analyze", "--audio", str(path), "--end-ms", str(end_ms),
                 "--transcript", "对", "--out", str(out)])
    assert code == 0
    lines = out.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["payload"]["status"] == "ok"


def test_cli_short_answer_does_not_split(pcm_path, capsys):
    path, end_ms = pcm_path
    main(["analyze", "--audio", str(path), "--end-ms", str(end_ms), "--transcript", "对"])
    payload = json.loads(capsys.readouterr().out.strip())["payload"]
    assert payload["interaction_hint"] == "split_question"  # 停顿本身仍触发拆问
    assert payload["speech_rate_chars_per_s"] == pytest.approx(1.0, abs=0.1)


def test_cli_event_mode_unavailable(tmp_path, capsys):
    event = {
        "schema_version": 1, "event": "TURN_AUDIO_READY", "session_id": "s01",
        "turn_id": 2, "emitted_mono_ms": 10,
        "payload": {"audio_ref": str(tmp_path / "x.pcm"), "sample_rate_hz": 16000,
                    "channels": 1, "encoding": "pcm_s16le", "start_audio_ms": 0.0,
                    "end_audio_ms": 0.0, "status": "no_input", "final_text": None},
    }
    path = tmp_path / "turn2.json"
    path.write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8")
    code = main(["analyze", "--event", str(path)])
    assert code == 0
    payload = json.loads(capsys.readouterr().out.strip())["payload"]
    assert payload["status"] == "unavailable"
    assert "no_input" in payload["detail"]["reason"]


def test_cli_requires_end_ms(pcm_path):
    path, _ = pcm_path
    assert main(["analyze", "--audio", str(path)]) == 1


def test_cli_rejects_empty_input(capsys):
    assert main(["analyze"]) == 1
    assert "要么给 --event" in capsys.readouterr().err


def test_cli_print_release(pcm_path, capsys):
    path, end_ms = pcm_path
    main(["analyze", "--audio", str(path), "--end-ms", str(end_ms),
          "--session", "s01", "--turn", "3", "--print-release"])
    lines = capsys.readouterr().out.strip().splitlines()
    assert json.loads(lines[1]) == {"op": "release_audio", "session_id": "s01",
                                   "turn_id": 3, "consumer": "B"}


def test_cli_deadline_warning(pcm_path, capsys):
    path, end_ms = pcm_path
    main(["analyze", "--audio", str(path), "--end-ms", str(end_ms), "--deadline-ms", "0"])
    assert "超过" in capsys.readouterr().err
