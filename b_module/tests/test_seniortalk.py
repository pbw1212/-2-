"""SeniorTalk 取数与切分工具的测试（不依赖已下载的数据）。"""

from __future__ import annotations

import json

import numpy as np
import pytest

from b_module import audio
from b_module.tools import make_real_refs, prepare_seniortalk as prep

TRANSCRIPT = """1.083\t6.012\t249\t女\t吉林\t中\t我给年轻人的忠告。
6.038\t7.984\t249\t女\t吉林\t中\t就是现在的年轻人。
8.500\t9.400\t250\t男\t吉林\t中\t现在这小孩。
10.900\t12.000\t250\t男\t吉林\t中\t学习不上进。
"""


def write_transcript(tmp_path):
    path = tmp_path / "conv.txt"
    path.write_text(TRANSCRIPT, encoding="utf-8")
    return path


def test_parse_transcript_seconds_to_ms(tmp_path):
    rows = prep.parse_transcript(write_transcript(tmp_path))
    assert len(rows) == 4
    assert rows[0].start_ms == pytest.approx(1083.0)
    assert rows[0].speaker == "249"
    assert rows[1].text.startswith("就是现在")


def test_parse_transcript_skips_bad_lines(tmp_path):
    path = tmp_path / "bad.txt"
    path.write_text("start\tend\tx\n" + TRANSCRIPT, encoding="utf-8")
    assert len(prep.parse_transcript(path)) == 4


def test_speaker_runs_split_on_change(tmp_path):
    rows = prep.parse_transcript(write_transcript(tmp_path))
    runs = prep.speaker_runs(rows)
    assert [len(run) for run in runs] == [2, 2]


def test_candidate_turns_filters_small_gaps(tmp_path):
    rows = prep.parse_transcript(write_transcript(tmp_path))
    # 249 的间隔是 26 ms，250 的间隔是 1500 ms
    picks = prep.candidate_turns(rows, min_gap_ms=400, max_turn_s=25)
    assert len(picks) == 1
    assert picks[0]["speaker"] == "250"
    assert picks[0]["gaps_ms"] == [1500.0]


def test_candidate_turns_respects_duration_limit(tmp_path):
    rows = prep.parse_transcript(write_transcript(tmp_path))
    assert prep.candidate_turns(rows, min_gap_ms=400, max_turn_s=1.0) == []


def test_cut_turn_pads_and_writes(tmp_path):
    samples = np.zeros(32000, dtype=np.float32)  # 2 秒
    out = tmp_path / "cut.wav"
    meta = prep.cut_turn(samples, start_ms=500, end_ms=1500, pad_ms=200, out_path=out)
    assert meta["audio_start_ms"] == pytest.approx(300.0)
    assert meta["audio_end_ms"] == pytest.approx(1700.0)
    decoded, rate = audio.read_wav(out)
    assert rate == 16000
    assert len(decoded) == pytest.approx(16000 * 1.4, abs=2)


def test_build_turns_writes_relative_pauses(tmp_path):
    wav = tmp_path / "conv.wav"
    audio.write_wav(wav, np.zeros(16000 * 13, dtype=np.float32), 16000)
    turns = prep.build_turns(write_transcript(tmp_path), wav, tmp_path / "turns",
                             min_gap_ms=400, max_turn_s=25, pad_ms=300, limit=5)
    assert len(turns) == 1
    turn = turns[0]
    # 250 的两句：8.500–9.400 与 10.900–12.000，裁后偏移 = 8500−300 = 8200
    assert turn["pauses"] == [{"start_ms": 1200.0, "end_ms": 2700.0}]
    assert turn["max_gap_ms"] == 1500.0


def test_real_refs_conversion_keeps_long_pauses():
    manifest = {"turns": [{
        "turn_id": "t1", "audio": "b_module/x.wav", "audio_duration_ms": 3000.0,
        "max_gap_ms": 900.0,
        "pauses": [{"start_ms": 100.0, "end_ms": 1150.0},
                   {"start_ms": 1200.0, "end_ms": 1250.0}],
        "utterances": [],
    }]}
    data = make_real_refs.convert(manifest, min_pause_ms=200.0)
    assert data["source"] == "seniortalk-transcript-bounds"
    assert len(data["cases"][0]["pauses"]) == 1
    assert data["cases"][0]["pauses"][0]["start_ms"] == 100.0


def test_real_refs_cli(tmp_path, capsys):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"turns": [{
        "turn_id": "t1", "audio": "b_module/x.wav", "audio_duration_ms": 2000.0,
        "max_gap_ms": 800.0, "pauses": [{"start_ms": 0.0, "end_ms": 800.0}],
        "utterances": [],
    }]}, ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "refs.json"
    assert make_real_refs.main(["--manifest", str(manifest), "--out", str(out),
                                "--min-pause-ms", "200"]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["cases"]
