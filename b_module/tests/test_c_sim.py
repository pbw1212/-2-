"""T12：C 模拟接收端与三问法对照的测试。"""

from __future__ import annotations

import pytest

from b_module import c_sim, paths


@pytest.fixture(scope="module")
def thresholds():
    return paths.load_paralinguistic_config()["advisory"]


def payload(*, pause=None, rate=None, chars=None, emotion=None, speech_ms=4000.0) -> dict:
    data = {"status": "ok", "speech_ms": speech_ms, "detail": {"char_count": chars}}
    if pause is not None:
        data["pause_ms_max"] = pause
    if rate is not None:
        data["speech_rate_chars_per_s"] = rate
    if emotion is not None:
        data["emotion"] = emotion
    return data


# ---------------------------------------------------------------- 单轮决策
def test_fixed_ignores_clues(thresholds):
    decision = c_sim.decide(payload(pause=1200.0), "fixed", thresholds)
    assert decision.action == "combined"
    assert decision.question.point_count == 3
    assert decision.used_clue is False


def test_flow_only_splits_on_long_pause(thresholds):
    decision = c_sim.decide(payload(pause=1020.0), "flow_only", thresholds)
    assert decision.action == "split_first"
    assert decision.question.point_count == 1
    assert decision.needs_second_turn is True


def test_flow_only_keeps_single_question_below_threshold(thresholds):
    decision = c_sim.decide(payload(pause=700.0), "flow_only", thresholds)
    assert decision.action == "combined"


def test_flow_only_restates_on_slow_rate(thresholds):
    decision = c_sim.decide(payload(rate=2.0, chars=8), "flow_only", thresholds)
    assert decision.action == "restate"


def test_flow_only_ignores_rate_for_short_answers(thresholds):
    decision = c_sim.decide(payload(rate=2.0, chars=2), "flow_only", thresholds)
    assert decision.action == "combined"


def test_flow_emotion_uses_scored_emotion(thresholds):
    sad = {"label": "sad", "score": 0.9}
    assert c_sim.decide(payload(emotion=sad), "flow_only", thresholds).action == "combined"
    assert c_sim.decide(payload(emotion=sad), "flow_emotion", thresholds).action == "restate"


def test_flow_emotion_ignores_very_short_turns(thresholds):
    angry = {"label": "angry", "score": 1.0}
    short = c_sim.decide(payload(emotion=angry, speech_ms=160.0), "flow_emotion", thresholds)
    assert short.action == "combined"


def test_flow_emotion_ignores_unscored_label(thresholds):
    # SenseVoice 只给标签不给分数 → 不触发重述
    label_only = {"label": "sad"}
    assert c_sim.decide(payload(emotion=label_only), "flow_emotion",
                        thresholds).action == "combined"


def test_decide_rejects_unknown_config(thresholds):
    with pytest.raises(ValueError):
        c_sim.decide(payload(), "smart", thresholds)


# ---------------------------------------------------------------- 批量对照
def turns(*entries) -> list[dict]:
    return [{"turn_id": i + 1, "payload": {"status": "ok", "detail": {"case_id": cid}, **p}}
            for i, (cid, p) in enumerate(entries)]


def test_replay_and_summarize_counts(thresholds):
    data = turns(
        ("a", {"pause_ms_max": 1000.0}),
        ("b", {}),
        ("c", {}),
    )
    outcomes = c_sim.replay(data, "flow_only", thresholds=thresholds,
                            needs_split={"a": True, "b": False, "c": False})
    summary = c_sim.summarize(outcomes)
    assert summary["cases"] == 3
    assert summary["splits"] == 1
    assert summary["splits_correct"] == 1
    assert summary["splits_unnecessary"] == 0
    assert summary["splits_missed"] == 0
    assert summary["turns"] == 4
    assert summary["extra_turns"] == 1
    # 拆问那例：1 点 + 2 点；两例不拆：各 3 点 → 共 9 点 / 3 例
    assert summary["info_points_per_question"] == pytest.approx(3.0)


def test_fixed_config_misses_every_split(thresholds):
    data = turns(("a", {"pause_ms_max": 1000.0}))
    outcomes = c_sim.replay(data, "fixed", thresholds=thresholds, needs_split={"a": True})
    summary = c_sim.summarize(outcomes)
    assert summary["splits"] == 0
    assert summary["splits_missed"] == 1
    assert summary["turns"] == 1


def test_unnecessary_split_counted(thresholds):
    data = turns(("a", {"pause_ms_max": 1500.0}))
    outcomes = c_sim.replay(data, "flow_only", thresholds=thresholds,
                            needs_split={"a": False})
    summary = c_sim.summarize(outcomes)
    assert summary["splits_unnecessary"] == 1
    assert summary["splits_correct"] == 0


def test_skips_unavailable_turns(thresholds):
    data = [{"turn_id": 1, "payload": {"status": "unavailable"}}]
    assert c_sim.replay(data, "flow_only", thresholds=thresholds, needs_split={}) == []


def test_case_id_prefers_detail():
    event = {"turn_id": 7, "payload": {"detail": {"case_id": "dev_01"}}}
    assert c_sim.case_id_of(event) == "dev_01"


def test_compare_report_and_markdown(thresholds):
    data = turns(("a", {"pause_ms_max": 1000.0}), ("b", {}))
    report = c_sim.compare(data, thresholds=thresholds,
                           needs_split={"a": True, "b": False})
    assert set(report["configs"]) == set(c_sim.CONFIGS)
    md = c_sim.render_markdown(report)
    assert "| fixed |" in md and "| flow_only |" in md and "| flow_emotion |" in md


def test_outcome_dict_shape(thresholds):
    data = turns(("a", {"pause_ms_max": 1000.0}))
    outcomes = c_sim.replay(data, "flow_only", thresholds=thresholds, needs_split={"a": True})
    row = outcomes[0].to_dict()
    assert row["did_split"] is True
    assert row["info_points_total"] == 3
    assert row["question"] == c_sim.QUESTIONS["split_first"].text

