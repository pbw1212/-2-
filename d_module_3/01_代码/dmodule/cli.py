# -*- coding: utf-8 -*-
"""命令行入口：回放、评测、交互式对话与本地库初始化。"""
from __future__ import annotations

import argparse
import json
import os
import sys

from . import audio_io, events as ev, nlu_sim, sound_events, speaker
from .config import PolicyConfig, default_path, load_lexicon, load_policy, load_profiles
from .evaluation import (aggregate, render_cases_csv, render_markdown, run_suite,
                         write_transcript_log)
from .policy import DialogManager
from .replay import CaseRunner, load_cases
from .store import RegistrationStore


def _load_all():
    lexicon = load_lexicon(default_path("config", "lexicon.json"))
    profiles = load_profiles(default_path("config", "profiles.json"))
    faqs = nlu_sim.load_faq_stub(default_path("config", "faq_stub.json"))
    policy = load_policy(default_path("config", "policy.json"))
    return lexicon, profiles, faqs, policy


def _print_reply(env):
    payload = env["payload"]
    print("D  → %s" % payload.get("reply_text"))
    print("      [action=%s, phase=%s]" % (payload.get("action"),
                                           payload.get("dialog_phase")))


def print_transcript(result, show_events=False):
    """把回放结果打印成一段可读的对话。"""
    print("=" * 78)
    print("用例：%s  %s" % (result["case_id"], result["title"]))
    print("=" * 78)
    last_turn = None
    for item in result["transcript"]:
        env = item["event"]
        note = item.get("note") or {}
        if env["event"] == "NLU_RESULT":
            if last_turn is not None and env["turn_id"] != last_turn:
                pass
            last_turn = env["turn_id"]
            text = note.get("user_text")
            if not text:
                payload = env["payload"]
                text = "[C 事件] intent=%s status=%s slots=%s" % (
                    payload.get("intent"), payload.get("status"),
                    json.dumps(payload.get("slots"), ensure_ascii=False))
            print("\n用户(turn %d)：%s" % (env["turn_id"], text))
        elif env["event"] == "REPLY_REQUEST":
            _print_reply(env)
        elif env["event"] == "TURN_CONTEXT":
            payload = env["payload"]
            print("      [TURN_CONTEXT turn=%d phase=%s qtype=%s expected=%s]"
                  % (env["turn_id"], payload.get("dialog_phase"),
                     payload.get("question_type"), payload.get("expected_slots")))
        elif env["event"] == "PLAYBACK_RESULT" and show_events:
            print("      [PLAYBACK_RESULT %s]" % env["payload"].get("status"))
    print("\n结果：%s；用户轮数=%d；重复询问=%d；记录数=%d"
          % ("成功" if result["success"] else "未通过",
             result["user_turns"], result["repeat_questions"], len(result["registrations"])))
    for row in result["registrations"]:
        print("  记录 %s：科室=%s 医生=%s 日期=%s 时段=%s"
              % (row["registration_id"], row["department"], row["doctor"],
                 row["visit_date"], row["period"]))


def cmd_eval(args):
    lexicon, profiles, faqs, policy = _load_all()
    cases = load_cases(args.cases or default_path("cases"))
    runner = CaseRunner(lexicon, profiles, faqs, policy)
    out = args.out
    os.makedirs(os.path.join(out, "db"), exist_ok=True)
    os.makedirs(os.path.join(out, "logs"), exist_ok=True)

    improved = run_suite(cases, runner, "improved",
                         db_path=os.path.join(out, "db", "registrations_improved.sqlite"),
                         log_dir=os.path.join(out, "logs"))
    baseline = run_suite(cases, runner, "baseline",
                         db_path=os.path.join(out, "db", "registrations_baseline.sqlite"),
                         log_dir=os.path.join(out, "logs"))

    summary = {
        "reference_date": "2026-11-24",
        "cases": len(cases),
        "improved": aggregate(improved),
        "baseline": aggregate(baseline),
    }
    with open(os.path.join(out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "metrics.md"), "w", encoding="utf-8") as f:
        f.write(render_markdown(summary["improved"], summary["baseline"], cases))
    with open(os.path.join(out, "cases.csv"), "w", encoding="utf-8-sig") as f:
        f.write(render_cases_csv(summary["improved"]))
        f.write(render_cases_csv(summary["baseline"]))

    print("评测完成：%d 个用例" % len(cases))
    print("  改进组：成功 %d/%d，登记成功率 %.1f%%，用户轮数中位数 %s"
          % (summary["improved"]["successes"], summary["improved"]["cases"],
             100 * (summary["improved"]["planned_success_rate"] or 0),
             summary["improved"]["user_turns_median"]))
    print("  基线：  成功 %d/%d，登记成功率 %.1f%%，用户轮数中位数 %s"
          % (summary["baseline"]["successes"], summary["baseline"]["cases"],
             100 * (summary["baseline"]["planned_success_rate"] or 0),
             summary["baseline"]["user_turns_median"]))
    failed = [c["case_id"] for c in summary["improved"]["per_case"] if not c["success"]]
    if failed:
        print("  未通过用例：%s" % ", ".join(failed))
    print("  结果目录：%s" % os.path.abspath(out))
    return 0


def cmd_replay(args):
    lexicon, profiles, faqs, policy = _load_all()
    cases = load_cases(args.cases or default_path("cases"))
    case = next((c for c in cases if c["case_id"] == args.case), None)
    if case is None:
        print("找不到用例：%s" % args.case)
        return 2
    runner = CaseRunner(lexicon, profiles, faqs, policy)
    store = RegistrationStore(args.db or ":memory:")
    result = runner.run(case, store=store, variant=args.variant)
    print_transcript(result, show_events=args.events)
    if args.out:
        write_transcript_log(result, os.path.dirname(os.path.abspath(args.out)), args.variant)
    return 0


def cmd_demo(args):
    """三阶段验收用的完整回放：继承历史 → 改日期 → 显式确认。"""
    lexicon, profiles, faqs, policy = _load_all()
    case = {
        "case_id": "demo_inherit_correct_confirm",
        "title": "沿用上次医生 → 改日期 → 显式确认",
        "reference_date": "2026-11-24",
        "steps": [
            {"type": "profile", "profile_id": "p001"},
            {"type": "nlu", "text": "还是上次那位，下周四下午"},
            {"type": "nlu", "text": "改成下周五"},
            {"type": "nlu", "text": "对"},
        ],
        "expect": {
            "registrations": 1,
            "fields": {"department": "rehab", "doctor": "d_rehab_zhang",
                       "date": "2026-12-04", "period": "afternoon"},
        },
    }
    runner = CaseRunner(lexicon, profiles, faqs, policy)
    out = args.out
    os.makedirs(out, exist_ok=True)
    store = RegistrationStore(os.path.join(out, "demo_registrations.sqlite"))
    result = runner.run(case, store=store, variant="improved")
    print_transcript(result, show_events=True)
    write_transcript_log(result, os.path.join(out, "logs"), "demo")
    print("\n本次登记库：%s" % os.path.abspath(os.path.join(out, "demo_registrations.sqlite")))
    store.close()
    return 0


def cmd_chat(args):
    """终端里的纯文本对话，用 C 的文本替身跑真实流程。"""
    lexicon, profiles, faqs, policy = _load_all()
    store = RegistrationStore(args.db or os.path.join(default_path(), "chat.sqlite"))
    manager = DialogManager(store, lexicon, profiles, policy, args.reference)
    session_id = args.session
    manager.start_session(session_id)
    state = manager.session(session_id)
    print("D 已就绪（输入 q 退出，输入 :profile p001 选择模拟档案）")
    context = None
    turn = 1
    while True:
        try:
            raw = input("\n用户：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见")
            break
        if raw in ("q", "quit", "exit"):
            break
        if raw.startswith(":profile "):
            profile_id = raw.split(" ", 1)[1].strip()
            from . import events as ev
            manager.handle(ev.make_event(ev.EVENT_PROFILE_SUGGESTION, session_id, 0,
                                         {"profile_id": profile_id, "match_status": "matched"}))
            print("已选择模拟档案：%s" % profile_id)
            continue
        payload = nlu_sim.parse(raw, lexicon, args.reference, context, faqs)
        from . import events as ev
        out = manager.handle(ev.make_event(ev.EVENT_NLU_RESULT, session_id, turn, payload))
        for env in out:
            if env["event"] == ev.EVENT_REPLY_REQUEST:
                print("D：%s" % env["payload"]["reply_text"])
                manager.handle(ev.make_event(ev.EVENT_PLAYBACK_RESULT, session_id, turn,
                                             {"reply_id": env["payload"]["reply_id"],
                                              "status": "completed"}))
            elif env["event"] == ev.EVENT_TURN_CONTEXT:
                context = env["payload"]
                turn = int(env["turn_id"])
        if state.closed:
            print("\n（会话结束，记录已写入 %s）" % args.db)
            break
    store.close()
    return 0


def cmd_initdb(args):
    store = RegistrationStore(args.path)
    print("已初始化本地登记库：%s" % os.path.abspath(args.path))
    print("表：registrations（registration_id 唯一）、dialog_log")
    store.close()
    return 0


def _read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _speaker_bundle(args):
    cfg_path = getattr(args, "config", None) or default_path("config", "speaker_campp.json")
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    if getattr(args, "threshold", None):
        cfg["threshold"] = args.threshold
    tpl = getattr(args, "templates", None) or cfg.get("templates_path") \
        or default_path("config", "speaker_templates.json")
    if not os.path.isabs(tpl):
        tpl = os.path.join(default_path(), tpl)
    store = speaker.SpeakerTemplateStore(tpl, model=cfg.get("model", "spectral"))
    matcher = speaker.SpeakerMatcher(store, cfg)
    return matcher, store, cfg


def _event_config(args):
    cfg_path = getattr(args, "config", None) or default_path("config", "sound_events_yamnet.json")
    cfg = {}
    if os.path.exists(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg = json.load(f)
    if getattr(args, "threshold", None):
        cfg["threshold"] = args.threshold
    return cfg


def cmd_speaker_init(args):
    matcher, store, cfg = _speaker_bundle(args)
    rows = _read_jsonl(args.manifest)
    for row in rows:
        samples, rate = audio_io.load_16k(row["path"])
        matcher.enroll(row["profile_id"], samples, rate, row.get("display_name"))
    store.save()
    print("已写入模板：%s" % store.path)
    for pid in store.profile_ids():
        print("  %s：%d 条模板" % (pid, len(store.profiles[pid]["templates"])))
    print("模型：%s；阈值：%.2f；最短有声：%d ms"
          % (store.model, float(cfg.get("threshold", 0.55)),
             int(cfg.get("min_voiced_ms", 1200))))
    return 0


def cmd_speaker_match(args):
    matcher, store, cfg = _speaker_bundle(args)
    result = matcher.match_file(args.wav)
    payload = ev.profile_suggestion_payload(
        result["profile_id"], result["match_status"], similarity=result["similarity"],
        voiced_ms=result["voiced_ms"], candidates=result.get("candidates"),
        model=result["model"], reason=result.get("reason"),
        min_voiced_ms=result["min_voiced_ms"])
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_speaker_eval(args):
    matcher, store, cfg = _speaker_bundle(args)
    if args.enroll:
        for row in _read_jsonl(args.enroll):
            samples, rate = audio_io.load_16k(row["path"])
            matcher.enroll(row["profile_id"], samples, rate, row.get("display_name"))

    items = []
    for row in _read_jsonl(args.manifest):
        samples, rate = audio_io.load_16k(row["path"])
        items.append({"tag": row.get("tag"), "true_profile": row.get("true_profile"),
                      "samples": samples, "rate": rate})
    counts, rows = speaker.evaluate_candidates(items, matcher)

    scores, labels = [], []
    for item in items:
        if item["true_profile"] is None:
            continue
        result = matcher.match(item["samples"], item["rate"])
        if result["match_status"] == speaker.STATUS_TOO_SHORT:
            continue
        vector = matcher.backend.embed(item["samples"], item["rate"])
        for pid in store.profile_ids():
            scores.append(speaker.cosine(vector, store.centroid(pid)))
            labels.append(1 if pid == item["true_profile"] else 0)
    eer, eer_threshold = speaker.compute_eer(scores, labels)

    out = args.out
    os.makedirs(out, exist_ok=True)
    metrics = {"model": store.model, "threshold": float(cfg.get("threshold", 0.55)),
               "min_voiced_ms": int(cfg.get("min_voiced_ms", 1200)),
               "templates": store.profile_ids(),
               "counts": counts, "eer": eer, "eer_threshold": eer_threshold,
               "pairs": len(scores)}
    with open(os.path.join(out, "speaker_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "speaker_cases.csv"), "w", encoding="utf-8-sig") as f:
        f.write("tag,truth,predicted,status,similarity,voiced_ms\n")
        for row in rows:
            f.write("%s,%s,%s,%s,%s,%s\n" % (row["tag"], row["truth"] or "",
                                              row["predicted"] or "", row["status"],
                                              row["similarity"], row["voiced_ms"]))
    print("声纹评测：%d 条，正确 %d，错指 %d，陌生人误接受 %d，拒识 %d，过短 %d"
          % (counts["total"], counts["correct"], counts["wrong_person"],
             counts["false_accept"], counts["rejected"], counts["too_short"]))
    print("EER：%s（阈值 %s，%d 对试验）" % (eer, eer_threshold, len(scores)))
    print("结果目录：%s" % os.path.abspath(out))
    return 0


def cmd_events(args):
    cfg = _event_config(args)
    detector = sound_events.SoundEventDetector(config=cfg)
    samples, rate = audio_io.load_16k(args.wav)
    result = detector.detect(samples, rate, turn_id=args.turn)
    payload = ev.sound_event_payload(
        result["events"], model=result["model"], threshold=result["threshold"],
        window_ms=result["window_ms"], hop_ms=result["hop_ms"],
        window_count=result["window_count"])
    payload["turn_id"] = args.turn
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


def cmd_events_eval(args):
    cfg = _event_config(args)
    detector = sound_events.SoundEventDetector(config=cfg)
    clips = []
    for row in _read_jsonl(args.clips):
        samples, rate = audio_io.load_16k(row["path"])
        clips.append({"tag": row.get("tag"), "label": row.get("label"),
                      "samples": samples, "rate": rate})
    timeline = []
    for row in _read_jsonl(args.timeline):
        samples, rate = audio_io.load_16k(row["path"])
        timeline.append({"tag": row.get("tag"), "annotations": row.get("annotations", []),
                         "samples": samples, "rate": rate})
    clip_summary, clip_rows = sound_events.evaluate_clips(clips, detector)
    tl_summary, tl_rows = sound_events.evaluate_timeline(timeline, detector, args.tolerance)

    out = args.out
    os.makedirs(out, exist_ok=True)
    summary = {"model": detector.scorer.name, "threshold": float(cfg.get("threshold", 0.45)),
               "window_ms": int(cfg.get("window_ms", 960)),
               "clips": clip_summary, "timeline": tl_summary,
               "tolerance_ms": args.tolerance}
    with open(os.path.join(out, "events_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(os.path.join(out, "events_clips.csv"), "w", encoding="utf-8-sig") as f:
        f.write("tag,label,found\n")
        for row in clip_rows:
            f.write("%s,%s,%s\n" % (row["tag"], row["label"], "|".join(row["found"])))
    with open(os.path.join(out, "events_timeline.csv"), "w", encoding="utf-8-sig") as f:
        f.write("tag,tp,fp,fn\n")
        for row in tl_rows:
            f.write("%s,%d,%d,%d\n" % (row["tag"], row["tp"], row["fp"], row["fn"]))
    for cls, item in clip_summary.items():
        print("%s：P=%.3f R=%.3f F1=%.3f" % (cls, item["precision"], item["recall"], item["f1"]))
    print("连续录音：TP=%d FP=%d FN=%d，漏报率 %.3f，每分钟误报 %.3f"
          % (tl_summary["tp"], tl_summary["fp"], tl_summary["fn"],
             tl_summary["miss_rate"], tl_summary["false_alarms_per_min"]))
    print("结果目录：%s" % os.path.abspath(out))
    return 0


def cmd_analyze(args):
    """一轮音频同时出声纹候选与声音事件，D 交给 C 的两类结果。"""
    matcher, store, cfg = _speaker_bundle(args)
    match = matcher.match_file(args.wav)
    profile_payload = ev.profile_suggestion_payload(
        match["profile_id"], match["match_status"], similarity=match["similarity"],
        voiced_ms=match["voiced_ms"], candidates=match.get("candidates"),
        model=match["model"], reason=match.get("reason"),
        min_voiced_ms=match["min_voiced_ms"])
    detector = sound_events.SoundEventDetector(config=_event_config(args))
    samples, rate = audio_io.load_16k(args.wav)
    result = detector.detect(samples, rate, turn_id=args.turn)
    events_payload = ev.sound_event_payload(
        result["events"], model=result["model"], threshold=result["threshold"],
        window_ms=result["window_ms"], hop_ms=result["hop_ms"],
        window_count=result["window_count"])
    events_payload["turn_id"] = args.turn
    acoustic_payload = ev.acoustic_event_payload(
        result["events"], model=result["model"], threshold=result["threshold"],
        turn_id=args.turn)
    print(json.dumps({"PROFILE_SUGGESTION": profile_payload,
                      "ACOUSTIC_EVENT_RESULT": acoustic_payload,
                      "SOUND_EVENT_CANDIDATE": events_payload},
                     ensure_ascii=False, indent=2))
    return 0


def build_parser():
    parser = argparse.ArgumentParser(
        description="离线复诊登记助手 D 模块：多轮对话管理与本地登记")
    sub = parser.add_subparsers(dest="command")

    p_eval = sub.add_parser("eval", help="跑基线与改进组的对照评测")
    p_eval.add_argument("--out", default=os.path.join(default_path(), "..", "out_eval"))
    p_eval.add_argument("--cases", default=None)
    p_eval.set_defaults(func=cmd_eval)

    p_replay = sub.add_parser("replay", help="回放单个用例")
    p_replay.add_argument("--case", required=True)
    p_replay.add_argument("--cases", default=None)
    p_replay.add_argument("--variant", default="improved", choices=["improved", "baseline"])
    p_replay.add_argument("--db", default=None)
    p_replay.add_argument("--out", default=None)
    p_replay.add_argument("--events", action="store_true")
    p_replay.set_defaults(func=cmd_replay)

    p_demo = sub.add_parser("demo", help="跑“继承历史→改日期→确认”的完整回放")
    p_demo.add_argument("--out", default=os.path.join(default_path(), "..", "out_demo"))
    p_demo.set_defaults(func=cmd_demo)

    p_chat = sub.add_parser("chat", help="终端文本对话")
    p_chat.add_argument("--db", default=None)
    p_chat.add_argument("--session", default="chat01")
    p_chat.add_argument("--reference", default="2026-11-24")
    p_chat.set_defaults(func=cmd_chat)

    p_init = sub.add_parser("initdb", help="初始化本地登记库")
    p_init.add_argument("--path", default=os.path.join(default_path(), "registrations.sqlite"))
    p_init.set_defaults(func=cmd_initdb)
    p_si = sub.add_parser("speaker-init", help="从登记清单生成声纹模板")
    p_si.add_argument("--manifest", required=True)
    p_si.add_argument("--templates", default=None)
    p_si.add_argument("--config", default=None)
    p_si.set_defaults(func=cmd_speaker_init)

    p_sm = sub.add_parser("speaker", help="对一条音频做声纹候选判定")
    p_sm.add_argument("--wav", required=True)
    p_sm.add_argument("--templates", default=None)
    p_sm.add_argument("--config", default=None)
    p_sm.set_defaults(func=cmd_speaker_match)

    p_se = sub.add_parser("speaker-eval", help="声纹候选与 EER 评测")
    p_se.add_argument("--manifest", required=True)
    p_se.add_argument("--enroll", default=None)
    p_se.add_argument("--templates", default=None)
    p_se.add_argument("--config", default=None)
    p_se.add_argument("--threshold", type=float, default=None)
    p_se.add_argument("--out", default=os.path.join(default_path(), "..",
                                                    "03_D实验记录与结果", "speaker_events"))
    p_se.set_defaults(func=cmd_speaker_eval)

    p_ev = sub.add_parser("events", help="对一条音频做声音事件检测")
    p_ev.add_argument("--wav", required=True)
    p_ev.add_argument("--turn", type=int, default=0)
    p_ev.add_argument("--config", default=None)
    p_ev.add_argument("--threshold", type=float, default=None)
    p_ev.set_defaults(func=cmd_events)

    p_ee = sub.add_parser("events-eval", help="声音事件片段与时间轴评测")
    p_ee.add_argument("--clips", required=True)
    p_ee.add_argument("--timeline", required=True)
    p_ee.add_argument("--config", default=None)
    p_ee.add_argument("--threshold", type=float, default=None)
    p_ee.add_argument("--tolerance", type=int, default=500)
    p_ee.add_argument("--out", default=os.path.join(default_path(), "..",
                                                    "03_D实验记录与结果", "speaker_events"))
    p_ee.set_defaults(func=cmd_events_eval)

    p_an = sub.add_parser("analyze", help="一轮音频同时出声纹候选与声音事件")
    p_an.add_argument("--wav", required=True)
    p_an.add_argument("--turn", type=int, default=0)
    p_an.add_argument("--templates", default=None)
    p_an.add_argument("--config", default=None)
    p_an.set_defaults(func=cmd_analyze)

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not getattr(args, "func", None):
        parser.print_help()
        return 1
    return args.func(args)
