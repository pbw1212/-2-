"""Run the offline dialogue demo, replay A's final events, or serve JSON Lines."""

import argparse
import json
from pathlib import Path
import sys
from uuid import uuid4

from .dialog import DialogService
from .faq import add_faq_options
from .field_model import LocalFieldModel, add_intent_options, intent_model_options
from .nlu import make_event
from .service_model import add_service_options, service_options


DEMO_TEXTS = (
    "复诊签到去哪里？", "我咳嗽两天了。", "等会儿去哪儿签到？",
    "不是两天，是三天。", "我记不清。", "对。",
)


def emit(value):
    print(json.dumps(value, ensure_ascii=False), flush=True)


def simulate_turn(service, event, *, asr_source, inject_failure=False):
    emit({"source": asr_source, "event": event})
    replies = service.handle(event)
    if not replies:
        raise ValueError(f"no reply for turn {event['turn_id']}")
    reply = replies[0]
    emit(reply)
    if inject_failure:
        failed = make_event("PLAYBACK_RESULT", reply["session_id"], reply["turn_id"], {
            "reply_id": reply["payload"]["reply_id"], "status": "failed", "error_code": "device_error:simulated",
        })
        emit({"source": "simulated_playback", "event": failed})
        retry, = service.handle(failed)
        assert retry["payload"]["reply_id"] != reply["payload"]["reply_id"]
        assert service.handle(failed) == []
        reply = retry
        emit(reply)
    completed = make_event("PLAYBACK_RESULT", reply["session_id"], reply["turn_id"], {
        "reply_id": reply["payload"]["reply_id"], "status": "completed",
    })
    emit({"source": "simulated_playback", "event": completed})
    for outgoing in service.handle(completed):
        emit(outgoing)


def demo(service, session_id, inject_retry):
    _start_replay(service, session_id)
    texts = DEMO_TEXTS
    if service.phase3:
        profile = ("我是王秀英。", "是我。", "记住我周二不方便。", "推荐康复科的复诊选项。")
        if not service.phase3.profile_features:
            profile = (profile[-1],)
        texts = (*profile, *texts, "我同意把摘要给医生看。")
        if service.continuous:
            texts = (*profile, "复诊签到去哪里？", "开始预问诊", *DEMO_TEXTS[1:],
                     "我同意把摘要给医生看。", "不用了，谢谢。")
    for turn, sentence in enumerate(texts, 1):
        asr = make_event("ASR_FINAL", session_id, turn, {"status": "ok", "final_text": sentence})
        simulate_turn(service, asr, asr_source="scripted_text", inject_failure=inject_retry and sentence == "我记不清。")
    summary = service.latest_summary(session_id)
    if not summary or summary["fields"]["duration"]["value"] != "三天":
        raise ValueError("demo did not save the corrected summary")
    emit({"type": "saved_summary", "source": "synthetic_demo", "summary": summary})


def replay_asr(service, session_id, source):
    """Replay one or more actual A 'final' records or group ASR_FINAL envelopes in file order."""
    _start_replay(service, session_id)
    count = 0
    for line in source:
        if not line.strip():
            continue
        item = json.loads(line)
        if item.get("event") == "ASR_FINAL":
            payload = item["payload"]
        elif item.get("type") == "final":
            status = {"ok": "ok", "no_text": "no_input", "error": "error"}[item["status"]]
            payload = {
                "status": status, "final_text": item.get("text") if status == "ok" else None,
                "start_audio_ms": 0, "end_audio_ms": item.get("audio_ms"),
            }
        else:
            continue
        if service.is_closed(session_id):
            raise ValueError("ASR log contains further turns after the session ended")
        count += 1
        event = make_event("ASR_FINAL", session_id, count, payload)
        simulate_turn(service, event, asr_source="provided_asr_log")
    if count == 0:
        raise ValueError("no ASR_FINAL or A final records in the input log")
    summary = service.latest_summary(session_id)
    if summary:
        emit({"type": "saved_summary", "source": "provided_asr_log", "summary": summary})


def _start_replay(service, session_id):
    opening, = service.start_session(session_id)
    emit(opening)
    if opening["event"] == "REPLY_REQUEST":
        playback = make_event("PLAYBACK_RESULT", session_id, 0, {
            "reply_id": opening["payload"]["reply_id"], "status": "completed",
        })
        emit({"source": "simulated_playback", "event": playback})
        for event in service.handle(playback):
            emit(event)


def chat(service, source):
    """Local interactive text mode using the same reply and acknowledgement path."""
    session_id = "chat-" + uuid4().hex
    outgoing, = service.start_session(session_id)
    while True:
        if outgoing["event"] == "REPLY_REQUEST":
            print("助手：" + outgoing["payload"]["reply_text"], flush=True)
            events = service.handle(make_event("PLAYBACK_RESULT", session_id, outgoing["turn_id"], {
                "status": "completed", "reply_id": outgoing["payload"]["reply_id"],
            }))
            if not events:
                return
            outgoing, = events
        if source.isatty():
            print("您：", end="", flush=True)
        line = source.readline()
        if not line:
            return
        outgoing, = service.handle(make_event("ASR_FINAL", session_id, outgoing["turn_id"], {
            "status": "ok" if line.strip() else "no_input", "final_text": line.strip(),
        }))


def serve(service, source):
    """Read start_session control and group events. Diagnostic errors go to stderr."""
    for line_number, line in enumerate(source, 1):
        if not line.strip():
            continue
        try:
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError("expected JSON object")
            if event.get("op") == "start_session":
                outgoing = service.start_session(event.get("session_id"))
            else:
                outgoing = service.handle(event)
            for result in outgoing:
                emit(result)
        except (ValueError, KeyError, TypeError) as error:
            print(f"line {line_number}: {type(error).__name__}", file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=":memory:", help="local SQLite path")
    parser.add_argument("--reference-date", help="fixed YYYY-MM-DD reference date")
    parser.add_argument("--phase3", action="store_true", help="enable profile, preferences and consent turns")
    parser.add_argument("--without-profiles", action="store_true", help="disable profile and preference access for comparison")
    parser.add_argument("--profiles", type=Path)
    parser.add_argument("--visit-options", type=Path)
    add_faq_options(parser)
    add_intent_options(parser)
    add_service_options(parser, supports_continuous=True)
    parser.add_argument("--model-port", type=int, help="optional loopback llama-server port for fallback extraction")
    parser.add_argument("--model-timeout", type=float, default=5.0)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve")
    commands.add_parser("chat", help="interactive UTF-8 text and simulated playback")
    sample = commands.add_parser("demo")
    sample.add_argument("--inject-playback-failure", action="store_true")
    playback = commands.add_parser("replay-asr")
    playback.add_argument("log", type=Path)
    args = parser.parse_args()
    if args.without_profiles and not args.phase3:
        parser.error("--without-profiles requires --phase3")
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

    def emit_intent_trace(event):
        if args.command != "chat":
            print(json.dumps(event, ensure_ascii=False), file=sys.stderr, flush=True)

    try:
        model = LocalFieldModel(args.model_port, timeout=args.model_timeout) if args.model_port is not None else None
        with DialogService(
            args.db, reference_date=args.reference_date, retriever=args.retriever, segmenter=args.segmenter,
            fallback_extractor=model.fallback if model else None,
            pkuseg_model=args.pkuseg_model, pinyin_assist=args.pinyin_assist,
            phase3=args.phase3, profile_features=not args.without_profiles,
            profiles_path=args.profiles, visit_options_path=args.visit_options,
            **intent_model_options(args, emit_intent_trace),
            **service_options(args, emit_intent_trace),
        ) as service:
            if args.command == "serve":
                serve(service, sys.stdin)
            elif args.command == "chat":
                chat(service, sys.stdin)
            else:
                session_id = "c-replay-" + uuid4().hex[:12]
                if args.command == "demo":
                    demo(service, session_id, args.inject_playback_failure)
                else:
                    with args.log.open(encoding="utf-8-sig") as source:
                        replay_asr(service, session_id, source)
    except (ValueError, ImportError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
