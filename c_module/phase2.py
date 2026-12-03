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
    context, = service.start_session(session_id)
    emit(context)
    for turn, sentence in enumerate(DEMO_TEXTS, 1):
        asr = make_event("ASR_FINAL", session_id, turn, {"status": "ok", "final_text": sentence})
        simulate_turn(service, asr, asr_source="scripted_text", inject_failure=inject_retry and turn == 5)
    summary = service.store.get(session_id)
    if not summary or summary["fields"]["duration"]["value"] != "三天":
        raise ValueError("demo did not save the corrected summary")
    emit({"type": "saved_summary", "source": "synthetic_demo", "summary": summary})


def replay_asr(service, session_id, source):
    """Replay one or more actual A 'final' records or group ASR_FINAL envelopes in file order."""
    context, = service.start_session(session_id)
    emit(context)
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
    summary = service.store.get(session_id)
    if summary:
        emit({"type": "saved_summary", "source": "provided_asr_log", "summary": summary})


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
    add_faq_options(parser)
    add_intent_options(parser)
    parser.add_argument("--model-port", type=int, help="optional loopback llama-server port for fallback extraction")
    parser.add_argument("--model-timeout", type=float, default=5.0)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("serve")
    sample = commands.add_parser("demo")
    sample.add_argument("--inject-playback-failure", action="store_true")
    playback = commands.add_parser("replay-asr")
    playback.add_argument("log", type=Path)
    args = parser.parse_args()
    for stream in (sys.stdin, sys.stdout, sys.stderr):
        stream.reconfigure(encoding="utf-8")

    def emit_intent_trace(event):
        print(json.dumps(event, ensure_ascii=False), file=sys.stderr, flush=True)

    try:
        model = LocalFieldModel(args.model_port, timeout=args.model_timeout) if args.model_port is not None else None
        with DialogService(
            args.db, reference_date=args.reference_date, retriever=args.retriever, segmenter=args.segmenter,
            fallback_extractor=model.fallback if model else None,
            pkuseg_model=args.pkuseg_model, pinyin_assist=args.pinyin_assist,
            **intent_model_options(args, emit_intent_trace),
        ) as service:
            if args.command == "serve":
                serve(service, sys.stdin)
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
