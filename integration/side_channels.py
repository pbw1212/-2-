"""Run the existing B and D analysers within the turn's response deadline."""

from concurrent.futures import ThreadPoolExecutor, wait
from functools import partial
from importlib import import_module
import json
from math import isfinite
from pathlib import Path
from time import monotonic

from a_module.module_a.stage2.turn_audio import TurnAudioStore
from b_module.paralinguistic.audio import load_audio
from b_module.paralinguistic.pipeline import analyze_turn
from b_module.paralinguistic.protocol import parse_audio_ready
from c_module.nlu import make_event


ROOT = Path(__file__).resolve().parents[1]
D_CODE = ROOT / "d_module_2" / "01_代码"
D_PACKAGE = "d_module_2.01_代码.dmodule."


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _d_config(path, default, path_key):
    config = _read(path or D_CODE / "config" / default)
    if config.get(path_key):
        config[path_key] = str(D_CODE / config[path_key])
    return config


class DAnalyser:
    def __init__(self, speaker_config=None, speaker_templates=None, acoustic_config=None):
        speaker = import_module(D_PACKAGE + "speaker")
        sound_events = import_module(D_PACKAGE + "sound_events")
        self.events = import_module(D_PACKAGE + "events")
        config = _d_config(speaker_config, "speaker.json", "campp_model")
        self.min_margin = float(config.get("min_margin", 0.03))
        if not 0 <= self.min_margin <= 2:
            raise ValueError("声纹候选最小分差应在 0 至 2 之间")
        templates = speaker_templates or D_CODE / config.get("templates_path", "config/speaker_templates.json")
        self.unavailable = {}
        try:
            store = speaker.SpeakerTemplateStore(templates, model=config.get("model", "spectral"))
            self.matcher = speaker.SpeakerMatcher(store, config)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.matcher = None
            self.unavailable["speaker"] = type(exc).__name__
        config = _d_config(acoustic_config, "sound_events.json", "yamnet_model")
        try:
            self.detector = sound_events.SoundEventDetector(config=config)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.detector = None
            self.unavailable["acoustic"] = type(exc).__name__

    def __call__(self, ready):
        samples = load_audio(ready)
        profile = {"profile_id": None, "match_status": "none"}
        acoustic = {"status": "unavailable", "events": []}
        if self.matcher is not None:
            try:
                match = self.matcher.match(samples, ready.sample_rate_hz)
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                profile["reason"] = type(exc).__name__
            else:
                status = match["match_status"]
                if status == "below_threshold":
                    status = "low_score"
                if status == "matched" and len(match.get("candidates", [])) >= 2:
                    first, second = match["candidates"][:2]
                    if first["similarity"] - second["similarity"] < self.min_margin:
                        status = "ambiguous"
                profile["voiced_ms"] = match.get("voiced_ms")
                profile.update(match_status=status, profile_id=match["profile_id"] if status == "matched" else None)
                if match["similarity"] is not None and isfinite(match["similarity"]):
                    profile["score"] = float(match["similarity"])
        elif "speaker" in self.unavailable:
            profile["reason"] = self.unavailable["speaker"]
        if self.detector is not None:
            try:
                result = self.detector.detect(samples, ready.sample_rate_hz, turn_id=ready.turn_id)
                acoustic = self.events.acoustic_event_payload(
                    result["events"], result["model"], result["threshold"], turn_id=ready.turn_id,
                )
            except (ImportError, OSError, RuntimeError, ValueError) as exc:
                acoustic["reason"] = type(exc).__name__
            else:
                acoustic["status"] = "ok"
        elif "acoustic" in self.unavailable:
            acoustic["reason"] = self.unavailable["acoustic"]
        return [
            make_event("PROFILE_SUGGESTION", ready.session_id, ready.turn_id, profile),
            make_event("ACOUSTIC_EVENT_RESULT", ready.session_id, ready.turn_id, acoustic),
        ]


def _analyze_b(ready, *, config, backend, emotion):
    try:
        result = analyze_turn(ready, config=config, backend=backend, emotion=emotion)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        if emotion == "none":
            raise
        result = analyze_turn(ready, config=config, backend=backend, emotion="none")
        result["payload"].setdefault("detail", {})["emotion_unavailable"] = type(exc).__name__
    return [result]


class TurnSideChannels:
    def __init__(self, audio_store, emit, *, deadline_ms, analysers):
        if not 0 <= deadline_ms <= 10000:
            raise ValueError("旁路等待需为 0 至 10000 毫秒")
        self.audio_store = audio_store
        self.emit = emit
        self.deadline_ms = deadline_ms
        self.analysers = analysers
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="turn-side")
        self.running = {}

    @classmethod
    def from_args(cls, args, emit):
        d_analyser = DAnalyser(args.speaker_config, args.speaker_templates, args.acoustic_config)
        b_config_path = args.b_flow_config or ROOT / "b_module" / "config" / "paralinguistic.json"
        b_config = _read(b_config_path)
        emotion = args.b_emotion
        if emotion != "none":
            options = b_config.setdefault("emotion", {})
            key = emotion + "_model"
            configured = options.get(key)
            candidates = (Path(b_config_path).resolve().parent / configured, ROOT / configured) if configured else ()
            model = next((path.resolve() for path in candidates if path.is_dir()), None)
            if model is None:
                emit({"type": "side_channel_config", "consumer": "B", "status": "unavailable",
                      "reason": "emotion_weights_not_local", "requested_emotion": emotion})
                emotion = "none"
            else:
                options[key] = str(model)
        b_analyser = partial(_analyze_b, config=b_config, backend=args.b_flow_backend, emotion=emotion)
        return cls(TurnAudioStore(args.work_dir / "turn-audio"), emit, deadline_ms=args.side_wait_ms,
                   analysers={"B": b_analyser, "D": d_analyser})

    def close(self):
        self.poll()
        self.pool.shutdown(wait=False)
        self.audio_store.close()

    def poll(self):
        for consumer, (key, future) in tuple(self.running.items()):
            if future.done():
                self._trace(key, consumer, "late")
                del self.running[consumer]

    def _trace(self, key, consumer, status, **extra):
        self.emit({"type": "side_channel", "session_id": key[0], "turn_id": key[1],
                   "consumer": consumer, "status": status, **extra})

    def _run(self, consumer, key, ready):
        try:
            events = self.analysers[consumer](ready)
            return monotonic(), events, None
        except Exception as exc:
            # An optional analyser must never prevent the reply for this turn.
            return monotonic(), [], type(exc).__name__
        finally:
            self.audio_store.release(key, consumer)

    def collect(self, final, ready_event):
        self.poll()
        key = final["session_id"], final["turn_id"]
        started = monotonic()
        if ready_event is None:
            if final["payload"]["status"] == "ok":
                self._trace(key, "B/D", "missing_audio")
            return []
        if final["payload"]["status"] != "ok":
            for consumer in ("B", "D"):
                self.audio_store.release(key, consumer)
            return []
        try:
            ready = parse_audio_ready(ready_event)
            if (ready.session_id, ready.turn_id) != key:
                raise ValueError("轮次音频与最终转写不匹配")
        except (ValueError, TypeError) as exc:
            for consumer in ("B", "D"):
                self.audio_store.release(key, consumer)
            self._trace(key, "B/D", "unavailable", error=type(exc).__name__)
            return []

        deadline = min(started, final["emitted_mono_ms"] / 1000) + self.deadline_ms / 1000
        submitted = {}
        for consumer in ("B", "D"):
            if consumer in self.running or consumer not in self.analysers:
                self.audio_store.release(key, consumer)
                self._trace(key, consumer, "busy" if consumer in self.running else "disabled")
                continue
            future = self.pool.submit(self._run, consumer, key, ready)
            submitted[consumer] = future
            self.running[consumer] = key, future
        if submitted:
            wait(submitted.values(), timeout=max(0, deadline - monotonic()))

        applied = []
        for consumer, future in submitted.items():
            if not future.done():
                self._trace(key, consumer, "timeout", wait_ms=round((monotonic() - started) * 1000, 1))
                continue
            del self.running[consumer]
            try:
                finished, events, error = future.result()
            except OSError as exc:
                self._trace(key, consumer, "unavailable", error=type(exc).__name__)
                continue
            if finished > deadline:
                self._trace(key, consumer, "late", wait_ms=round((monotonic() - started) * 1000, 1))
                continue
            self._trace(key, consumer, "unavailable" if error else "ready",
                        wait_ms=round((monotonic() - started) * 1000, 1), **({"error": error} if error else {}))
            applied.extend(event for event in events if (event["session_id"], event["turn_id"]) == key)
        return applied
