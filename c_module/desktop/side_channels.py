"""Run the existing B and D analysers within the turn's response deadline."""

from functools import partial
from importlib import import_module
import json
from math import isfinite
from pathlib import Path

from a_module.module_a.stage2.turn_audio import TurnAudioStore
from b_module.paralinguistic.audio import load_audio
from c_module.nlu import make_event
from integration.side_channels import TurnSideChannels, _analyze_b


ROOT = Path(__file__).resolve().parents[2]
D_CODE = ROOT / "d_module_3" / "01_代码"
D_PACKAGE = "d_module_3.01_代码.dmodule."


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def _d_config(path, default, path_key):
    config = _read(path or D_CODE / "config" / default)
    if config.get(path_key):
        config[path_key] = str(D_CODE / config[path_key])
    return config


def _sound_detector(module, config):
    if config.get("model") != "yamnet":
        return module.SoundEventDetector(config=config)
    # Reuse D's windowing, scoring, thresholds and event merging on devices
    # with a small TFLite interpreter but no full TensorFlow distribution.
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            return module.SoundEventDetector(config=config)

    class LiteScorer(module.YamnetScorer):
        def __init__(self):
            self.interpreter = Interpreter(model_content=Path(config["yamnet_model"]).read_bytes(), num_threads=1)
            self.interpreter.allocate_tensors()
            detail = self.interpreter.get_input_details()[0]
            self.input_shape, self.input_index = detail["shape"], detail["index"]
            self.output_index = self.interpreter.get_output_details()[0]["index"]
            self.cough_index = config["cough_index"]
            self.throat_index = config["throat_index"]

    return module.SoundEventDetector(config=config, scorer=LiteScorer())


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
        # Continue accepting the pre-migration location for existing spectral templates.
        if not speaker_templates and not speaker_config and not templates.exists():
            templates = ROOT / "d_module_2" / "01_代码" / "config" / "speaker_templates.json"
        self.unavailable = {}
        try:
            store = speaker.SpeakerTemplateStore(templates, model=config.get("model", "spectral"))
            if store.profiles and store.model != config.get("model", "spectral"):
                raise ValueError("声纹模板与模型不匹配")
            self.matcher = speaker.SpeakerMatcher(store, config)
        except (ImportError, OSError, RuntimeError, ValueError) as exc:
            self.matcher = None
            self.unavailable["speaker"] = type(exc).__name__
        config = _d_config(acoustic_config, "sound_events.json", "yamnet_model")
        try:
            self.detector = _sound_detector(sound_events, config)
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
                profile["model"] = match.get("model")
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


class ClinicChannels(TurnSideChannels):
    @classmethod
    def from_args(cls, args, emit):
        d_analyser = DAnalyser(args.speaker_config, args.speaker_templates, args.acoustic_config)
        if getattr(args, "require_d_models", False) and (
            not d_analyser.matcher or d_analyser.matcher.backend.name != "campp" or
            not d_analyser.detector or d_analyser.detector.scorer.name != "yamnet"
        ):
            raise ValueError(f"增强模式需要 CAM++ 和 YAMNet，请检查权重、模板和推理依赖 {d_analyser.unavailable}")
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
        emit({"type": "side_channel_config", "consumer": "B", "flow": args.b_flow_backend, "emotion": emotion})
        emit({"type": "side_channel_config", "consumer": "D",
              "speaker": d_analyser.matcher.backend.name if d_analyser.matcher else None,
              "enrolled": len(d_analyser.matcher.store.profiles) if d_analyser.matcher else 0,
              "acoustic": d_analyser.detector.scorer.name if d_analyser.detector else None,
              "unavailable": d_analyser.unavailable})
        b_analyser = partial(_analyze_b, config=b_config, backend=args.b_flow_backend, emotion=emotion)
        return cls(TurnAudioStore(args.work_dir / "turn-audio"), emit, deadline_ms=args.side_wait_ms,
                   analysers={"B": b_analyser, "D": d_analyser})
