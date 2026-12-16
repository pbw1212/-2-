# -*- coding: utf-8 -*-
"""声纹与声音事件的单元测试（标准库 unittest）。"""
from __future__ import annotations

import os
import sys
import unittest

import numpy as np

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BASE not in sys.path:
    sys.path.insert(0, BASE)

from dmodule import audio_io, events as ev, sound_events as se, speaker  # noqa: E402
from dmodule.config import PolicyConfig, default_path, load_lexicon, load_profiles  # noqa: E402
from dmodule.draft import AMBIGUOUS, OK, Draft  # noqa: E402
from dmodule.policy import DialogManager  # noqa: E402
from dmodule.store import RegistrationStore  # noqa: E402

SR = audio_io.TARGET_SR


def tone(freq, seconds=2.0, amp=0.3):
    t = np.arange(int(SR * seconds)) / float(SR)
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def silence(seconds=2.0):
    return np.zeros(int(SR * seconds), dtype=np.float32)


def burst(start_s=1.0, dur_s=0.3, lo=200, hi=1000, total_s=3.0):
    rng = np.random.default_rng(7)
    n = int(SR * dur_s)
    noise = rng.normal(0, 1.0, n)
    freqs = np.fft.rfftfreq(n, 1.0 / SR)
    spec = np.fft.rfft(noise)
    spec[(freqs < lo) | (freqs > hi)] = 0
    y = np.fft.irfft(spec, n)
    y = y / (np.max(np.abs(y)) or 1.0) * 0.7
    out = np.zeros(int(SR * total_s), dtype=np.float32)
    a = int(SR * start_s)
    out[a:a + n] = y
    return out


class SpeakerTest(unittest.TestCase):
    def setUp(self):
        self.store = speaker.SpeakerTemplateStore(":memory:", model="spectral")
        self.store.path = ""
        self.matcher = speaker.SpeakerMatcher(
            self.store, {"threshold": 0.90, "min_voiced_ms": 1200})

    def test_no_templates(self):
        result = self.matcher.match(tone(220))
        self.assertEqual(result["match_status"], speaker.STATUS_NO_TEMPLATES)

    def test_too_short(self):
        self.matcher.enroll("p001", tone(220))
        result = self.matcher.match(tone(220, seconds=0.5))
        self.assertEqual(result["match_status"], speaker.STATUS_TOO_SHORT)

    def test_match_and_reject(self):
        self.matcher.enroll("p001", tone(220))
        self.matcher.enroll("p002", tone(1800))
        same = self.matcher.match(tone(220, amp=0.25))
        self.assertEqual(same["match_status"], speaker.STATUS_MATCHED)
        self.assertEqual(same["profile_id"], "p001")
        other = self.matcher.match(tone(3000))
        self.assertIn(other["match_status"],
                      (speaker.STATUS_BELOW, speaker.STATUS_MATCHED))
        self.assertGreater(same["similarity"], other["similarity"])

    def test_centroid_and_cosine(self):
        self.matcher.enroll("p001", tone(220))
        self.matcher.enroll("p001", tone(220, amp=0.2))
        centroid = self.store.centroid("p001")
        vector = self.matcher.backend.embed(tone(220))
        self.assertAlmostEqual(speaker.cosine(centroid, vector), 1.0, places=2)

    def test_eer_perfect(self):
        eer, threshold = speaker.compute_eer([0.9, 0.8, 0.2, 0.1], [1, 1, 0, 0])
        self.assertIsNotNone(eer)
        self.assertLessEqual(eer, 0.0 + 1e-9)


class FakeScorer(se.BaseScorer):
    name = "fake"

    def __init__(self, matrix):
        self.matrix = np.asarray(matrix, dtype=float)

    def score(self, samples, rate=SR):
        return self.matrix


class SoundEventTest(unittest.TestCase):
    def test_detect_and_payload(self):
        samples = burst(start_s=1.0)
        detector = se.SoundEventDetector()
        result = detector.detect(samples, SR, turn_id=2)
        self.assertEqual(result["turn_id"], 2)
        self.assertTrue(result["events"])
        event = result["events"][0]
        self.assertEqual(event["type"], "cough")
        self.assertLess(event["start_ms"], 1100)
        self.assertGreater(event["end_ms"], 1000)
        payload = ev.sound_event_payload(result["events"])
        self.assertEqual(payload["events"][0]["type"], "cough")

    def test_payload_rejects_unknown_type(self):
        with self.assertRaises(ev.SchemaError):
            ev.sound_event_payload([{"type": "sneeze", "start_ms": 0, "end_ms": 100}])

    def test_merge_close_windows(self):
        matrix = np.zeros((5, 2))
        matrix[0, 0] = 0.9
        matrix[1, 0] = 0.8
        matrix[4, 1] = 0.9
        detector = se.SoundEventDetector(
            scorer=FakeScorer(matrix),
            config={"threshold": 0.45, "window_ms": 960, "hop_ms": 480,
                    "merge_gap_ms": 520, "min_event_ms": 100, "refine": False})
        result = detector.detect(np.zeros(SR * 3, dtype=np.float32), SR)
        self.assertEqual(len(result["events"]), 2)
        self.assertEqual(result["events"][0]["type"], "cough")
        self.assertEqual(result["events"][1]["type"], "throat_clear")

    def test_clip_eval(self):
        items = [{"tag": "a", "label": "cough", "samples": burst(), "rate": SR}]
        detector = se.SoundEventDetector()
        summary, _ = se.evaluate_clips(items, detector)
        self.assertEqual(summary["cough"]["tp"], 1)

    def test_per_class_thresholds(self):
        """清嗓阈值可以低于咳嗽阈值，两个类别互不借用阈值。"""
        matrix = np.zeros((3, 2))
        matrix[0, 0] = 0.60
        matrix[1, 1] = 0.20
        detector = se.SoundEventDetector(
            scorer=FakeScorer(matrix),
            config={"threshold": 0.65, "thresholds": {"cough": 0.65, "throat_clear": 0.15},
                    "window_ms": 960, "hop_ms": 480, "merge_gap_ms": 520,
                    "min_event_ms": 100, "refine": False})
        result = detector.detect(np.zeros(SR * 2, dtype=np.float32), SR)
        self.assertEqual([event["type"] for event in result["events"]],
                         ["throat_clear"])
        self.assertEqual(result["thresholds"]["cough"], 0.65)
        self.assertEqual(result["thresholds"]["throat_clear"], 0.15)

    def test_detect_from_scores_matches_detect(self):
        """预计算分数入口与生产入口共用合并逻辑。"""
        matrix = np.zeros((5, 2))
        matrix[0, 0] = 0.9
        matrix[1, 0] = 0.8
        matrix[3, 1] = 0.4
        scorer = FakeScorer(matrix)
        config = {"threshold": 0.5, "thresholds": {"cough": 0.5, "throat_clear": 0.2},
                  "window_ms": 960, "hop_ms": 480, "merge_gap_ms": 520,
                  "min_event_ms": 100, "refine": False}
        detector = se.SoundEventDetector(scorer=scorer, config=config)
        samples = np.zeros(SR * 3, dtype=np.float32)
        self.assertEqual(detector.detect(samples, SR)["events"],
                         detector.detect_from_scores(matrix, samples, SR)["events"])


class PolicyOrderTest(unittest.TestCase):
    def test_ambiguous_before_missing(self):
        """歧义日期不能被“缺科室”盖住，澄清话术要能走到。"""
        lexicon = load_lexicon(default_path("config", "lexicon.json"))
        profiles = load_profiles(default_path("config", "profiles.json"))
        manager = DialogManager(RegistrationStore(":memory:"), lexicon, profiles,
                                PolicyConfig(clarify_ambiguous=True))
        draft = Draft("s1", "REG-0001")
        draft.slots["department"].value = "rehab"
        draft.slots["department"].status = OK
        draft.slots["date"].raw = "周四"
        draft.slots["date"].status = AMBIGUOUS
        draft.slots["date"].candidates = [
            {"value": "2026-11-27", "raw": "本周五", "label": "本周五"},
            {"value": "2026-12-04", "raw": "下周五", "label": "下周五"}]
        field, reason = manager._pending_slot(draft)
        self.assertEqual((field, reason), ("date", "ambiguous"))
        text = manager._clarify_date_text(draft)
        self.assertIn("哪一周的周四", text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
