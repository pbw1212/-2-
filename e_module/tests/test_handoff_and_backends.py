"""Tests for Phase 3 HandoffStore, local doctor summary HTTP viewer, hint segmentation, and sherpa backends."""

from __future__ import annotations

import json
import threading
from pathlib import Path
from urllib.request import urlopen

import pytest

from e_module.doctor_summary_app import create_doctor_summary_server
from e_module.fetch_models import SHERPA_MODELS_DIR
from e_module.handoff_store import HandoffStore
from e_module.tts_backends import SherpaOnnxTTSEngine
from e_module.tts_frontend import build_hint_aware_segments, extract_clinic_entity_spans


def test_handoff_store_authorization_revision_and_filtering(tmp_path: Path):
    store = HandoffStore(tmp_path / "handoff.sqlite3")
    assert store.read_handoff("missing-id") == {"status": "not_found", "summary_id": "missing-id"}

    # Save revision 1 with forbidden unverified keys that must be stripped
    store.save_summary(
        summary_id="sum-01",
        session_id="s-01",
        revision=1,
        fields={
            "chief_complaint": {"value": "咳嗽", "source": "self_report"},
            "duration": {"value": "两天", "source": "self_report"},
            "emotion": {"value": "anxious", "source": "self_report"},
            "voiceprint_score": {"value": "0.88", "source": "self_report"},
        },
        unconfirmed_fields=["current_medication", "chief_complaint", "raw_audio_ref"],
        shared=False,
    )

    unshared = store.read_handoff("sum-01")
    assert unshared == {"status": "not_shared", "summary_id": "sum-01"}
    assert "fields" not in unshared

    # Mismatched revision must NOT authorize
    assert store.authorize_handoff("sum-01", revision=99) is False
    assert store.read_handoff("sum-01")["status"] == "not_shared"

    # Matching revision authorizes and exposes exactly standard keys
    assert store.authorize_handoff("sum-01", revision=1) is True
    shared = store.read_handoff("sum-01")
    assert set(shared.keys()) == {"status", "summary_id", "revision", "fields", "unconfirmed_fields"}
    assert shared["status"] == "shared"
    assert shared["revision"] == 1
    assert set(shared["fields"].keys()) == {"chief_complaint", "duration"}
    assert shared["unconfirmed_fields"] == ["current_medication"]

    # Revision 2 edit revokes prior authorization automatically
    store.save_summary(
        summary_id="sum-01",
        session_id="s-01",
        revision=2,
        fields={
            "chief_complaint": {"value": "咳嗽", "source": "self_report"},
            "duration": {"value": "三天", "source": "self_report"},
        },
        shared=False,
    )
    assert store.read_handoff("sum-01") == {"status": "not_shared", "summary_id": "sum-01"}
    assert store.authorize_handoff("sum-01", revision=2) is True
    assert store.read_handoff("sum-01")["fields"]["duration"]["value"] == "三天"
    store.close()


def test_doctor_summary_http_endpoints(tmp_path: Path):
    store = HandoffStore(tmp_path / "ui.sqlite3")
    store.save_summary(
        summary_id="sum-ui-1",
        session_id="s-ui",
        revision=2,
        fields={"chief_complaint": {"value": "胸闷", "source": "self_report"}},
        shared=False,
    )
    server = create_doctor_summary_server(store, host="127.0.0.1", port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/") as resp:
            assert resp.status == 200
            html = resp.read().decode("utf-8")
            assert "复诊患者预问诊摘要" in html

        with urlopen(f"http://127.0.0.1:{port}/api/handoff/sum-ui-1") as resp:
            d1 = json.loads(resp.read().decode("utf-8"))
            assert d1["status"] == "not_shared"
            assert "fields" not in d1

        store.authorize_handoff("sum-ui-1", revision=2)
        with urlopen(f"http://127.0.0.1:{port}/api/latest") as resp:
            d2 = json.loads(resp.read().decode("utf-8"))
            assert d2["status"] == "shared"
            assert d2["revision"] == 2
            assert d2["fields"]["chief_complaint"]["value"] == "胸闷"
    finally:
        server.shutdown()
        server.server_close()
        store.close()


def test_hint_aware_segments_and_extra_key_fields():
    spans = extract_clinic_entity_spans(
        "我记的是持续三天,对吗?",
        extra_key_fields=[{"field": "duration", "spoken_text": "三天"}],
    )
    assert any(lbl == "duration" for _, _, lbl in spans)

    norm, segs = build_hint_aware_segments(
        "我记的是持续三天，对吗？",
        action="restate_confirm",
        speech_hints={"rate": "slow", "key_fields": [{"field": "duration", "spoken_text": "三天"}]},
    )
    assert "三天" in norm
    assert any(s.is_key_field and "三天" in s.text for s in segs)
    assert segs[-1].pause_after_ms == 0


@pytest.mark.parametrize("backend_name,subpath", [
    ("matcha_vocos", "matcha-icefall-zh-baker/model-steps-3.onnx"),
    ("vits_aishell3", "vits-icefall-zh-aishell3/model.onnx"),
])
def test_sherpa_backends_styles_and_cacheable_false(tmp_path: Path, backend_name: str, subpath: str):
    if not (SHERPA_MODELS_DIR / subpath).is_file():
        pytest.skip(f"{backend_name} offline weights not downloaded")

    engine = SherpaOnnxTTSEngine(
        backend=backend_name,
        models_dir=SHERPA_MODELS_DIR,
        num_threads=2,
        cache_dir=tmp_path / f"cache_{backend_name}",
    )
    for style in ("default", "slow_uniform", "field_protected"):
        out_wav = tmp_path / f"{backend_name}_{style}.wav"
        res = engine.synthesize(
            "我记的是持续三天，对吗？",
            out_wav,
            action="restate_confirm",
            cacheable=False,
            use_cache=True,
            speaking_style=style,
            speech_hints={"rate": "slow", "key_fields": [{"field": "duration", "spoken_text": "三天"}]},
        )
        assert out_wav.is_file() and out_wav.stat().st_size > 44
        assert res.cache_hit is False
    # Verify cacheable=False never populated disk cache
    assert list((tmp_path / f"cache_{backend_name}").glob("*.wav")) == []


def test_onnx_backends_do_not_import_torch(tmp_path: Path):
    import subprocess
    import sys

    code = (
        "import sys; "
        "from e_module.tts_backends import create_tts_engine; "
        "from e_module.fetch_models import SHERPA_MODELS_DIR; "
        "m = SHERPA_MODELS_DIR / 'matcha-icefall-zh-baker' / 'model-steps-3.onnx'; "
        "eng = create_tts_engine('matcha_vocos', num_threads=1) if m.is_file() else None; "
        "print('torch_loaded=' + str('torch' in sys.modules))"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert "torch_loaded=False" in res.stdout


def test_doctor_summary_revoke_and_session_isolation(tmp_path: Path):
    store = HandoffStore(tmp_path / "iso.sqlite3")
    store.save_summary(
        summary_id="sum-a",
        session_id="sess-a",
        revision=1,
        fields={"chief_complaint": {"value": "头疼", "source": "self_report"}, "duration": {"value": "两天", "source": "self_report"}},
        shared=False,
    )
    store.save_summary(
        summary_id="sum-a",
        session_id="sess-a",
        revision=2,
        fields={"chief_complaint": {"value": "头疼", "source": "self_report"}, "duration": {"value": "三天", "source": "self_report"}},
        unconfirmed_fields=["current_medication"],
        shared=False,
    )
    store.save_summary(
        summary_id="sum-b",
        session_id="sess-b",
        revision=1,
        fields={"chief_complaint": {"value": "膝痛", "source": "self_report"}},
        shared=False,
    )
    assert store.authorize_handoff("sum-a", revision=2) is True
    assert store.read_handoff("sum-a")["fields"]["duration"]["value"] == "三天"
    assert store.read_handoff("sum-b") == {"status": "not_shared", "summary_id": "sum-b"}

    # Revoke sum-a -> hides fields again while preserving record
    assert store.revoke_handoff("sum-a") is True
    revoked = store.read_handoff("sum-a")
    assert revoked == {"status": "not_shared", "summary_id": "sum-a"}
    assert "fields" not in revoked
    store.close()
