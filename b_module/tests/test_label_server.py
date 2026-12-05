"""标注页服务端的测试（不启动真实端口，除一个集成用例）。"""

from __future__ import annotations

import json
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from b_module.tools import label_server as srv


def write_manifest(tmp_path: Path) -> Path:
    manifest = {"schema_version": 1, "turns": [
        {"turn_id": "t1", "audio": "b_module/x.wav", "audio_duration_ms": 4000.0,
         "speaker": "241", "utterances": [{"text": "我想约康复科"}],
         "pauses": [{"start_ms": 1000.0, "end_ms": 1800.0}]},
        {"turn_id": "t2", "audio": "b_module/y.wav", "audio_duration_ms": 3000.0,
         "speaker": "250", "utterances": [{"text": "对"}], "pauses": []},
    ]}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return path


@pytest.fixture
def env(tmp_path, monkeypatch):
    manifest = write_manifest(tmp_path)
    labels = tmp_path / "labels.json"
    srv.set_paths(manifest, labels)
    yield tmp_path, labels
    srv.set_paths(srv.DEFAULT_MANIFEST, srv.DEFAULT_LABELS)


def test_load_items_flattens_transcript(env):
    items = srv.load_items()
    assert len(items) == 2
    assert items[0]["item_id"] == "t1"
    assert items[0]["transcript"] == "我想约康复科"
    assert items[0]["reference_pauses"][0]["start_ms"] == 1000.0


def test_merge_label_sorts_and_validates():
    data = {"items": {}}
    srv.merge_label(data, "t1", [{"start_ms": 2000, "end_ms": 2600},
                                 {"start_ms": 1000, "end_ms": 1500}], note="ok")
    pauses = data["items"]["t1"]["pauses"]
    assert [p["start_ms"] for p in pauses] == [1000.0, 2000.0]
    with pytest.raises(ValueError):
        srv.merge_label(data, "t2", [{"start_ms": 900, "end_ms": 900}])
    with pytest.raises(ValueError):
        srv.merge_label(data, "t2", [{"start_ms": -5, "end_ms": 100}])


def test_save_and_load_roundtrip(env):
    _, labels = env
    data = srv.load_labels()
    srv.merge_label(data, "t1", [{"start_ms": 1000, "end_ms": 1700}])
    srv.save_labels(data)
    assert labels.is_file()
    again = srv.load_labels()
    assert again["items"]["t1"]["pauses"][0]["end_ms"] == 1700.0


def test_summary_counts(env):
    items = srv.load_items()
    data = {"items": {"t1": {"pauses": []}}}
    report = srv.summary(items, data)
    assert report["total"] == 2
    assert report["annotated"] == 1


def test_http_roundtrip(env):
    server = ThreadingHTTPServer(("127.0.0.1", 0), srv.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        with urllib.request.urlopen(base + "/api/items", timeout=5) as resp:
            payload = json.loads(resp.read())
        assert len(payload["items"]) == 2

        body = json.dumps({"item_id": "t2", "pauses": [], "annotator": "tester"}).encode()
        req = urllib.request.Request(base + "/api/labels", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            saved = json.loads(resp.read())
        assert saved["ok"] is True
        assert saved["summary"]["annotated"] == 1

        with urllib.request.urlopen(base + "/", timeout=5) as resp:
            assert b"<html" in resp.read().lower()
    finally:
        server.shutdown()
        server.server_close()


def test_http_rejects_bad_payload(env):
    server = ThreadingHTTPServer(("127.0.0.1", 0), srv.Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        body = json.dumps({"item_id": "t1",
                           "pauses": [{"start_ms": 500, "end_ms": 100}]}).encode()
        req = urllib.request.Request(base + "/api/labels", data=body, method="POST",
                                     headers={"Content-Type": "application/json"})
        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(req, timeout=5)
        assert excinfo.value.code == 400
    finally:
        server.shutdown()
        server.server_close()
