"""本机标注页：逐条确认/修正句中停顿，标完自动写回仓库。

    python -m b_module.tools.label_server            # 打开 http://127.0.0.1:8777

页面做的事：
* 左侧列出 SeniorTalk 切好的 16 轮（音频 + 转写原文）；
* 每条显示"转写句界给出的参考停顿"（灰色），供你确认或修正；
* 用播放器定位，点"标起点/标终点"记录（蓝色），可撤销、可清空；
* 按"保存本段"或"保存全部"后，写入 ``data/flow/human_pauses.json``。

只绑定 127.0.0.1，不对外；音频从 ``.cache`` 只读提供。
"""

from __future__ import annotations

import argparse
import json
import mimetypes
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import unquote, urlparse

from b_module import paths

DEFAULT_MANIFEST = paths.CACHE_DIR / "datasets" / "SeniorTalk" / "turns" / "manifest.json"
DEFAULT_LABELS = paths.DATA_DIR / "flow" / "human_pauses.json"
MANIFEST = DEFAULT_MANIFEST
LABELS_PATH = DEFAULT_LABELS
PAGE_PATH = Path(__file__).with_name("label_page.html")

STATUS_OK = "已标"
STATUS_TODO = "未标"


def set_paths(manifest: Optional[Path] = None, labels: Optional[Path] = None) -> None:
    """测试或换数据集时改路径。"""
    global MANIFEST, LABELS_PATH
    if manifest:
        MANIFEST = Path(manifest)
    if labels:
        LABELS_PATH = Path(labels)


def load_items() -> List[Dict[str, Any]]:
    if not MANIFEST.is_file():
        raise FileNotFoundError(f"缺少轮次清单 {MANIFEST}，先跑 tools/prepare_seniortalk")
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    items: List[Dict[str, Any]] = []
    for turn in manifest["turns"]:
        items.append({
            "item_id": turn["turn_id"],
            "audio": turn["audio"],
            "duration_ms": turn["audio_duration_ms"],
            "speaker": turn["speaker"],
            "transcript": "，".join(u["text"] for u in turn["utterances"]),
            "reference_pauses": turn.get("pauses", []),
            "reference_source": "transcript",
        })
    return items


def load_labels() -> Dict[str, Any]:
    if LABELS_PATH.is_file():
        return json.loads(LABELS_PATH.read_text(encoding="utf-8"))
    return {"schema_version": 1, "annotator": "", "items": {}}


def save_labels(data: Dict[str, Any]) -> None:
    LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = LABELS_PATH.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(LABELS_PATH)


def merge_label(data: Dict[str, Any], item_id: str, pauses: List[Dict[str, float]],
                note: str = "", verdict: str = "confirmed") -> Dict[str, Any]:
    """把一条标注并进总表；pauses 必须是升序、非负、终点大于起点。"""
    cleaned: List[Dict[str, float]] = []
    for pause in sorted(pauses, key=lambda p: float(p["start_ms"])):
        start, end = float(pause["start_ms"]), float(pause["end_ms"])
        if start < 0 or end <= start:
            raise ValueError(f"停顿区间不合法：{start} → {end}")
        cleaned.append({"start_ms": round(start, 1), "end_ms": round(end, 1)})
    data.setdefault("items", {})[item_id] = {
        "pauses": cleaned,
        "verdict": verdict,
        "note": note,
        "annotated_at": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
    }
    return data


def summary(items: List[Dict[str, Any]], labels: Dict[str, Any]) -> Dict[str, Any]:
    done = labels.get("items", {})
    return {
        "total": len(items),
        "annotated": sum(1 for item in items if item["item_id"] in done),
        "items": [{"item_id": item["item_id"],
                   "status": STATUS_OK if item["item_id"] in done else STATUS_TODO}
                  for item in items],
    }


class Handler(BaseHTTPRequestHandler):
    server_version = "BLabel/1.0"

    def log_message(self, fmt: str, *args: Any) -> None:  # 安静一点
        return

    # ---------------------------------------------------------------- 路由
    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            return self._send_bytes(PAGE_PATH.read_bytes(), "text/html; charset=utf-8")
        if path == "/api/items":
            return self._send_json({"items": load_items(), "labels": load_labels(),
                                    "summary": summary(load_items(), load_labels())})
        if path.startswith("/audio/"):
            return self._serve_audio(unquote(path[len("/audio/"):]))
        self._send_json({"error": "not found"}, status=404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        if path != "/api/labels":
            return self._send_json({"error": "not found"}, status=404)
        try:
            length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(length) or b"{}")
            item_id = payload["item_id"]
            if payload.get("annotator"):
                data = load_labels()
                data["annotator"] = str(payload["annotator"])
            else:
                data = load_labels()
            merge_label(data, item_id, payload.get("pauses", []),
                        note=str(payload.get("note", "")),
                        verdict=str(payload.get("verdict", "confirmed")))
            save_labels(data)
            self._send_json({"ok": True, "saved": item_id,
                             "summary": summary(load_items(), data)})
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            self._send_json({"error": str(exc)}, status=400)

    # ---------------------------------------------------------------- 工具
    def _serve_audio(self, rel: str) -> None:
        target = (paths.REPO_ROOT / rel).resolve()
        cache = (paths.CACHE_DIR / "datasets").resolve()
        if cache not in target.parents or not target.is_file():
            return self._send_json({"error": "audio not found"}, status=404)
        ctype = mimetypes.guess_type(target.name)[0] or "audio/wav"
        self._send_bytes(target.read_bytes(), ctype)

    def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
        self._send_bytes(json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                         "application/json; charset=utf-8", status)

    def _send_bytes(self, body: bytes, ctype: str, status: int = 200) -> None:
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m b_module.tools.label_server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8777)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    args = parser.parse_args(argv)

    set_paths(args.manifest, args.labels)
    items = load_items()
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f"标注页已启动：http://{args.host}:{args.port}  （{len(items)} 条待标）", flush=True)
    print(f"结果写入：{LABELS_PATH}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("已停止", flush=True)
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


