"""Localhost-only read-only doctor summary viewer for Phase 3 handoff verification."""

from __future__ import annotations

import argparse
import json
import sys
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional
from urllib.parse import unquote, urlparse

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from e_module.config import OUTPUTS_DIR
from e_module.handoff_store import HANDOFF_FIELD_KEYS, HANDOFF_FIELD_LABELS, HandoffStore

DEFAULT_HANDOFF_DB = OUTPUTS_DIR / "handoff_summaries.sqlite3"


def _build_html_page() -> str:
    labels_json = json.dumps(HANDOFF_FIELD_LABELS, ensure_ascii=False)
    keys_json = json.dumps(list(HANDOFF_FIELD_KEYS), ensure_ascii=False)
    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>离线复诊助手 · 本机医生端摘要（只读）</title>
  <style>
    :root {{
      --bg: #f4f7f9;
      --card: #ffffff;
      --ink: #162430;
      --muted: #5a6b7b;
      --line: #dbe3ea;
      --ok-bg: #e7f6ee;
      --ok-ink: #126b3d;
      --warn-bg: #fff4e5;
      --warn-ink: #8a4b00;
      --err-bg: #fdecec;
      --err-ink: #8f1d1d;
      --accent: #185abc;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 24px;
      font-family: -apple-system, BlinkMacSystemFont, "PingFang SC", "Noto Sans CJK SC", sans-serif;
      background: var(--bg);
      color: var(--ink);
      line-height: 1.55;
    }}
    .wrap {{ max-width: 960px; margin: 0 auto; }}
    .header {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 12px; margin-bottom: 18px;
    }}
    h1 {{ font-size: 22px; margin: 0; }}
    .sub {{ font-size: 13px; color: var(--muted); }}
    .toolbar {{
      display: flex; flex-wrap: wrap; gap: 10px; align-items: center;
      background: var(--card); border: 1px solid var(--line); border-radius: 10px;
      padding: 12px 16px; margin-bottom: 16px;
    }}
    select, button {{
      font-size: 14px; padding: 7px 12px; border-radius: 7px; border: 1px solid var(--line);
      background: #fff; color: var(--ink);
    }}
    button {{ cursor: pointer; font-weight: 600; }}
    button.primary {{ background: var(--accent); color: #fff; border-color: var(--accent); }}
    button.danger {{ background: #fff; color: var(--err-ink); border-color: #e4b5b5; }}
    .card {{
      background: var(--card); border: 1px solid var(--line); border-radius: 12px;
      padding: 20px; box-shadow: 0 2px 10px rgba(20, 40, 60, 0.04);
    }}
    .status-bar {{
      display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center;
      gap: 10px; padding-bottom: 14px; border-bottom: 1px solid var(--line); margin-bottom: 16px;
    }}
    .badge {{
      display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 13px; font-weight: 600;
    }}
    .badge.shared {{ background: var(--ok-bg); color: var(--ok-ink); }}
    .badge.not_shared {{ background: var(--warn-bg); color: var(--warn-ink); }}
    .badge.not_found, .badge.cleared {{ background: var(--err-bg); color: var(--err-ink); }}
    .meta {{ font-size: 14px; color: var(--muted); }}
    .meta strong {{ color: var(--ink); }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; }}
    th, td {{
      text-align: left; padding: 10px 12px; border-bottom: 1px solid var(--line); font-size: 15px;
    }}
    th {{ width: 180px; color: var(--muted); font-weight: 600; background: #fafcfe; }}
    .src-tag {{
      display: inline-block; font-size: 12px; padding: 2px 8px; border-radius: 6px;
      background: #eef3fb; color: #1b4d89; margin-left: 8px;
    }}
    .unconfirmed {{
      margin-top: 16px; padding: 12px 14px; border-radius: 8px;
      background: var(--warn-bg); color: var(--warn-ink); font-size: 14px;
    }}
    .empty-box {{
      padding: 28px 16px; text-align: center; color: var(--muted); font-size: 15px;
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <div class="header">
      <div>
        <h1>复诊患者预问诊摘要（本机医生端 · 只读）</h1>
        <div class="sub">仅展示患者确认保存并明确授权交接的版本；未核实声音事件、情绪标签与声纹原始分不进入摘要。</div>
      </div>
      <div class="sub" id="pollState">本机离线刷新中</div>
    </div>

    <div class="toolbar">
      <label for="summarySelect">摘要记录：</label>
      <select id="summarySelect"><option value="">-- 选择或自动显示最新已授权 --</option></select>
      <button class="primary" id="refreshBtn">刷新状态</button>
      <button class="danger" id="clearBtn">结束查看 / 清空当前页</button>
    </div>

    <div class="card" id="summaryCard">
      <div class="status-bar">
        <span class="badge not_found" id="statusBadge">加载中...</span>
        <div class="meta" id="metaLine">summary_id: - | revision: -</div>
      </div>
      <div id="contentArea" class="empty-box">正在检查本地摘要状态...</div>
    </div>
  </div>

  <script>
    const FIELD_KEYS = {keys_json};
    const FIELD_LABELS = {labels_json};
    const SOURCE_LABELS = {{
      "self_report": "本次自述",
      "confirmed_history": "已确认既往史",
      "confirmed_acoustic": "本人核实的声音"
    }};

    let selectedId = new URLSearchParams(window.location.search).get("summary_id") || "";
    let viewCleared = false;

    function clearDisplay(reasonText) {{
      const badge = document.getElementById("statusBadge");
      const meta = document.getElementById("metaLine");
      const area = document.getElementById("contentArea");
      badge.className = "badge cleared";
      badge.textContent = "已结束查看";
      meta.innerHTML = "summary_id: <strong>-</strong> | revision: <strong>-</strong>";
      area.innerHTML = `<div class="empty-box">${{reasonText}}</div>`;
    }}

    function renderHandoff(data) {{
      const badge = document.getElementById("statusBadge");
      const meta = document.getElementById("metaLine");
      const area = document.getElementById("contentArea");
      const status = data.status || "not_found";
      const sid = data.summary_id || "-";
      const rev = (data.revision !== undefined && data.revision !== null) ? data.revision : "-";

      badge.className = `badge ${{status}}`;
      if (status === "shared") {{
        badge.textContent = "已授权交接（可读）";
        meta.innerHTML = `summary_id: <strong>${{sid}}</strong> | revision: <strong>v${{rev}}</strong>`;
        const fields = data.fields || {{}};
        let rowsHtml = "<table><tbody>";
        for (const key of FIELD_KEYS) {{
          if (fields[key]) {{
            const item = fields[key];
            const srcTxt = SOURCE_LABELS[item.source] || item.source || "";
            rowsHtml += `<tr><th>${{FIELD_LABELS[key] || key}}</th><td>${{escapeHtml(item.value)}}<span class="src-tag">${{escapeHtml(srcTxt)}}</span></td></tr>`;
          }}
        }}
        rowsHtml += "</tbody></table>";
        const unconf = data.unconfirmed_fields || [];
        let unconfHtml = "";
        if (unconf.length > 0) {{
          const names = unconf.map(k => FIELD_LABELS[k] || k).join("、");
          unconfHtml = `<div class="unconfirmed"><strong>未确认 / 待医生核实项：</strong>${{escapeHtml(names)}}</div>`;
        }}
        area.innerHTML = rowsHtml + unconfHtml;
      }} else if (status === "not_shared") {{
        badge.textContent = "尚未授权交接";
        meta.innerHTML = `summary_id: <strong>${{sid}}</strong> | revision: <strong>-</strong>`;
        area.innerHTML = `<div class="empty-box">患者尚未完成确认或未授权向医护端展示当前摘要（内容已隐藏）。</div>`;
      }} else {{
        badge.textContent = "暂无摘要";
        meta.innerHTML = `summary_id: <strong>${{sid}}</strong> | revision: <strong>-</strong>`;
        area.innerHTML = `<div class="empty-box">本地尚无匹配的预问诊交接摘要。</div>`;
      }}
    }}

    function escapeHtml(str) {{
      return String(str)
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;");
    }}

    async function refreshListAndView() {{
      try {{
        const listResp = await fetch("/api/handoffs");
        const listData = await listResp.json();
        const sel = document.getElementById("summarySelect");
        const prev = selectedId;
        sel.innerHTML = '<option value="">-- 自动跟踪最新摘要 --</option>';
        for (const item of (listData.handoffs || [])) {{
          const opt = document.createElement("option");
          opt.value = item.summary_id;
          const tag = item.status === "shared" ? "已授权" : "未授权";
          opt.textContent = `${{item.summary_id}} (v${{item.revision}} · ${{tag}})`;
          if (item.summary_id === prev) opt.selected = true;
          sel.appendChild(opt);
        }}

        if (viewCleared) return;
        const url = selectedId ? `/api/handoff/${{encodeURIComponent(selectedId)}}` : "/api/latest";
        const resp = await fetch(url);
        const data = await resp.json();
        renderHandoff(data);
        document.getElementById("pollState").textContent = "本机离线同步正常 · " + new Date().toLocaleTimeString();
      }} catch (e) {{
        document.getElementById("pollState").textContent = "等待本机服务响应...";
      }}
    }}

    document.getElementById("summarySelect").addEventListener("change", (ev) => {{
      selectedId = ev.target.value;
      viewCleared = false;
      clearDisplay("正在切换摘要并清理上一位患者显示内容...");
      refreshListAndView();
    }});

    document.getElementById("refreshBtn").addEventListener("click", () => {{
      viewCleared = false;
      refreshListAndView();
    }});

    document.getElementById("clearBtn").addEventListener("click", () => {{
      viewCleared = true;
      selectedId = "";
      document.getElementById("summarySelect").value = "";
      clearDisplay("已结束本次查看，屏幕内容已清除。");
    }});

    refreshListAndView();
    setInterval(refreshListAndView, 2000);
  </script>
</body>
</html>
"""


def create_doctor_summary_server(
    store: HandoffStore,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    """Create a localhost-only ThreadingHTTPServer exposing read-only handoff endpoints."""
    html_bytes = _build_html_page().encode("utf-8")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_json(self, payload: Dict[str, Any], status: int = HTTPStatus.OK) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/" or path == "/index.html":
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)
                return

            if path == "/api/handoffs":
                self._send_json({"handoffs": store.list_handoffs()})
                return

            if path == "/api/latest":
                self._send_json(store.latest_shared_handoff())
                return

            if path.startswith("/api/handoff/"):
                summary_id = unquote(path[len("/api/handoff/") :]).strip()
                if not summary_id:
                    self._send_json({"status": "not_found"}, status=HTTPStatus.BAD_REQUEST)
                    return
                self._send_json(store.read_handoff_meta(summary_id))
                return

            self._send_json({"error": "not_found"}, status=HTTPStatus.NOT_FOUND)

    return ThreadingHTTPServer((host, port), _Handler)


def seed_demo_handoffs(store: HandoffStore) -> None:
    """Populate deterministic synthetic clinic summaries for offline UI demonstration."""
    store.save_summary(
        summary_id="sum-demo-01",
        session_id="demo-01",
        revision=2,
        fields={
            "chief_complaint": {"value": "咳嗽、咽部不适", "source": "self_report"},
            "body_site": {"value": "咽部及下呼吸道", "source": "self_report"},
            "duration": {"value": "持续三天", "source": "self_report"},
            "triggers": {"value": "受凉后加重", "source": "self_report"},
            "current_medication": {"value": "既往服用氨氯地平（降压）", "source": "confirmed_history"},
        },
        unconfirmed_fields=["onset", "associated_symptoms"],
        shared=True,
        confirmed_reply_id="r3-1",
        confirmed_turn_id=3,
        spoken_confirm_text="我记的是咳嗽持续三天，对吗？",
    )
    store.save_summary(
        summary_id="sum-demo-pending",
        session_id="demo-02",
        revision=1,
        fields={
            "chief_complaint": {"value": "右膝关节疼痛", "source": "self_report"},
            "duration": {"value": "一周", "source": "self_report"},
        },
        unconfirmed_fields=["current_medication"],
        shared=False,
    )


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run local read-only Phase 3 doctor summary server.")
    parser.add_argument("--db", type=Path, default=DEFAULT_HANDOFF_DB)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--demo-seed", action="store_true", help="Seed synthetic demo summaries before serving")
    args = parser.parse_args(argv)

    store = HandoffStore(args.db)
    if args.demo_seed:
        seed_demo_handoffs(store)

    server = create_doctor_summary_server(store, host=args.host, port=args.port)
    print(f"本机医生端只读摘要页已启动：http://{args.host}:{args.port}/ （数据库：{args.db}）", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        store.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
