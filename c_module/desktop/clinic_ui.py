"""Local entry points for E's views with C's continuous service menu."""
import argparse
from pathlib import Path

from e_module.handoff_store import HandoffStore


class CurrentHandoffs(HandoffStore):
    def __init__(self, db_path):
        super().__init__(db_path)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS clinic_view (id INTEGER PRIMARY KEY, previous_row INTEGER NOT NULL)"
        )

    def start_visit(self):
        # A fresh visit has no visible summary, even before the first draft.
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO clinic_view SELECT 1, COALESCE(MAX(rowid), 0) FROM handoff_summaries"
            )

    def latest_shared_handoff(self):
        # The E viewer calls this for automatic tracking. An update to an old
        # record must not switch the patient. Never bypass E's consent check.
        row = self._conn.execute(
            "SELECT summary_id FROM handoff_summaries "
            "WHERE rowid > COALESCE((SELECT previous_row FROM clinic_view WHERE id=1), 0) "
            "ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        return self.read_handoff_meta(row[0]) if row else {"status": "not_found"}


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("view", choices=("doctor", "ui"))
    parser.add_argument("--db", type=Path, default=Path("integration/runtime/live/handoff.sqlite3"))
    parser.add_argument("--port", type=int)
    parser.add_argument("--lazy-models", action="store_true", help="test UI without real synthesis")
    parser.add_argument("--quality-guard", action="store_true")
    args = parser.parse_args(argv)
    if args.view == "doctor":
        from e_module.doctor_summary_app import create_doctor_summary_server
        runtime = CurrentHandoffs(args.db)
        create, port, path = create_doctor_summary_server, 8765, "/"
    else:
        from e_module.multimodal_app import create_multimodal_server
        from .continuous_ui import ContinuousUI
        if args.lazy_models and args.quality_guard:
            parser.error("质量检查需要真实语音合成")
        runtime = ContinuousUI(db_path=args.db, lazy_models=args.lazy_models,
                               enable_quality_guard=args.quality_guard)
        create, port, path = create_multimodal_server, 8766, "/patient"
    try:
        with create(runtime, host="127.0.0.1", port=args.port or port) as server:
            print(f"http://127.0.0.1:{server.server_port}{path}", flush=True)
            server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runtime.close()


if __name__ == "__main__":
    main()
