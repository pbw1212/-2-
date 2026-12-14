"""Local SQLite store and authorization gate for Phase 3 doctor handoff summaries."""

from __future__ import annotations

import datetime
import json
import sqlite3
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

HANDOFF_FIELD_KEYS = (
    "chief_complaint",
    "body_site",
    "onset",
    "duration",
    "triggers",
    "associated_symptoms",
    "current_medication",
    "medication_change",
    "acoustic_events",
)

HANDOFF_FIELD_LABELS = {
    "chief_complaint": "主诉",
    "body_site": "部位",
    "onset": "起病时间",
    "duration": "持续时间",
    "triggers": "诱因",
    "associated_symptoms": "伴随症状",
    "current_medication": "当前用药",
    "medication_change": "近期用药变化",
    "acoustic_events": "本人确认的声音",
}

VALID_HANDOFF_SOURCES = ("self_report", "confirmed_history", "confirmed_acoustic")


def _utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).replace(microsecond=0).isoformat()


def _sanitize_fields(fields: Dict[str, Any]) -> Dict[str, Dict[str, str]]:
    """Keep only standard clinical handoff fields with verified source metadata."""
    cleaned: Dict[str, Dict[str, str]] = {}
    if not isinstance(fields, dict):
        return cleaned
    for key in HANDOFF_FIELD_KEYS:
        entry = fields.get(key)
        if not isinstance(entry, dict):
            continue
        val = entry.get("value")
        src = entry.get("source", "self_report")
        if not isinstance(val, str) or not val.strip():
            continue
        if src not in VALID_HANDOFF_SOURCES:
            raise ValueError(f"Invalid handoff field source '{src}' for '{key}'")
        cleaned[key] = {"value": val.strip(), "source": src}
    return cleaned


def _sanitize_unconfirmed(unconfirmed: Optional[Iterable[str]], confirmed_fields: Dict[str, Any]) -> List[str]:
    """Keep only valid unconfirmed field names not already present in confirmed_fields."""
    if not unconfirmed:
        return []
    out: List[str] = []
    for key in unconfirmed:
        if key in HANDOFF_FIELD_KEYS and key not in confirmed_fields and key not in out:
            out.append(key)
    return out


class HandoffStore:
    """SQLite-backed read-only handoff summary registry enforcing patient authorization & revision checks."""

    def __init__(self, db_path: Path | str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS handoff_summaries (
                    summary_id TEXT PRIMARY KEY,
                    session_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    fields_json TEXT NOT NULL,
                    unconfirmed_fields_json TEXT NOT NULL,
                    shared INTEGER NOT NULL DEFAULT 0,
                    confirmed_reply_id TEXT,
                    confirmed_turn_id INTEGER,
                    spoken_confirm_text TEXT,
                    updated_at TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS handoff_revisions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    summary_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    revision INTEGER NOT NULL,
                    event_type TEXT NOT NULL,
                    fields_json TEXT NOT NULL,
                    changes_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def save_summary(
        self,
        *,
        summary_id: str,
        session_id: str,
        revision: int,
        fields: Dict[str, Any],
        unconfirmed_fields: Optional[Iterable[str]] = None,
        shared: bool = False,
        confirmed_reply_id: Optional[str] = None,
        confirmed_turn_id: Optional[int] = None,
        spoken_confirm_text: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Save or update a confirmed clinical summary revision.

        Any revision update resets shared=False unless shared=True is explicitly provided,
        requiring fresh patient consent after edits.
        """
        if not summary_id or not isinstance(summary_id, str):
            raise ValueError("summary_id must be a non-empty string")
        if not session_id or not isinstance(session_id, str):
            raise ValueError("session_id must be a non-empty string")
        rev = int(revision)
        if rev < 1:
            raise ValueError("revision must be >= 1")

        clean_fields = _sanitize_fields(fields)
        clean_unconfirmed = _sanitize_unconfirmed(unconfirmed_fields, clean_fields)
        now = _utc_now_iso()

        prev_row = self._conn.execute(
            "SELECT revision, fields_json FROM handoff_summaries WHERE summary_id = ?",
            (summary_id,),
        ).fetchone()
        prev_fields = json.loads(prev_row["fields_json"]) if prev_row is not None else {}
        field_changes: List[Dict[str, str]] = []
        for k in HANDOFF_FIELD_KEYS:
            old_v = (prev_fields.get(k) or {}).get("value")
            new_v = (clean_fields.get(k) or {}).get("value")
            if new_v and new_v != old_v:
                field_changes.append(
                    {
                        "field": k,
                        "label": HANDOFF_FIELD_LABELS.get(k, k),
                        "old_value": old_v or "",
                        "new_value": new_v,
                        "action": "corrected" if old_v else "added",
                    }
                )

        with self._conn:
            cursor = self._conn.execute(
                """
                INSERT INTO handoff_summaries (
                    summary_id, session_id, revision, fields_json, unconfirmed_fields_json,
                    shared, confirmed_reply_id, confirmed_turn_id, spoken_confirm_text, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(summary_id) DO UPDATE SET
                    session_id = excluded.session_id,
                    revision = excluded.revision,
                    fields_json = excluded.fields_json,
                    unconfirmed_fields_json = excluded.unconfirmed_fields_json,
                    shared = excluded.shared,
                    confirmed_reply_id = excluded.confirmed_reply_id,
                    confirmed_turn_id = excluded.confirmed_turn_id,
                    spoken_confirm_text = excluded.spoken_confirm_text,
                    updated_at = excluded.updated_at
                WHERE handoff_summaries.session_id = excluded.session_id
                  AND handoff_summaries.revision <= excluded.revision
                """,
                (
                    summary_id,
                    session_id,
                    rev,
                    json.dumps(clean_fields, ensure_ascii=False),
                    json.dumps(clean_unconfirmed, ensure_ascii=False),
                    1 if shared else 0,
                    confirmed_reply_id,
                    confirmed_turn_id,
                    spoken_confirm_text,
                    now,
                ),
            )
            if cursor.rowcount != 1:
                raise ValueError("handoff publication refers to an older revision or a different session")
            self._conn.execute(
                """
                INSERT INTO handoff_revisions (
                    summary_id, session_id, revision, event_type, fields_json, changes_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    summary_id,
                    session_id,
                    rev,
                    "save_shared" if shared else "save_draft",
                    json.dumps(clean_fields, ensure_ascii=False),
                    json.dumps(field_changes, ensure_ascii=False),
                    now,
                ),
            )

        return {
            "summary_id": summary_id,
            "session_id": session_id,
            "revision": rev,
            "shared": bool(shared),
            "updated_at": now,
        }

    def authorize_handoff(self, summary_id: str, revision: int) -> bool:
        """Authorize doctor view only if summary_id exists at the matching revision."""
        now = _utc_now_iso()
        with self._conn:
            cur = self._conn.execute(
                """
                UPDATE handoff_summaries
                SET shared = 1, updated_at = ?
                WHERE summary_id = ? AND revision = ?
                """,
                (now, summary_id, int(revision)),
            )
            if cur.rowcount > 0:
                row = self._conn.execute(
                    "SELECT session_id, fields_json FROM handoff_summaries WHERE summary_id = ?",
                    (summary_id,),
                ).fetchone()
                if row is not None:
                    self._conn.execute(
                        """
                        INSERT INTO handoff_revisions (
                            summary_id, session_id, revision, event_type, fields_json, changes_json, created_at
                        ) VALUES (?, ?, ?, 'authorized', ?, '[]', ?)
                        """,
                        (summary_id, str(row["session_id"]), int(revision), str(row["fields_json"]), now),
                    )
                return True
            return False

    def revoke_handoff(self, summary_id: str) -> bool:
        """Revoke handoff authorization without deleting the local patient summary."""
        now = _utc_now_iso()
        with self._conn:
            cur = self._conn.execute(
                """
                UPDATE handoff_summaries
                SET shared = 0, updated_at = ?
                WHERE summary_id = ?
                """,
                (now, summary_id),
            )
            if cur.rowcount > 0:
                row = self._conn.execute(
                    "SELECT session_id, revision, fields_json FROM handoff_summaries WHERE summary_id = ?",
                    (summary_id,),
                ).fetchone()
                if row is not None:
                    self._conn.execute(
                        """
                        INSERT INTO handoff_revisions (
                            summary_id, session_id, revision, event_type, fields_json, changes_json, created_at
                        ) VALUES (?, ?, ?, 'revoked', ?, '[]', ?)
                        """,
                        (summary_id, str(row["session_id"]), int(row["revision"]), str(row["fields_json"]), now),
                    )
                return True
            return False

    def read_authorized_history(self, summary_id: str) -> Dict[str, Any]:
        """Return authorized revision & field-change audit timeline; strictly hidden when not shared."""
        meta = self.read_handoff(summary_id)
        if meta.get("status") != "shared":
            return {"status": meta.get("status", "not_found"), "summary_id": summary_id, "history": []}
        rows = self._conn.execute(
            """
            SELECT revision, event_type, changes_json, created_at
            FROM handoff_revisions
            WHERE summary_id = ?
            ORDER BY id ASC
            """,
            (summary_id,),
        ).fetchall()
        history = [
            {
                "revision": int(r["revision"]),
                "event_type": str(r["event_type"]),
                "changes": json.loads(r["changes_json"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]
        return {"status": "shared", "summary_id": summary_id, "history": history}

    def read_handoff(self, summary_id: str) -> Dict[str, Any]:
        """Return spec-compliant read-only handoff view enforcing authorization."""
        row = self._conn.execute(
            "SELECT * FROM handoff_summaries WHERE summary_id = ?",
            (summary_id,),
        ).fetchone()
        if row is None:
            return {"status": "not_found", "summary_id": summary_id}
        if not bool(row["shared"]):
            return {"status": "not_shared", "summary_id": summary_id}
        return {
            "status": "shared",
            "summary_id": str(row["summary_id"]),
            "revision": int(row["revision"]),
            "fields": json.loads(row["fields_json"]),
            "unconfirmed_fields": json.loads(row["unconfirmed_fields_json"]),
        }

    def read_handoff_meta(self, summary_id: str) -> Dict[str, Any]:
        """Return safe non-sensitive display metadata for the local doctor UI."""
        data = self.read_handoff(summary_id)
        if data.get("status") != "shared":
            return data
        row = self._conn.execute(
            "SELECT session_id, confirmed_reply_id, confirmed_turn_id, updated_at FROM handoff_summaries WHERE summary_id = ?",
            (summary_id,),
        ).fetchone()
        if row is not None:
            data["updated_at"] = row["updated_at"]
            data["session_id"] = row["session_id"]
        return data

    def list_handoffs(self) -> List[Dict[str, Any]]:
        """List summary IDs and authorization statuses without leaking unshared clinical fields."""
        rows = self._conn.execute(
            """
            SELECT summary_id, session_id, revision, shared, updated_at
            FROM handoff_summaries
            ORDER BY updated_at DESC, rowid DESC
            """
        ).fetchall()
        return [
            {
                "summary_id": str(r["summary_id"]),
                "session_id": str(r["session_id"]),
                "revision": int(r["revision"]),
                "status": "shared" if bool(r["shared"]) else "not_shared",
                "updated_at": str(r["updated_at"]),
            }
            for r in rows
        ]

    def latest_shared_handoff(self) -> Dict[str, Any]:
        """Return the latest authorized summary, or not_shared / not_found."""
        row = self._conn.execute(
            """
            SELECT summary_id, shared
            FROM handoff_summaries
            ORDER BY shared DESC, updated_at DESC, rowid DESC
            LIMIT 1
            """
        ).fetchone()
        if row is None:
            return {"status": "not_found"}
        return self.read_handoff_meta(str(row["summary_id"]))

    def close(self) -> None:
        self._conn.close()
