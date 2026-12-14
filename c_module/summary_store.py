"""Persist confirmed pre-visit snapshots and their separate sharing decision."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sqlite3
from uuid import uuid4

from .previsit import LABELS, OPTIONAL_FIELDS


@dataclass(frozen=True)
class Confirmation:
    revision: int
    reply_id: str
    reply_turn: int
    answer_turn: int
    spoken_text: str


class SummaryStore:
    def __init__(self, path):
        if str(path) != ":memory:":
            Path(path).resolve().parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS previsit_summaries (
                session_id TEXT PRIMARY KEY, summary_id TEXT UNIQUE NOT NULL,
                revision INTEGER NOT NULL, fields_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS previsit_confirmations (
                id INTEGER PRIMARY KEY,
                session_id TEXT NOT NULL UNIQUE REFERENCES previsit_summaries(session_id),
                profile_id TEXT, revision INTEGER NOT NULL, reply_id TEXT NOT NULL,
                reply_turn INTEGER NOT NULL, answer_turn INTEGER NOT NULL, spoken_text TEXT NOT NULL,
                consent INTEGER, consent_turn INTEGER
            );
            CREATE INDEX IF NOT EXISTS previsit_profile_history ON previsit_confirmations(profile_id, id);
        """)

    def save(self, session_id, revision, fields, *, confirmation=None, profile_id=None, allow_update=False):
        encoded = json.dumps({key: asdict(value) for key, value in fields.items()}, ensure_ascii=False, sort_keys=True)
        with self.conn:
            self.conn.execute(
                "INSERT INTO previsit_summaries VALUES (?, ?, ?, ?) ON CONFLICT(session_id) DO NOTHING",
                (session_id, "previsit-" + uuid4().hex[:12], revision, encoded),
            )
            row = self.conn.execute(
                "SELECT summary_id, revision, fields_json FROM previsit_summaries WHERE session_id = ?", (session_id,),
            ).fetchone()
            existing = row["revision"]
            if existing != revision or row["fields_json"] != encoded:
                if not allow_update or revision <= existing:
                    raise sqlite3.IntegrityError("a different summary was already saved for this session")
                self.conn.execute(
                    "UPDATE previsit_summaries SET revision = ?, fields_json = ? WHERE session_id = ?",
                    (revision, encoded, session_id),
                )
            if confirmation is not None:
                self.conn.execute(
                    "INSERT INTO previsit_confirmations "
                    "(session_id, profile_id, revision, reply_id, reply_turn, answer_turn, spoken_text) "
                    "VALUES (?, ?, ?, ?, ?, ?, ?) "
                    "ON CONFLICT(session_id) DO UPDATE SET "
                    "revision = excluded.revision, reply_id = excluded.reply_id, "
                    "reply_turn = excluded.reply_turn, answer_turn = excluded.answer_turn, "
                    "spoken_text = excluded.spoken_text, consent = NULL, consent_turn = NULL "
                    "WHERE previsit_confirmations.revision < excluded.revision",
                    (session_id, profile_id, revision, confirmation.reply_id, confirmation.reply_turn,
                     confirmation.answer_turn, confirmation.spoken_text),
                )
            return row["summary_id"]

    def get(self, session_id):
        row = self.conn.execute("SELECT * FROM previsit_summaries WHERE session_id = ?", (session_id,)).fetchone()
        if row is None:
            return None
        stored = dict(row)
        stored["fields"] = json.loads(stored.pop("fields_json"))
        stored["unconfirmed_fields"] = [
            name for name in LABELS if (
                name in stored["fields"] and stored["fields"][name]["status"] in ("unknown", "skipped")
                or name not in stored["fields"] and name not in OPTIONAL_FIELDS
            )
        ]
        return stored

    def confirmation(self, session_id):
        row = self.conn.execute(
            "SELECT profile_id, revision, reply_id, reply_turn, answer_turn, spoken_text, consent, consent_turn "
            "FROM previsit_confirmations WHERE session_id = ?", (session_id,),
        ).fetchone()
        return dict(row) if row is not None else None

    def set_consent(self, session_id, revision, turn_id, granted):
        with self.conn:
            cursor = self.conn.execute(
                "UPDATE previsit_confirmations SET consent = ?, consent_turn = ? "
                "WHERE session_id = ? AND revision = ? AND (consent_turn IS NULL OR consent_turn <= ?)",
                (int(granted), turn_id, session_id, revision, turn_id),
            )
            if cursor.rowcount != 1:
                raise sqlite3.IntegrityError("consent does not match the confirmed revision")

    def latest_for_profile(self, profile_id, *, except_session):
        row = self.conn.execute(
            "SELECT session_id FROM previsit_confirmations WHERE profile_id = ? AND session_id != ? "
            "ORDER BY id DESC LIMIT 1", (profile_id, except_session),
        ).fetchone()
        return self.get(row["session_id"]) if row is not None else None
