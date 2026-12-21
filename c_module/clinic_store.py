"""Local demo records. A patient's own account remains in their confirmed summary."""

from datetime import date
import json
from pathlib import Path
from uuid import uuid4

from .nlu import load_data


class ClinicStore:
    def __init__(self, connection, catalog, medication_path, custom_profiles):
        self.conn = connection
        self.catalog = catalog
        self.conn.executescript("""
            CREATE TABLE IF NOT EXISTS local_profiles (
                profile_id TEXT PRIMARY KEY, display_name TEXT NOT NULL UNIQUE
            );
            CREATE TABLE IF NOT EXISTS mock_medications (
                profile_id TEXT NOT NULL, record_date TEXT NOT NULL, medication_name TEXT NOT NULL,
                department TEXT, doctor TEXT, source TEXT NOT NULL, usage_text TEXT, status TEXT,
                PRIMARY KEY (profile_id, record_date, medication_name)
            );
        """)
        for row in self.conn.execute("SELECT * FROM local_profiles"):
            catalog.profiles.setdefault(row["profile_id"], dict(row))
        if medication_path:
            rows = json.loads(Path(medication_path).read_text(encoding="utf-8-sig"))
        else:
            rows = [] if custom_profiles else load_data("medications.json")
        # This table contains only the configured demo dataset, never patient reports.
        records = []
        for item in rows:
            if (item["profile_id"] not in catalog.profiles or item["source"] != "mock_prescription"
                    or not isinstance(item["medication_name"], str) or not item["medication_name"].strip()):
                raise ValueError("模拟用药记录必须指向已知档案，注明来源和药名")
            records.append((item["profile_id"], date.fromisoformat(item["record_date"]).isoformat(),
                            item["medication_name"], item.get("department"), item.get("doctor"), item["source"],
                            item.get("usage_text"), item.get("status", "历史记录")))
        with self.conn:
            self.conn.executemany(
                "INSERT INTO mock_medications VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(profile_id, record_date, medication_name) DO UPDATE SET "
                "department=excluded.department, doctor=excluded.doctor, source=excluded.source, "
                "usage_text=excluded.usage_text, status=excluded.status", records,
            )
        self.enabled = {row[:3] for row in records}

    def add_profile(self, name):
        profile_id = "local-" + uuid4().hex
        with self.conn:
            self.conn.execute("INSERT INTO local_profiles VALUES (?, ?)", (profile_id, name))
        self.catalog.profiles[profile_id] = {"profile_id": profile_id, "display_name": name}
        return profile_id

    def medications(self, profile, reference_date):
        rows = self.conn.execute(
            "SELECT * FROM mock_medications WHERE profile_id = ? AND record_date <= ? "
            "ORDER BY record_date DESC, medication_name", (profile, reference_date),
        )
        return [dict(row) for row in rows if tuple(row[:3]) in self.enabled]
