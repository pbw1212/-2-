"""Local profiles and simulated follow-up options for the C dialogue."""

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re

from .nlu import normalize


LEGACY_CONFIG = Path(__file__).resolve().parents[1] / "d_module" / "02_D源代码" / "config"
DEFAULT_OPTIONS = Path(__file__).with_name("data") / "visit_options.json"
WEEKDAY = {str(i): day for i, day in enumerate("一二三四五六日", 1)}
WEEKDAY.update({day: day for day in "一二三四五六日"})
WEEKDAY["天"] = "日"
DAY = re.compile(r"(?:星期|礼拜|周)([一二三四五六日天1-7])")
PREFERENCE_LABELS = {"weekday": "就诊星期", "doctor": "医生", "elevator": "电梯"}


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


@dataclass(frozen=True)
class Preference:
    key: str
    mode: str
    value: str
    raw: str


class ProfileCatalog:
    def __init__(self, profiles=None, options=None):
        self.profiles = {
            item["profile_id"]: item for item in _read(profiles or LEGACY_CONFIG / "profiles.json")["profiles"]
        }
        lexicon = _read(LEGACY_CONFIG / "lexicon.json")
        self.departments = {item["id"]: item for item in lexicon["departments"]}
        self.doctors = {item["id"]: item for item in lexicon["doctors"]}
        self.options = _read(options or DEFAULT_OPTIONS)
        for option in self.options:
            doctor = self.doctors.get(option["doctor"])
            if (not doctor or doctor["department"] != option["department"]
                    or option["weekday"] not in "一二三四五六日"
                    or not option["weekday"] or len(option["weekday"]) != 1
                    or option["period"] not in ("上午", "下午") or type(option["elevator"]) is not bool):
                raise ValueError("模拟复诊选项的科室、医生、星期、时段或电梯配置无效")

    @staticmethod
    def _match(text, entries):
        found = [
            (len(alias), key) for key, item in entries.items()
            for alias in (item["name"], *item.get("aliases", ())) if alias in text
        ]
        if not found:
            return None
        best = max(length for length, _ in found)
        matches = {key for length, key in found if length == best}
        return next(iter(matches)) if len(matches) == 1 else None

    def department(self, text):
        return self._match(text, self.departments)

    def doctor(self, text, last_doctor):
        doctor = self._match(text, self.doctors)
        if doctor is None and re.search(r"上次.*(?:那位|医生|大夫)|以前.*(?:那位|医生|大夫)|老医生", text):
            doctor = last_doctor
        return doctor if doctor in self.doctors else None

    def named_profile(self, text):
        matches = [key for key, item in self.profiles.items()
                   if text.lower() in (key.lower(), item["display_name"].lower())]
        return matches[0] if len(matches) == 1 else None

    def parse_preferences(self, text, last_doctor, *, selection=False):
        """Parse explicit restrictions and preferences one clause at a time."""
        changes = {}
        for raw in re.split(r"[，。！？；、,.!?;]+", text):
            clean, _ = normalize(raw)
            days = "".join(dict.fromkeys(WEEKDAY[day] for day in DAY.findall(clean)))
            doctor = self.doctor(clean, last_doctor)
            if re.search(r"不方便|不便|没空|不能来|(?:别|不要)(?:给我|帮我)?(?:再)?(?:安排|约)|不约", clean):
                if days:
                    changes["weekday:exclude"] = Preference("weekday", "exclude", days, raw)
                    continue
            strict = re.search(r"只(?:有|能|要|约|考虑)|必须|一定要|务必|非.*不可", clean)
            soft = re.search(r"最好|优先|尽量|习惯|常选|偏好|更喜欢|记住|记下", clean)
            mode = "require" if strict or not soft else "prefer"
            if days and (selection or strict or soft):
                changes[f"weekday:{mode}"] = Preference("weekday", mode, days, raw)
            if doctor and (selection or strict or soft):
                changes[f"doctor:{mode}"] = Preference("doctor", mode, doctor, raw)
            if ("电梯" in clean or "无障碍" in clean) and (selection or strict or soft or "需要" in clean):
                if not re.search(r"不(?:用|需要|必)", clean):
                    changes[f"elevator:{mode}"] = Preference("elevator", mode, "accessible", raw)
        return changes

    def describe(self, preference):
        value = preference.value
        if preference.key == "weekday":
            value = "或".join("周" + day for day in value)
        elif preference.key == "doctor":
            value = self.doctors[value]["name"]
        else:
            value = "电梯可达"
        return {"exclude": "避开", "require": "要求", "prefer": "优先"}[preference.mode] + value

    def recommend(self, department, preferences, last_doctor, *, options=None):
        """Filter hard restrictions before scoring preferences and relevant history."""
        pool = self.options if options is None else options
        candidates = [item for item in pool if department is None or item["department"] == department]
        for item in preferences.values():
            if item.mode != "prefer":
                candidates = [
                    option for option in candidates if self._matches(option, item) == (item.mode == "require")
                ]
        if not candidates:
            return None
        return max(candidates, key=lambda option: (
            sum(self._matches(option, item) for item in preferences.values() if item.mode == "prefer"),
            option["doctor"] == last_doctor,
        ))

    @staticmethod
    def _matches(option, preference):
        if preference.key == "elevator":
            return option["elevator"]
        if preference.key == "weekday":
            return option["weekday"] in preference.value
        return option["doctor"] == preference.value

    def speak_option(self, option):
        return (
            f"模拟选项是{self.departments[option['department']]['name']}，周{option['weekday']}"
            f"{option['period']}，{self.doctors[option['doctor']]['name']}，"
            f"{'电梯可达' if option['elevator'] else '需走楼梯'}。您可以照此询问现场工作人员。"
        )


class ProfilePreferences:
    """Append-only preference changes, looked up only for the confirmed profile."""

    def __init__(self, connection):
        self.connection = connection
        connection.execute(
            "CREATE TABLE IF NOT EXISTS previsit_preference_changes ("
            "id INTEGER PRIMARY KEY, profile_id TEXT NOT NULL, session_id TEXT NOT NULL, "
            "turn_id INTEGER NOT NULL, key TEXT NOT NULL, preference_json TEXT, "
            "source TEXT NOT NULL, raw TEXT NOT NULL, "
            "UNIQUE(session_id, turn_id, key))"
        )
        connection.execute(
            "CREATE INDEX IF NOT EXISTS previsit_preferences_profile ON previsit_preference_changes(profile_id, id)"
        )

    def get(self, profile_id):
        rows = self.connection.execute(
            "SELECT p.preference_json FROM previsit_preference_changes AS p JOIN ("
            "SELECT MAX(id) AS id FROM previsit_preference_changes WHERE profile_id = ? GROUP BY key"
            ") AS latest USING (id) WHERE p.preference_json IS NOT NULL ORDER BY p.id",
            (profile_id,),
        )
        preferences = (Preference(**json.loads(row[0])) for row in rows)
        return {f"{item.key}:{item.mode}": item for item in preferences}

    def update(self, profile_id, session_id, turn_id, changes, text):
        with self.connection:
            self.connection.executemany(
                "INSERT INTO previsit_preference_changes "
                "(profile_id, session_id, turn_id, key, preference_json, source, raw) "
                "VALUES (?, ?, ?, ?, ?, 'self_report', ?) ON CONFLICT(session_id, turn_id, key) DO NOTHING",
                [(profile_id, session_id, turn_id, key,
                  json.dumps(asdict(value), ensure_ascii=False) if value is not None else None,
                  value.raw if value is not None else text)
                 for key, value in changes.items()],
            )
