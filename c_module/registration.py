"""Connect the phase-one registration manager to C's text understanding."""

from importlib import import_module

from .nlu import make_event


_LEGACY = "d_module.02_D源代码.dmodule."


class Registration:
    def __init__(self, db_path, reference_date, *, profiles=()):
        config = import_module(_LEGACY + "config")
        policy = import_module(_LEGACY + "policy")
        store = import_module(_LEGACY + "store")
        self.store = store.RegistrationStore(db_path)
        self.lexicon = config.load_lexicon(config.default_path("config", "lexicon.json"))
        self.manager = policy.DialogManager(
            self.store, self.lexicon, config.Profiles(profiles),
            config.PolicyConfig(inherit_history=False), reference_date=reference_date,
        )

    def bind_confirmed_profile(self, session_id, turn_id, profile_id):
        self.manager.handle(make_event("PROFILE_SUGGESTION", session_id, turn_id, {
            "profile_id": profile_id, "match_status": "matched",
        }))

    def latest_for_profile(self, profile_id):
        row = self.store.conn.execute(
            "SELECT department, doctor FROM registrations WHERE profile_id = ? "
            "ORDER BY created_at DESC, rowid DESC LIMIT 1",
            (profile_id,),
        ).fetchone()
        return dict(row) if row else None

    def handle_nlu(self, event, spoken_text, expected_slot):
        payload = event["payload"]
        slots = {name: dict(item) for name, item in payload["slots"].items()}
        intent = payload["intent"]
        if (intent in ("book", "provide_slot", "correct") or (intent == "unknown" and expected_slot == "department")):
            department_id = self.lexicon.match_department(spoken_text)
            if department_id and "department" not in slots:
                slots["department"] = {"value": department_id, "raw": spoken_text, "status": "ok"}
                if intent == "unknown":
                    intent = "provide_slot"
        if "department" in slots:
            department = slots["department"]
            if department.get("status") == "ok":
                department["value"] = self.lexicon.match_department(department["raw"]) or department["value"]
        if "doctor" in slots:
            doctor = slots["doctor"]
            if doctor.get("status") == "ok":
                doctor["value"] = self.lexicon.match_doctor(doctor["raw"]) or doctor["value"]
        if "date" in slots and slots["date"].get("candidates"):
            candidates = slots["date"]["candidates"]
            slots["date"]["candidates"] = [
                candidate if isinstance(candidate, dict) else {"value": candidate}
                for candidate in candidates
            ]
        return self.manager.handle({**event, "payload": {**payload, "intent": intent, "slots": slots}})

    def acknowledge(self, event, original_reply_id):
        return self.manager.handle({
            **event, "payload": {**event["payload"], "reply_id": original_reply_id},
        })
