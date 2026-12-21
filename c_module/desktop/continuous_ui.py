"""Adapt E's optional four-page UI without changing its standalone demo."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

from c_module.dialog import DialogService
from e_module.multimodal_app import MultimodalRuntime
from .clinic_ui import CurrentHandoffs


class ContinuousUI(MultimodalRuntime):
    def __init__(self, **options):
        options.setdefault("monitor_trace_path", Path(options["db_path"]).parent / "ui-monitor.jsonl")
        super().__init__(**options)
        path = self.db_path.parent / "stage2.sqlite"
        self.dialog.__exit__(None, None, None)
        self.dialog = DialogService(db_path=path, phase3=True, unified_services=True, continuous=True)
        self.dialog.phase3.publish_handoff = self._on_c_publish_handoff
        self.handoff_store.close()
        self.handoff_store = CurrentHandoffs(self.db_path)
        # D's SQLite registration connection belongs to its creating thread.
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="clinic-ui")
        try:
            self.start_live_session()
        except Exception:
            self.close()
            raise

    def _on_c_publish_handoff(self, session_id, authorize):
        summary = self.dialog.latest_summary(session_id)
        if not summary or session_id != self.active_session_id:
            raise ValueError("当前会话没有对应摘要")
        super()._on_c_publish_handoff(summary["session_id"], authorize)
        if not authorize:
            self.patient_state["authorized_summary_id"] = ""

    def _refresh_cards_from_c(self, session_id):
        state = self.dialog.sessions[session_id]
        if self._task != state.task_id:
            if state.last_summary is None:
                self.handoff_store.start_visit()
            self._task = state.task_id
            self._prev_slot_values.clear()
            self._corrected_fields.clear()
            self.patient_state["authorized_summary_id"] = ""
        self.active_profile_id = state.phase3.profile_id or session_id
        self.patient_state["profile_id"] = self.active_profile_id
        if state.fields:
            super()._refresh_cards_from_c(session_id)
        else:
            self.patient_state["cards"] = []

    def _start(self, session_id, seed_turns):
        with self.lock:
            sid = session_id or "ui-" + uuid4().hex
            self.handoff_store.start_visit()
            svc = self._get_e_service()
            svc.start_session(sid)
            self.active_session_id = self._task = self.active_profile_id = sid
            self._prev_slot_values.clear()
            self._corrected_fields.clear()
            self._current_context = None
            self.patient_state.update(session_id=sid, profile_id=sid, cards=[], authorized_summary_id="",
                                      awaiting_handoff=False, session_closed=False, turn_id=0,
                                      expected_slot=None, dialog_phase="idle", audio_b64="", segments=[],
                                      gate_state="QUALITY_BLOCKED", needs_clarification=False, quality_issues=[])
            event, = self.dialog.start_session(sid)
            while event["event"] == "REPLY_REQUEST":
                reply = event["payload"]
                result, _ = svc.handle_reply_request(event)
                follow = self.dialog.handle(result) if result else []
                if not follow:
                    self.patient_state.update(reply_text="开场播报失败，请重新开始。", session_closed=True)
                    return dict(self.patient_state)
                event, = follow
            if event["event"] != "TURN_CONTEXT" or not svc.handle_turn_context(event):
                raise RuntimeError("开场播放后未取得收音许可")
            self._current_context = event
            self.patient_state.update(turn_id=event["turn_id"], gate_state="COLLECTING")
            self.synthesize_patient_turn(reply["reply_text"], key_fields=[], action=reply["action"])
            for utterance in seed_turns or ():
                self._drive_c_turn(utterance)
            return dict(self.patient_state)

    def start_live_session(self, session_id=None, seed_turns=None):
        return self._worker.submit(self._start, session_id, seed_turns).result()

    def _action(self, action, user_text):
        if action == "reset_session":
            return self._start(None, None)
        if action == "user_utterance" and self.dialog.is_closed(self.active_session_id):
            self._start(None, None)
        if self.patient_state["gate_state"] == "QUALITY_BLOCKED":
            return dict(self.patient_state)
        return super().handle_patient_action(action, user_text)

    def handle_patient_action(self, action, user_text=""):
        # Confirmation and sharing must each be a separate patient action.
        text = "" if action == "confirm" else user_text
        return self._worker.submit(self._action, action, text).result()

    def close(self):
        self._worker.submit(self.dialog.__exit__, None, None, None).result()
        self._worker.shutdown()
        self.handoff_store.close()
        self.voice_store.close()
