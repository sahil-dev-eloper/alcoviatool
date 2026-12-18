"""Dataset loading, messy-data normalization, mutable state, and action logging."""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

from app.config import ACTIONS_LOG_PATH, DATA_DIR, DEFAULT_TIMEZONE


def normalize_whitespace(value: str) -> str:
    """Collapse surrounding/internal extra whitespace."""
    return " ".join(value.split())


def parse_flexible_date(raw: str) -> date:
    """Parse YYYY-MM-DD or DD/MM/YYYY date strings into a date object."""
    text = raw.strip()
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        return date.fromisoformat(text)
    if re.fullmatch(r"\d{2}/\d{2}/\d{4}", text):
        return datetime.strptime(text, "%d/%m/%Y").date()
    raise ValueError(f"Unsupported date format: {raw!r}")


def parse_iso_datetime(raw: str) -> datetime:
    """Parse an ISO-8601 datetime string into a timezone-aware Asia/Kolkata datetime."""
    text = raw.strip()
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    dt = datetime.fromisoformat(text)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=DEFAULT_TIMEZONE)
    return dt.astimezone(DEFAULT_TIMEZONE)


class DataStore:
    """In-memory normalized store backed by data/*.json and actions_log.jsonl."""

    def __init__(
        self,
        data_dir: Path = DATA_DIR,
        actions_log_path: Path = ACTIONS_LOG_PATH,
    ) -> None:
        self.data_dir = data_dir
        self.actions_log_path = actions_log_path
        self.now: datetime = datetime.now(DEFAULT_TIMEZONE)
        self.students: dict[str, dict[str, Any]] = {}
        self.parents: dict[str, dict[str, Any]] = {}
        self.coaches: dict[str, dict[str, Any]] = {}
        self.roadmaps: dict[str, dict[str, Any]] = {}
        self.sessions: dict[str, dict[str, Any]] = {}
        self.progress_logs: list[dict[str, Any]] = []
        self.faqs: list[dict[str, Any]] = []
        self.reschedule_counts: dict[tuple[str, int, int], int] = {}
        self._task_seq = 0
        self._feedback_seq = 0
        self.load(clear_log=False)

    def _read_json(self, filename: str) -> Any:
        path = self.data_dir / filename
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def load(self, clear_log: bool = False) -> None:
        """Load and normalize all datasets from disk into memory."""
        meta = self._read_json("meta.json")
        self.now = parse_iso_datetime(meta["now"])

        raw_students = self._read_json("students.json")
        self.students = {}
        for item in raw_students:
            sid = item["student_id"].strip().upper()
            normalized = dict(item)
            normalized["student_id"] = sid
            normalized["name"] = normalize_whitespace(item["name"])
            normalized["coach_id"] = item["coach_id"].strip().upper()
            normalized["parent_ids"] = [p.strip().upper() for p in item["parent_ids"]]
            self.students[sid] = normalized

        raw_parents = self._read_json("parents.json")
        self.parents = {}
        for item in raw_parents:
            pid = item["parent_id"].strip().upper()
            normalized = dict(item)
            normalized["parent_id"] = pid
            normalized["name"] = normalize_whitespace(item["name"])
            normalized["student_ids"] = [s.strip().upper() for s in item["student_ids"]]
            self.parents[pid] = normalized

        raw_coaches = self._read_json("coaches.json")
        self.coaches = {}
        for item in raw_coaches:
            cid = item["coach_id"].strip().upper()
            normalized = dict(item)
            normalized["coach_id"] = cid
            normalized["name"] = normalize_whitespace(item["name"])
            normalized["student_ids"] = [s.strip().upper() for s in item["student_ids"]]
            self.coaches[cid] = normalized

        raw_roadmaps = self._read_json("roadmaps.json")
        self.roadmaps = {
            item["student_id"].strip().upper(): item for item in raw_roadmaps
        }

        # Deduplicate sessions by session_id (e.g. duplicate S057) and normalize timestamps.
        raw_sessions = self._read_json("sessions.json")
        self.sessions = {}
        for item in raw_sessions:
            sess_id = item["session_id"].strip().upper()
            if sess_id in self.sessions:
                continue
            normalized = dict(item)
            normalized["session_id"] = sess_id
            normalized["student_id"] = item["student_id"].strip().upper()
            normalized["start_dt"] = parse_iso_datetime(item["start"])
            normalized["start"] = normalized["start_dt"].isoformat()
            self.sessions[sess_id] = normalized

        # Normalize student_id casing and DD/MM/YYYY dates in progress logs.
        raw_logs = self._read_json("progress_logs.json")
        self.progress_logs = []
        for item in raw_logs:
            parsed_date = parse_flexible_date(item["date"])
            self.progress_logs.append(
                {
                    "log_id": item["log_id"].strip().upper(),
                    "student_id": item["student_id"].strip().upper(),
                    "date": parsed_date.isoformat(),
                    "date_obj": parsed_date,
                    "text": item["text"],
                }
            )

        # Keep only the most recent policy when two FAQs share the same question.
        raw_faqs = self._read_json("faqs.json")
        latest_by_question: dict[str, dict[str, Any]] = {}
        for item in raw_faqs:
            q_key = normalize_whitespace(item["question"]).lower()
            existing = latest_by_question.get(q_key)
            if existing is None or item["updated_at"] > existing["updated_at"]:
                latest_by_question[q_key] = dict(item)
        self.faqs = list(latest_by_question.values())

        self.reschedule_counts = {}
        self._task_seq = 0
        self._feedback_seq = 0

        if clear_log and self.actions_log_path.exists():
            self.actions_log_path.unlink()

    def reset(self) -> None:
        """Restore original dataset state and clear the action log."""
        self.load(clear_log=True)

    def next_task_id(self) -> str:
        self._task_seq += 1
        return f"T-{self._task_seq:04d}"

    def next_feedback_id(self) -> str:
        self._feedback_seq += 1
        return f"FB-{self._feedback_seq:04d}"

    def append_action_log(self, record: dict[str, Any]) -> None:
        """Append a single action record as JSON Lines to actions_log.jsonl."""
        entry = {
            "timestamp": self.now.isoformat(),
            **record,
        }
        with self.actions_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
