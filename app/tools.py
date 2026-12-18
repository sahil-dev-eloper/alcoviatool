"""Tool implementations and LLM-facing tool definitions."""

from __future__ import annotations

import re
from copy import deepcopy
from datetime import date, datetime, timedelta
from typing import Any

from app.auth import CallerContext, ToolError, authorize_student
from app.config import (
    DEFAULT_TIMEZONE,
    MAX_RESCHEDULES_PER_MONTH,
    MIN_RESCHEDULE_NOTICE,
    WINTER_BREAK_END,
    WINTER_BREAK_START,
)
from app.store import DataStore, normalize_whitespace, parse_iso_datetime

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "be",
        "can",
        "do",
        "does",
        "for",
        "get",
        "how",
        "i",
        "in",
        "is",
        "it",
        "many",
        "me",
        "much",
        "my",
        "of",
        "on",
        "or",
        "the",
        "there",
        "they",
        "to",
        "we",
        "what",
        "when",
        "where",
        "who",
        "with",
    }
)

_SYNONYMS: dict[str, set[str]] = {
    "reschedule": {"move", "change", "postpone", "shift", "rebook"},
    "move": {"reschedule", "shift", "change"},
    "session": {"sessions", "meeting", "call", "check"},
    "refund": {"refunds", "money", "cancel", "cancellation"},
    "break": {"holiday", "holidays", "vacation", "winter", "december", "january"},
    "holiday": {"break", "winter"},
    "vacation": {"break", "winter"},
    "mentor": {"mentors"},
    "coach": {"coaches"},
    "parent": {"parents", "family"},
    "discount": {"discounts", "sibling", "fee", "fees", "renewal", "retention"},
    "payment": {"payments", "pay", "upi", "card", "instalment", "instalments"},
    "university": {"college", "admissions", "applications"},
    "college": {"university", "applications"},
    "miss": {"missed", "absent", "skip"},
    "pause": {"paused", "hold", "freeze"},
    "sla": {"escalation", "escalate", "acknowledge", "resolved"},
    "escalation": {"escalate", "sla"},
    "privacy": {"protected", "visible", "data"},
}


def _validate_allowed_keys(args: dict[str, Any], allowed: set[str]) -> None:
    extra = set(args.keys()) - allowed
    if extra:
        raise ToolError(
            "invalid_request",
            f"Unexpected argument(s): {', '.join(sorted(extra))}.",
        )


def _require_non_empty_str(args: dict[str, Any], key: str) -> str:
    val = args.get(key)
    if not isinstance(val, str) or not val.strip():
        raise ToolError("invalid_request", f"'{key}' must be a non-empty string.")
    return val.strip()


def _serialize_session(session: dict[str, Any], role: str) -> dict[str, Any]:
    summary_raw = session.get("summary_for_family")
    summary = summary_raw if isinstance(summary_raw, str) and summary_raw.strip() else None
    payload: dict[str, Any] = {
        "session_id": session["session_id"],
        "student_id": session["student_id"],
        "type": session["type"],
        "mentor_name": session["mentor_name"],
        "start": session["start"],
        "duration_min": session["duration_min"],
        "status": session["status"],
        "summary": summary,
    }
    if role == "coach":
        note_raw = session.get("internal_note")
        payload["internal_note"] = (
            note_raw if isinstance(note_raw, str) and note_raw.strip() else None
        )
    return payload


def _stem_token(token: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(token) > len(suffix) + 2 and token.endswith(suffix):
            return token[: -len(suffix)]
    return token


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def list_students(
    caller: CallerContext, args: dict[str, Any], store: DataStore
) -> dict[str, Any]:
    _validate_allowed_keys(args, {"name"})
    name_filter = args.get("name")
    query: str | None = None
    if name_filter is not None:
        if not isinstance(name_filter, str) or not name_filter.strip():
            raise ToolError(
                "invalid_request",
                "'name', when provided, must be a non-empty string.",
            )
        query = normalize_whitespace(name_filter).lower()

    students = []
    for sid in sorted(caller.allowed_student_ids):
        student = store.students.get(sid)
        if not student:
            continue
        if query and query not in student["name"].lower():
            continue
        students.append(
            {
                "student_id": student["student_id"],
                "name": student["name"],
                "grade": student["grade"],
                "coach_id": student["coach_id"],
                "status": student["status"],
            }
        )
    return {"students": students}


def get_roadmap(
    caller: CallerContext, args: dict[str, Any], store: DataStore
) -> dict[str, Any]:
    _validate_allowed_keys(args, {"student_id"})
    sid = authorize_student(caller, args.get("student_id"), store)
    roadmap = store.roadmaps.get(sid)
    if roadmap is None:
        raise ToolError(
            "not_found",
            f"No roadmap has been created yet for student '{sid}'.",
        )
    return deepcopy(roadmap)


def list_sessions(
    caller: CallerContext, args: dict[str, Any], store: DataStore
) -> dict[str, Any]:
    _validate_allowed_keys(args, {"student_id", "status"})
    sid = authorize_student(caller, args.get("student_id"), store)

    status_filter = args.get("status")
    if status_filter is not None:
        if not isinstance(status_filter, str) or status_filter.strip().lower() not in {
            "upcoming",
            "past",
        }:
            raise ToolError(
                "invalid_request",
                "'status' must be 'upcoming', 'past', or omitted.",
            )
        status_filter = status_filter.strip().lower()

    matching = []
    for sess in store.sessions.values():
        if sess["student_id"] != sid:
            continue
        start_dt = sess["start_dt"]
        if status_filter == "upcoming":
            # Exclude past sessions (even with stale 'scheduled' status) and cancelled sessions.
            if start_dt < store.now or sess["status"] != "scheduled":
                continue
        elif status_filter == "past":
            if start_dt >= store.now:
                continue
        matching.append(sess)

    matching.sort(key=lambda s: (s["start_dt"], s["session_id"]))
    return {
        "sessions": [_serialize_session(s, caller.role) for s in matching]
    }


def _parse_iso_date_arg(raw: Any, arg_name: str) -> date | None:
    if raw is None:
        return None
    if not isinstance(raw, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", raw.strip()):
        raise ToolError(
            "invalid_request",
            f"'{arg_name}' must be a valid date in YYYY-MM-DD format.",
        )
    try:
        return date.fromisoformat(raw.strip())
    except ValueError as exc:
        raise ToolError(
            "invalid_request",
            f"'{arg_name}' is not a valid calendar date: {raw!r}.",
        ) from exc


def get_progress(
    caller: CallerContext, args: dict[str, Any], store: DataStore
) -> dict[str, Any]:
    _validate_allowed_keys(args, {"student_id", "from", "to"})
    sid = authorize_student(caller, args.get("student_id"), store)
    from_date = _parse_iso_date_arg(args.get("from"), "from")
    to_date = _parse_iso_date_arg(args.get("to"), "to")

    if from_date and to_date and from_date > to_date:
        raise ToolError(
            "invalid_request",
            "'from' date cannot be after 'to' date.",
        )

    entries = []
    for entry in store.progress_logs:
        if entry["student_id"] != sid:
            continue
        entry_date = entry["date_obj"]
        if from_date and entry_date < from_date:
            continue
        if to_date and entry_date > to_date:
            continue
        entries.append(entry)

    entries.sort(key=lambda e: (e["date_obj"], e["log_id"]))
    return {
        "entries": [
            {
                "log_id": e["log_id"],
                "student_id": e["student_id"],
                "date": e["date"],
                "text": e["text"],
            }
            for e in entries
        ]
    }


def search_faqs(
    caller: CallerContext, args: dict[str, Any], store: DataStore
) -> dict[str, Any]:
    _validate_allowed_keys(args, {"query"})
    query = _require_non_empty_str(args, "query")

    raw_tokens = _tokenize(query)
    if not raw_tokens:
        raise ToolError(
            "invalid_request", "'query' must contain searchable words or numbers."
        )

    meaningful_tokens = [t for t in raw_tokens if t not in _STOPWORDS]
    if not meaningful_tokens:
        meaningful_tokens = raw_tokens

    expanded_tokens: list[set[str]] = []
    for tok in meaningful_tokens:
        variants = {tok, _stem_token(tok)}
        variants.update(_SYNONYMS.get(tok, set()))
        variants.update(_SYNONYMS.get(_stem_token(tok), set()))
        expanded_tokens.append(variants)

    normalized_query = " ".join(raw_tokens)
    scored: list[tuple[float, str, dict[str, Any]]] = []

    for faq in store.faqs:
        # Enforce audience boundary: teens and parents never see internal FAQs.
        if caller.role != "coach" and faq.get("audience") != "all":
            continue

        q_text = faq["question"].lower()
        a_text = faq["answer"].lower()
        c_text = faq.get("category", "").lower()

        q_tokens = set(_tokenize(q_text)) | {_stem_token(t) for t in _tokenize(q_text)}
        a_tokens = set(_tokenize(a_text)) | {_stem_token(t) for t in _tokenize(a_text)}
        c_tokens = set(_tokenize(c_text)) | {_stem_token(t) for t in _tokenize(c_text)}

        score = 0.0
        matched_groups = 0

        if normalized_query in q_text:
            score += 10.0

        for variants in expanded_tokens:
            if variants & q_tokens:
                score += 3.0
                matched_groups += 1
            elif variants & c_tokens:
                score += 2.0
                matched_groups += 1
            elif variants & a_tokens:
                score += 1.0
                matched_groups += 1

        if matched_groups == 0:
            continue

        # Bonus for matching a higher fraction of query terms.
        score += (matched_groups / len(expanded_tokens)) * 2.0
        scored.append((score, faq["updated_at"], faq))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    if scored:
        top_score = scored[0][0]
        min_score = max(1.5, top_score * 0.35)
        scored = [item for item in scored if item[0] >= min_score][:5]

    return {
        "results": [
            {
                "faq_id": faq["faq_id"],
                "question": faq["question"],
                "answer": faq["answer"],
                "updated_at": faq["updated_at"],
            }
            for _, _, faq in scored
        ]
    }


def reschedule_session(
    caller: CallerContext, args: dict[str, Any], store: DataStore
) -> dict[str, Any]:
    _validate_allowed_keys(args, {"session_id", "new_datetime"})
    sess_id = _require_non_empty_str(args, "session_id").upper()
    new_dt_raw = _require_non_empty_str(args, "new_datetime")

    # Date-only input lacks a time component -> ask for clarification.
    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", new_dt_raw):
        raise ToolError(
            "needs_clarification",
            "Please provide a specific time as well as a date in ISO-8601 format (for example, '2026-12-28T17:30:00+05:30').",
        )

    try:
        new_dt = parse_iso_datetime(new_dt_raw)
    except ValueError as exc:
        raise ToolError(
            "invalid_request",
            "new_datetime must be a valid ISO-8601 datetime string (for example, '2026-12-28T17:30:00+05:30').",
        ) from exc

    session = store.sessions.get(sess_id)
    if session is None:
        raise ToolError("not_found", f"Session '{sess_id}' was not found.")

    sid = authorize_student(caller, session["student_id"], store)
    student = store.students[sid]

    if student["status"] != "active":
        raise ToolError(
            "invalid_request",
            f"Cannot reschedule sessions while student '{sid}' has status '{student['status']}'.",
        )

    if session["status"] != "scheduled":
        raise ToolError(
            "invalid_request",
            f"Session '{sess_id}' cannot be rescheduled because its status is '{session['status']}'.",
        )

    old_dt = session["start_dt"]
    if old_dt <= store.now:
        raise ToolError(
            "invalid_request",
            f"Session '{sess_id}' cannot be rescheduled because it is already in the past.",
        )

    if old_dt - store.now < MIN_RESCHEDULE_NOTICE:
        raise ToolError(
            "invalid_request",
            "Sessions can only be rescheduled with at least 12 hours' notice before the scheduled start time.",
        )

    if new_dt <= store.now or (new_dt - store.now) < MIN_RESCHEDULE_NOTICE:
        raise ToolError(
            "invalid_request",
            "new_datetime must be at least 12 hours in the future from now.",
        )

    if new_dt == old_dt:
        raise ToolError(
            "invalid_request",
            "new_datetime matches the current scheduled time.",
        )

    new_date = new_dt.astimezone(DEFAULT_TIMEZONE).date()
    if WINTER_BREAK_START <= new_date <= WINTER_BREAK_END:
        raise ToolError(
            "invalid_request",
            "No sessions can be scheduled during the winter break (2026-12-30 to 2027-01-03).",
        )

    month_key = (sid, store.now.year, store.now.month)
    used_reschedules = store.reschedule_counts.get(month_key, 0)
    if used_reschedules >= MAX_RESCHEDULES_PER_MONTH:
        raise ToolError(
            "invalid_request",
            f"Student '{sid}' has reached the monthly limit of {MAX_RESCHEDULES_PER_MONTH} rescheduled sessions.",
        )

    new_end = new_dt + timedelta(minutes=session["duration_min"])
    for other in store.sessions.values():
        if other["session_id"] == sess_id or other["status"] != "scheduled":
            continue
        other_start = other["start_dt"]
        other_end = other_start + timedelta(minutes=other["duration_min"])
        if new_dt < other_end and other_start < new_end:
            if other["student_id"] == sid:
                raise ToolError(
                    "invalid_request",
                    f"Student '{sid}' already has session '{other['session_id']}' scheduled at that time.",
                )
            if other["mentor_id"] == session["mentor_id"]:
                raise ToolError(
                    "invalid_request",
                    f"Mentor '{session['mentor_name']}' already has another session scheduled at that time.",
                )

    old_start_iso = session["start"]
    session["start_dt"] = new_dt
    session["start"] = new_dt.isoformat()
    store.reschedule_counts[month_key] = used_reschedules + 1

    store.append_action_log(
        {
            "tool": "reschedule_session",
            "caller_id": caller.caller_id,
            "role": caller.role,
            "student_id": sid,
            "session_id": sess_id,
            "old_datetime": old_start_iso,
            "new_datetime": session["start"],
        }
    )

    return {"session": _serialize_session(session, caller.role)}


def escalate_to_coach(
    caller: CallerContext, args: dict[str, Any], store: DataStore
) -> dict[str, Any]:
    _validate_allowed_keys(args, {"student_id", "reason", "summary"})
    sid = authorize_student(caller, args.get("student_id"), store)
    reason = _require_non_empty_str(args, "reason")
    summary = _require_non_empty_str(args, "summary")

    coach_id = store.students[sid]["coach_id"]
    task_id = store.next_task_id()

    task = {
        "task_id": task_id,
        "student_id": sid,
        "coach_id": coach_id,
        "reason": reason,
    }

    store.append_action_log(
        {
            "tool": "escalate_to_coach",
            "caller_id": caller.caller_id,
            "role": caller.role,
            "task_id": task_id,
            "student_id": sid,
            "coach_id": coach_id,
            "reason": reason,
            "summary": summary,
        }
    )

    return {"task": task}


def log_feedback(
    caller: CallerContext, args: dict[str, Any], store: DataStore
) -> dict[str, Any]:
    _validate_allowed_keys(args, {"student_id", "text"})
    sid = authorize_student(caller, args.get("student_id"), store)
    text = _require_non_empty_str(args, "text")

    feedback_id = store.next_feedback_id()
    feedback = {
        "feedback_id": feedback_id,
        "student_id": sid,
    }

    store.append_action_log(
        {
            "tool": "log_feedback",
            "caller_id": caller.caller_id,
            "role": caller.role,
            "feedback_id": feedback_id,
            "student_id": sid,
            "text": text,
        }
    )

    return {"feedback": feedback}


TOOL_HANDLERS = {
    "list_students": list_students,
    "get_roadmap": get_roadmap,
    "list_sessions": list_sessions,
    "get_progress": get_progress,
    "search_faqs": search_faqs,
    "reschedule_session": reschedule_session,
    "escalate_to_coach": escalate_to_coach,
    "log_feedback": log_feedback,
}


TOOL_DEFINITIONS = [
    {
        "name": "list_students",
        "description": (
            "List the students that the authenticated caller is authorized to view or act for "
            "(for a teen: only themselves; for a parent: their linked child or children; "
            "for a coach: their assigned students). Call this first when you need a student_id "
            "or when a caller refers to a student by name. If multiple students match a name "
            "(for example, two students named Aarav), ask the caller to clarify before taking action. "
            "Returns student_id, name, grade, coach_id, and status (active or paused). "
            "Errors: forbidden (invalid caller for role), invalid_request (blank name)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "Optional case-insensitive partial or full student name filter.",
                }
            },
            "required": [],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_roadmap",
        "description": (
            "Fetch a student's personal roadmap of goals and milestones with statuses "
            "(done, in_progress, not_started) and due dates. Check the returned updated_at "
            "date; if recent activity happened after updated_at, also call get_progress for "
            "up-to-date coach notes. Newly onboarded students may not have a roadmap yet "
            "(returns not_found). Errors: forbidden (caller cannot access student), "
            "not_found (unknown student or no roadmap yet), invalid_request."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "The target student's ID (e.g., 'ST001').",
                }
            },
            "required": ["student_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "list_sessions",
        "description": (
            "List mentor sessions for an authorized student, sorted earliest first by start time "
            "(converted to Asia/Kolkata +05:30). Pass status='upcoming' for future scheduled "
            "sessions only (excludes past and cancelled sessions), status='past' for sessions "
            "before the current time, or omit status for all sessions including cancelled ones. "
            "Only family-safe summaries are included for teens and parents; internal mentor notes "
            "are visible only to coaches. Errors: forbidden, not_found, invalid_request."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "The target student's ID (e.g., 'ST001').",
                },
                "status": {
                    "type": "string",
                    "enum": ["upcoming", "past"],
                    "description": "Optional filter: 'upcoming', 'past', or omit for all sessions.",
                },
            },
            "required": ["student_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "get_progress",
        "description": (
            "Fetch dated coach progress log entries for an authorized student, sorted earliest "
            "first with dates normalized to YYYY-MM-DD. Optionally filter with inclusive 'from' "
            "and 'to' dates (YYYY-MM-DD). Use this alongside get_roadmap to check recent progress "
            "since the roadmap was last updated. Errors: forbidden, not_found, invalid_request "
            "(bad date format or 'from' after 'to')."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "The target student's ID (e.g., 'ST012').",
                },
                "from": {
                    "type": "string",
                    "description": "Optional inclusive start date in YYYY-MM-DD format.",
                },
                "to": {
                    "type": "string",
                    "description": "Optional inclusive end date in YYYY-MM-DD format.",
                },
            },
            "required": ["student_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "search_faqs",
        "description": (
            "Search Alcovia program FAQs by natural-language query or keywords (e.g., "
            "rescheduling rules, session length, refunds, winter break, workshops, support hours). "
            "Automatically returns the most up-to-date policy when older entries were superseded, "
            "and filters out internal staff-only FAQs for teen and parent callers. Returns an empty "
            "list if no FAQ matches; do not guess answers when results are empty. "
            "Errors: forbidden (invalid caller), invalid_request (blank query)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords or question to search in the FAQ knowledge base.",
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "reschedule_session",
        "description": (
            "Move an upcoming scheduled session to a new date and time. Enforces program rules: "
            "caller must be authorized for the student; student must be active (not paused); "
            "session must be 'scheduled' (not completed or cancelled); at least 12 hours' notice "
            "is required before both the current start time and the new time; new_datetime cannot "
            "fall during winter break (2026-12-30 to 2027-01-03); each student may reschedule at "
            "most 3 sessions per month; and the new slot cannot conflict with another scheduled "
            "session for the student or mentor. Provide new_datetime as an ISO-8601 timestamp "
            "with timezone (e.g., '2026-12-28T17:30:00+05:30'). Errors: forbidden, not_found, "
            "needs_clarification (date given without time), invalid_request (policy violation)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "session_id": {
                    "type": "string",
                    "description": "ID of the scheduled session to move (e.g., 'S005').",
                },
                "new_datetime": {
                    "type": "string",
                    "description": "New ISO-8601 start datetime with timezone (e.g., '2026-12-28T17:30:00+05:30').",
                },
            },
            "required": ["session_id", "new_datetime"],
            "additionalProperties": False,
        },
    },
    {
        "name": "escalate_to_coach",
        "description": (
            "Create a follow-up task for the student's assigned guidance coach when a request "
            "requires human intervention (such as changing a mentor, pausing the programme, "
            "refunds, or personal/fee concerns). Automatically routes to the student's assigned "
            "coach. Errors: forbidden, not_found, invalid_request (missing reason or summary)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "The student's ID (e.g., 'ST009').",
                },
                "reason": {
                    "type": "string",
                    "description": "Short category or reason code (e.g., 'mentor_change', 'programme_pause', 'billing_support').",
                },
                "summary": {
                    "type": "string",
                    "description": "Clear factual summary of what the caller asked for and relevant context for the coach.",
                },
            },
            "required": ["student_id", "reason", "summary"],
            "additionalProperties": False,
        },
    },
    {
        "name": "log_feedback",
        "description": (
            "Record positive feedback, suggestions, or a complaint about sessions, workshops, "
            "or the programme for an authorized student. Errors: forbidden, not_found, "
            "invalid_request (empty feedback text)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "student_id": {
                    "type": "string",
                    "description": "The student's ID (e.g., 'ST010').",
                },
                "text": {
                    "type": "string",
                    "description": "The feedback or complaint text to record.",
                },
            },
            "required": ["student_id", "text"],
            "additionalProperties": False,
        },
    },
]
