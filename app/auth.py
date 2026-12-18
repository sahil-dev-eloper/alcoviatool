"""Centralized error types, caller authentication, and privacy authorization."""

from dataclasses import dataclass
from typing import Any

from app.config import VALID_ERROR_CODES, VALID_ROLES


class ToolError(Exception):
    """Structured domain error mapped to the tool response envelope."""

    def __init__(self, code: str, message: str) -> None:
        if code not in VALID_ERROR_CODES:
            raise ValueError(f"Invalid error code: {code}")
        self.code = code
        self.message = message
        super().__init__(message)


@dataclass(frozen=True)
class CallerContext:
    """Verified caller identity and the set of student IDs they may access."""

    caller_id: str
    role: str
    allowed_student_ids: frozenset[str]


def authenticate_caller(
    caller_id: Any, role: Any, store: Any
) -> CallerContext:
    """Validate role and caller_id against the store and return authorized scope."""
    if not isinstance(role, str) or role.strip().lower() not in VALID_ROLES:
        raise ToolError(
            "invalid_request",
            "role must be one of 'teen', 'parent', or 'coach'.",
        )
    normalized_role = role.strip().lower()

    if not isinstance(caller_id, str) or not caller_id.strip():
        raise ToolError("invalid_request", "caller_id must be a non-empty string.")
    normalized_id = caller_id.strip().upper()

    if normalized_role == "teen":
        student = store.students.get(normalized_id)
        if not student:
            raise ToolError(
                "forbidden",
                f"Caller '{normalized_id}' is not authorized for role 'teen'.",
            )
        allowed = frozenset({normalized_id})
    elif normalized_role == "parent":
        parent = store.parents.get(normalized_id)
        if not parent:
            raise ToolError(
                "forbidden",
                f"Caller '{normalized_id}' is not authorized for role 'parent'.",
            )
        allowed = frozenset(sid.upper() for sid in parent["student_ids"])
    else:  # coach
        coach = store.coaches.get(normalized_id)
        if not coach:
            raise ToolError(
                "forbidden",
                f"Caller '{normalized_id}' is not authorized for role 'coach'.",
            )
        allowed = frozenset(sid.upper() for sid in coach["student_ids"])

    return CallerContext(
        caller_id=normalized_id,
        role=normalized_role,
        allowed_student_ids=allowed,
    )


def authorize_student(
    caller: CallerContext, student_id: Any, store: Any
) -> str:
    """Verify student_id exists and is within the caller's authorized scope."""
    if not isinstance(student_id, str) or not student_id.strip():
        raise ToolError("invalid_request", "student_id must be a non-empty string.")
    normalized_sid = student_id.strip().upper()

    if normalized_sid not in store.students:
        raise ToolError("not_found", f"Student '{normalized_sid}' was not found.")

    if normalized_sid not in caller.allowed_student_ids:
        raise ToolError(
            "forbidden",
            f"Caller '{caller.caller_id}' ({caller.role}) is not permitted to access student '{normalized_sid}'.",
        )
    return normalized_sid
