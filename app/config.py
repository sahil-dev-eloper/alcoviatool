"""Configuration and domain policy constants."""

from datetime import date, timedelta, timezone
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
ACTIONS_LOG_PATH = BASE_DIR / "actions_log.jsonl"

DEFAULT_TIMEZONE = timezone(timedelta(hours=5, minutes=30), name="Asia/Kolkata")

# Rescheduling rules derived from faqs.json (F017 & F016).
MIN_RESCHEDULE_NOTICE = timedelta(hours=12)
MAX_RESCHEDULES_PER_MONTH = 3
WINTER_BREAK_START = date(2026, 12, 30)
WINTER_BREAK_END = date(2027, 1, 3)

VALID_ROLES = frozenset({"teen", "parent", "coach"})
VALID_ERROR_CODES = frozenset(
    {"forbidden", "not_found", "invalid_request", "needs_clarification"}
)
