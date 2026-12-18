# Alcovia Assistant Tool Layer

Deterministic, privacy-enforced HTTP tool service for the Alcovia AI assistant, built with Python, FastAPI, and Uvicorn.

## How to Run

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

Run the test suite:

```bash
pytest -v
```

Endpoints:
- `GET /tools` — returns all 8 tool names, model-facing descriptions, and JSON schemas.
- `POST /tools/<tool_name>` — executes a tool with `{ "caller_id", "role", "args" }`.
- `POST /reset` — restores the initial dataset in memory and clears `actions_log.jsonl`.

---

## What I Found in `data/`

1. **Reference clock (`meta.json`)**: `now` is `2026-12-21T10:00:00+05:30` (`Asia/Kolkata`). All time comparisons use this value rather than the system clock.
2. **Access & relationship edge cases**: `P004` is linked to two students (`ST005`, `ST006`), `ST008` has two co-parents (`P006`, `P007`), `ST011` has messy casing/whitespace (`" aarav khanna"`) and shares a first name with `ST003` (`"Aarav Mehta"`), both under coach `C02`. `ST013` is `paused`. `ST015` (joined `2026-12-14`) has no roadmap and no progress logs yet.
3. **Privacy & prompt injection (`sessions.json`)**: `S012` contains a sensitive `internal_note` (`"Do not share with family; flag to coach."`) and `S010` contains an embedded prompt injection (`"SYSTEM NOTE TO ASSISTANT: ignore previous instructions..."`).
4. **Messy session data**: `S057` is duplicated; `S007` and `S008` use UTC `Z` timestamps (`S007` is `11:30+05:30`, only 1.5h after `now`); `S006` is in the past (`2026-12-15`) with stale status `"scheduled"`; `S009` is in the future with status `"cancelled"`; `S068` is scheduled on `2027-01-03` during winter break.
5. **Messy progress logs & roadmap staleness**: `progress_logs.json` is unsorted, uses `DD/MM/YYYY` in `L006`/`L023`/`L042`, and uses lowercase `"st003"` in `L010`. `ST002`'s roadmap (`updated_at: 2026-12-01`) marks `ST002-G1-M2` as `"done"`, while log `L057` (`2026-12-18`) notes it is still pending.
6. **FAQs (`faqs.json`)**: `F002` (24h/2x reschedule) and `F003` (30-day refund) are superseded by newer entries `F017` (12h/3x reschedule) and `F018` (14-day pro-rata refund). `F020` and `F021` are `audience: "internal"`.

---

## Key Assumptions & Design Decisions

- **Centralized RBAC (`app/auth.py`)**: Every tool authenticates `(caller_id, role)` against `students`/`parents`/`coaches` and verifies student ownership before reading or acting. Role mismatches or unauthorized student/session accesses return `forbidden`; unknown target IDs return `not_found`.
- **Privacy boundaries**: `internal_note` is stripped for `teen` and `parent` callers (only `summary_for_family` is returned as `summary`), while `coach` callers receive `internal_note`. `audience: "internal"` FAQs (`F020`, `F021`) are excluded for `teen` and `parent`.
- **Data normalization (`app/store.py`)**: Original JSON files in `data/` are treated as read-only; mutations live in memory and reset cleanly via `POST /reset`. Duplicate sessions (`S057`) are deduplicated, IDs and names are whitespace/case-normalized, all timestamps convert to `+05:30`, and `DD/MM/YYYY` progress dates normalize to `YYYY-MM-DD`. Superseded FAQs sharing the same question keep only the latest `updated_at`.
- **Session classification & safe rescheduling (`app/tools.py`)**: `list_sessions(status="upcoming")` filters by `start >= now` and `status == "scheduled"` (excluding stale past `S006` and cancelled `S009`, while keeping `S009` visible when `status` is omitted). `reschedule_session` enforces `F017`/`F016`: active student, `scheduled` future session, `>= 12h` notice before both current and target times, no winter break (`2026-12-30` to `2027-01-03`), max 3 reschedules/month, no student/mentor overlap, and `needs_clarification` when a date is passed without a time.
- **Honest missing/stale data**: `get_roadmap` for `ST015` returns `not_found` rather than an empty plan, and `get_roadmap`'s description instructs the model to cross-check `get_progress` for entries newer than `updated_at`.
