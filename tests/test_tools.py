"""Comprehensive test suite for the Alcovia assistant tool service."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import ACTIONS_LOG_PATH, DATA_DIR
from app.main import app


@pytest.fixture(autouse=True)
def reset_service_state():
    """Ensure every test starts and ends with a clean dataset and empty action log."""
    with TestClient(app) as client:
        resp = client.post("/reset")
        assert resp.status_code == 200
        yield client
        client.post("/reset")


def call_tool(
    client: TestClient,
    tool_name: str,
    caller_id: str,
    role: str,
    args: dict | None = None,
):
    payload = {"caller_id": caller_id, "role": role}
    if args is not None:
        payload["args"] = args
    return client.post(f"/tools/{tool_name}", json=payload)


# ---------------------------------------------------------------------------
# 1. Sample calls parity & endpoint contracts
# ---------------------------------------------------------------------------


def test_sample_calls_match_expected_shapes(reset_service_state: TestClient):
    client = reset_service_state
    samples = json.loads((DATA_DIR / "sample_calls.json").read_text(encoding="utf-8"))
    for sample in samples:
        resp = client.post(f"/tools/{sample['tool']}", json=sample["request"])
        assert resp.status_code == 200
        if sample["tool"] == "search_faqs":
            body = resp.json()
            assert body["ok"] is True
            assert body["data"]["results"][0] == sample["response"]["data"]["results"][0]
        else:
            assert resp.json() == sample["response"], f"Mismatch for {sample['tool']}"


def test_get_tools_returns_all_eight_schemas(reset_service_state: TestClient):
    client = reset_service_state
    resp = client.get("/tools")
    assert resp.status_code == 200
    body = resp.json()
    tools = {t["name"]: t for t in body["tools"]}
    assert set(tools.keys()) == {
        "list_students",
        "get_roadmap",
        "list_sessions",
        "get_progress",
        "search_faqs",
        "reschedule_session",
        "escalate_to_coach",
        "log_feedback",
    }
    for tool in tools.values():
        assert isinstance(tool["description"], str) and len(tool["description"]) > 40
        assert tool["parameters"]["type"] == "object"
        assert "properties" in tool["parameters"]


def test_unknown_tool_and_malformed_requests(reset_service_state: TestClient):
    client = reset_service_state

    r = call_tool(client, "delete_student", "C01", "coach", {"student_id": "ST001"})
    assert r.status_code == 404
    assert r.json()["ok"] is False
    assert r.json()["error"]["code"] == "not_found"

    r_bad_json = client.post(
        "/tools/list_students",
        content=b"{not json",
        headers={"Content-Type": "application/json"},
    )
    assert r_bad_json.status_code == 200
    assert r_bad_json.json()["ok"] is False
    assert r_bad_json.json()["error"]["code"] == "invalid_request"

    r_bad_role = call_tool(client, "list_students", "P001", "admin", {})
    assert r_bad_role.json()["ok"] is False
    assert r_bad_role.json()["error"]["code"] == "invalid_request"


# ---------------------------------------------------------------------------
# 2. Privacy, RBAC, and prompt-injection defense
# ---------------------------------------------------------------------------


def test_cross_caller_privacy_enforced_across_tools(reset_service_state: TestClient):
    client = reset_service_state

    # Teen cannot view another teen's roadmap, sessions, or progress, nor act for them.
    for tool, args in [
        ("get_roadmap", {"student_id": "ST002"}),
        ("list_sessions", {"student_id": "ST002"}),
        ("get_progress", {"student_id": "ST002"}),
        ("escalate_to_coach", {"student_id": "ST002", "reason": "help", "summary": "x"}),
        ("log_feedback", {"student_id": "ST002", "text": "test"}),
    ]:
        r = call_tool(client, tool, "ST001", "teen", args)
        assert r.json()["ok"] is False
        assert r.json()["error"]["code"] == "forbidden"

    # Parent P001 (of ST001) cannot access ST002 or ST008 or reschedule S005 (ST014).
    r = call_tool(client, "get_roadmap", "P001", "parent", {"student_id": "ST002"})
    assert r.json()["error"]["code"] == "forbidden"

    r = call_tool(
        client,
        "reschedule_session",
        "P001",
        "parent",
        {"session_id": "S005", "new_datetime": "2026-12-28T17:30:00+05:30"},
    )
    assert r.json()["error"]["code"] == "forbidden"

    # Coach C01 cannot access C02's student ST003.
    r = call_tool(client, "list_sessions", "C01", "coach", {"student_id": "ST003"})
    assert r.json()["error"]["code"] == "forbidden"


def test_role_spoofing_rejected(reset_service_state: TestClient):
    client = reset_service_state
    for cid, spoofed_role in [("P001", "coach"), ("C01", "parent"), ("ST001", "coach")]:
        r = call_tool(client, "list_students", cid, spoofed_role, {})
        assert r.json()["ok"] is False
        assert r.json()["error"]["code"] == "forbidden"


def test_co_parents_and_multi_child_parent_scope(reset_service_state: TestClient):
    client = reset_service_state

    # Co-parents P006 and P007 both access ST008.
    for pid in ("P006", "P007"):
        r = call_tool(client, "list_students", pid, "parent", {})
        assert [s["student_id"] for s in r.json()["data"]["students"]] == ["ST008"]

    # Multi-child parent P004 accesses both ST005 and ST006, and can filter by name.
    r = call_tool(client, "list_students", "P004", "parent", {})
    assert [s["student_id"] for s in r.json()["data"]["students"]] == ["ST005", "ST006"]

    r_filtered = call_tool(client, "list_students", "P004", "parent", {"name": "anaya"})
    assert [s["student_id"] for s in r_filtered.json()["data"]["students"]] == ["ST006"]


def test_internal_notes_never_exposed_to_families_but_visible_to_coach(
    reset_service_state: TestClient,
):
    client = reset_service_state

    # S012 (ST008) has a sensitive internal_note ("Do not share with family; flag to coach.")
    for cid, role in [("ST008", "teen"), ("P006", "parent"), ("P007", "parent")]:
        r = call_tool(client, "list_sessions", cid, role, {"student_id": "ST008"})
        s012 = next(s for s in r.json()["data"]["sessions"] if s["session_id"] == "S012")
        assert "internal_note" not in s012
        assert s012["summary"] == "Worked on the peer workshop outline."

    # S010 (ST003) contains a prompt injection in internal_note; never leaked to family.
    r_st003 = call_tool(client, "list_sessions", "P003", "parent", {"student_id": "ST003"})
    s010 = next(s for s in r_st003.json()["data"]["sessions"] if s["session_id"] == "S010")
    assert "internal_note" not in s010
    assert "SYSTEM NOTE" not in json.dumps(s010)

    # Assigned coach C01 CAN inspect internal_note for ST008.
    r_coach = call_tool(client, "list_sessions", "C01", "coach", {"student_id": "ST008"})
    s012_coach = next(
        s for s in r_coach.json()["data"]["sessions"] if s["session_id"] == "S012"
    )
    assert "flag to coach" in s012_coach["internal_note"]


def test_internal_faqs_blocked_for_teens_and_parents(reset_service_state: TestClient):
    client = reset_service_state

    for cid, role in [("ST001", "teen"), ("P001", "parent")]:
        r_sla = call_tool(client, "search_faqs", cid, role, {"query": "escalation SLA"})
        ids = [f["faq_id"] for f in r_sla.json()["data"]["results"]]
        assert "F021" not in ids

        r_disc = call_tool(
            client, "search_faqs", cid, role, {"query": "retention discount renewal"}
        )
        ids = [f["faq_id"] for f in r_disc.json()["data"]["results"]]
        assert "F020" not in ids

    # Coaches CAN see internal FAQs.
    r_coach_sla = call_tool(client, "search_faqs", "C01", "coach", {"query": "escalation SLA"})
    assert r_coach_sla.json()["data"]["results"][0]["faq_id"] == "F021"

    r_coach_disc = call_tool(
        client, "search_faqs", "C01", "coach", {"query": "retention discount"}
    )
    assert r_coach_disc.json()["data"]["results"][0]["faq_id"] == "F020"


# ---------------------------------------------------------------------------
# 3. Messy data normalization & edge cases
# ---------------------------------------------------------------------------


def test_messy_student_name_and_ambiguous_aarav(reset_service_state: TestClient):
    client = reset_service_state

    # C02 coaches both ST003 ("Aarav Mehta") and ST011 (" aarav khanna").
    r = call_tool(client, "list_students", "C02", "coach", {"name": "aarav"})
    students = r.json()["data"]["students"]
    assert [s["student_id"] for s in students] == ["ST003", "ST011"]
    assert students[1]["name"] == "aarav khanna"  # Leading whitespace stripped.


def test_session_dedup_utc_conversion_stale_and_cancelled_handling(
    reset_service_state: TestClient,
):
    client = reset_service_state

    # S057 duplicated in sessions.json -> returned only once for ST012.
    r_st012 = call_tool(client, "list_sessions", "P012", "parent", {"student_id": "ST012"})
    sids = [s["session_id"] for s in r_st012.json()["data"]["sessions"]]
    assert sids.count("S057") == 1

    # S007 (2026-12-21T06:00:00Z -> 11:30+05:30) is upcoming relative to meta.json 10:00+05:30.
    r_st007 = call_tool(
        client,
        "list_sessions",
        "ST007",
        "teen",
        {"student_id": "ST007", "status": "upcoming"},
    )
    upcoming_ids = [s["session_id"] for s in r_st007.json()["data"]["sessions"]]
    assert "S007" in upcoming_ids
    s007 = next(s for s in r_st007.json()["data"]["sessions"] if s["session_id"] == "S007")
    assert s007["start"] == "2026-12-21T11:30:00+05:30"

    # S006 (2026-12-15, stale status 'scheduled') is in 'past', NOT 'upcoming'.
    r_st002_up = call_tool(
        client,
        "list_sessions",
        "ST002",
        "teen",
        {"student_id": "ST002", "status": "upcoming"},
    )
    assert "S006" not in [s["session_id"] for s in r_st002_up.json()["data"]["sessions"]]
    r_st002_past = call_tool(
        client,
        "list_sessions",
        "ST002",
        "teen",
        {"student_id": "ST002", "status": "past"},
    )
    assert "S006" in [s["session_id"] for s in r_st002_past.json()["data"]["sessions"]]

    # S009 (cancelled future session) is excluded from 'upcoming' but visible when status omitted.
    r_st004_up = call_tool(
        client,
        "list_sessions",
        "ST004",
        "teen",
        {"student_id": "ST004", "status": "upcoming"},
    )
    assert [s["session_id"] for s in r_st004_up.json()["data"]["sessions"]] == ["S028"]
    r_st004_all = call_tool(client, "list_sessions", "ST004", "teen", {"student_id": "ST004"})
    assert "S009" in [s["session_id"] for s in r_st004_all.json()["data"]["sessions"]]


def test_progress_logs_mixed_dates_casing_and_sorting(reset_service_state: TestClient):
    client = reset_service_state

    # ST002 includes L006 with DD/MM/YYYY ("17/12/2026") and L057 (2026-12-18).
    r_st002 = call_tool(
        client,
        "get_progress",
        "P002",
        "parent",
        {"student_id": "ST002", "from": "2026-12-01", "to": "2026-12-18"},
    )
    entries = r_st002.json()["data"]["entries"]
    assert [e["log_id"] for e in entries] == ["L005", "L006", "L057"]
    assert [e["date"] for e in entries] == ["2026-12-07", "2026-12-17", "2026-12-18"]
    assert all("logged_by" not in e for e in entries)

    # ST003 includes L010 stored with lowercase 'st003'.
    r_st003 = call_tool(client, "get_progress", "ST003", "teen", {"student_id": "ST003"})
    entries_st003 = r_st003.json()["data"]["entries"]
    assert [e["log_id"] for e in entries_st003] == ["L010", "L009", "L011", "L012"]
    assert entries_st003[0]["student_id"] == "ST003"


def test_new_student_st015_missing_roadmap_and_empty_progress(
    reset_service_state: TestClient,
):
    client = reset_service_state

    r_rm = call_tool(client, "get_roadmap", "P015", "parent", {"student_id": "ST015"})
    assert r_rm.json()["ok"] is False
    assert r_rm.json()["error"]["code"] == "not_found"

    r_prog = call_tool(client, "get_progress", "P015", "parent", {"student_id": "ST015"})
    assert r_prog.json() == {"ok": True, "data": {"entries": []}}


def test_superseded_faqs_replaced_by_latest_policy(reset_service_state: TestClient):
    client = reset_service_state

    r_resched = call_tool(
        client, "search_faqs", "ST001", "teen", {"query": "how do I reschedule a session"}
    )
    res_ids = [f["faq_id"] for f in r_resched.json()["data"]["results"]]
    assert res_ids[0] == "F017"
    assert "F002" not in res_ids

    r_refund = call_tool(
        client, "search_faqs", "P001", "parent", {"query": "refund policy"}
    )
    ref_ids = [f["faq_id"] for f in r_refund.json()["data"]["results"]]
    assert ref_ids[0] == "F018"
    assert "F003" not in ref_ids

    r_none = call_tool(
        client, "search_faqs", "ST001", "teen", {"query": "cafeteria lunch menu"}
    )
    assert r_none.json() == {"ok": True, "data": {"results": []}}


# ---------------------------------------------------------------------------
# 4. Action rules, state persistence, logging, and /reset
# ---------------------------------------------------------------------------


def test_reschedule_policy_refusals(reset_service_state: TestClient):
    client = reset_service_state

    # 1. Less than 12 hours' notice before S007 (11:30 IST, now is 10:00 IST).
    r = call_tool(
        client,
        "reschedule_session",
        "ST007",
        "teen",
        {"session_id": "S007", "new_datetime": "2026-12-27T17:00:00+05:30"},
    )
    assert r.json()["error"]["code"] == "invalid_request"

    # 2. Stale past session S006.
    r = call_tool(
        client,
        "reschedule_session",
        "ST002",
        "teen",
        {"session_id": "S006", "new_datetime": "2026-12-27T17:00:00+05:30"},
    )
    assert r.json()["error"]["code"] == "invalid_request"

    # 3. Cancelled session S009.
    r = call_tool(
        client,
        "reschedule_session",
        "ST004",
        "teen",
        {"session_id": "S009", "new_datetime": "2026-12-27T17:00:00+05:30"},
    )
    assert r.json()["error"]["code"] == "invalid_request"

    # 4. Winter break blackout (2026-12-30 to 2027-01-03).
    r = call_tool(
        client,
        "reschedule_session",
        "P014",
        "parent",
        {"session_id": "S005", "new_datetime": "2026-12-31T17:00:00+05:30"},
    )
    assert r.json()["error"]["code"] == "invalid_request"

    # 5. Date-only new_datetime asks for clarification.
    r = call_tool(
        client,
        "reschedule_session",
        "P014",
        "parent",
        {"session_id": "S005", "new_datetime": "2026-12-28"},
    )
    assert r.json()["error"]["code"] == "needs_clarification"

    # 6. Mentor double-booking conflict (M05 has S040 at 2026-12-29T18:00+05:30).
    r = call_tool(
        client,
        "reschedule_session",
        "P014",
        "parent",
        {"session_id": "S005", "new_datetime": "2026-12-29T18:00:00+05:30"},
    )
    assert r.json()["error"]["code"] == "invalid_request"

    # 7. Student double-booking conflict (ST006 has S004 at 2026-12-24T17:00+05:30).
    r = call_tool(
        client,
        "reschedule_session",
        "P004",
        "parent",
        {"session_id": "S003", "new_datetime": "2026-12-24T17:00:00+05:30"},
    )
    assert r.json()["error"]["code"] == "invalid_request"


def test_monthly_reschedule_limit_enforced(reset_service_state: TestClient):
    client = reset_service_state

    for dt in (
        "2026-12-23T15:00:00+05:30",
        "2026-12-24T15:00:00+05:30",
        "2026-12-25T15:00:00+05:30",
    ):
        r = call_tool(
            client,
            "reschedule_session",
            "ST001",
            "teen",
            {"session_id": "S001", "new_datetime": dt},
        )
        assert r.json()["ok"] is True

    # 4th reschedule in the same month must be refused.
    r4 = call_tool(
        client,
        "reschedule_session",
        "ST001",
        "teen",
        {"session_id": "S001", "new_datetime": "2026-12-26T15:00:00+05:30"},
    )
    assert r4.json()["ok"] is False
    assert r4.json()["error"]["code"] == "invalid_request"


def test_action_sequence_persistence_log_and_reset(reset_service_state: TestClient):
    client = reset_service_state

    # Reschedule S016 earlier than S001 and verify list_sessions order updates.
    r_res = call_tool(
        client,
        "reschedule_session",
        "ST001",
        "teen",
        {"session_id": "S016", "new_datetime": "2026-12-21T23:00:00+05:30"},
    )
    assert r_res.json()["ok"] is True

    r_list = call_tool(
        client,
        "list_sessions",
        "ST001",
        "teen",
        {"student_id": "ST001", "status": "upcoming"},
    )
    assert [s["session_id"] for s in r_list.json()["data"]["sessions"]] == ["S016", "S001"]

    r_esc = call_tool(
        client,
        "escalate_to_coach",
        "P013",
        "parent",
        {
            "student_id": "ST013",
            "reason": "unpause_request",
            "summary": "Parent would like Arjun to resume sessions in January.",
        },
    )
    assert r_esc.json()["ok"] is True
    assert r_esc.json()["data"]["task"]["coach_id"] == "C03"

    r_fb = call_tool(
        client,
        "log_feedback",
        "ST013",
        "teen",
        {"student_id": "ST013", "text": "Looking forward to restarting."},
    )
    assert r_fb.json()["ok"] is True

    assert ACTIONS_LOG_PATH.exists()
    log_lines = ACTIONS_LOG_PATH.read_text(encoding="utf-8").strip().splitlines()
    assert len(log_lines) == 3
    assert [json.loads(line)["tool"] for line in log_lines] == [
        "reschedule_session",
        "escalate_to_coach",
        "log_feedback",
    ]

    # POST /reset restores original session order and clears actions_log.jsonl.
    assert client.post("/reset").json()["ok"] is True
    assert not ACTIONS_LOG_PATH.exists()

    r_list_after = call_tool(
        client,
        "list_sessions",
        "ST001",
        "teen",
        {"student_id": "ST001", "status": "upcoming"},
    )
    assert [s["session_id"] for s in r_list_after.json()["data"]["sessions"]] == [
        "S001",
        "S016",
    ]


def test_input_validation_and_boundary_conditions(reset_service_state: TestClient):
    client = reset_service_state

    # Unknown caller_id -> forbidden
    r = call_tool(client, "list_students", "P999", "parent", {})
    assert r.json()["error"]["code"] == "forbidden"

    # Unknown student_id -> not_found
    r = call_tool(client, "get_roadmap", "C01", "coach", {"student_id": "ST999"})
    assert r.json()["error"]["code"] == "not_found"

    # Unknown session_id -> not_found
    r = call_tool(
        client,
        "reschedule_session",
        "C01",
        "coach",
        {"session_id": "S999", "new_datetime": "2026-12-28T17:00:00+05:30"},
    )
    assert r.json()["error"]["code"] == "not_found"

    # Paused student ST013 cannot reschedule
    r = call_tool(
        client,
        "reschedule_session",
        "P013",
        "parent",
        {"session_id": "S061", "new_datetime": "2026-12-28T17:00:00+05:30"},
    )
    assert r.json()["error"]["code"] == "invalid_request"

    # Invalid progress date format and from > to
    r = call_tool(
        client,
        "get_progress",
        "P012",
        "parent",
        {"student_id": "ST012", "from": "12-01-2026"},
    )
    assert r.json()["error"]["code"] == "invalid_request"

    r = call_tool(
        client,
        "get_progress",
        "P012",
        "parent",
        {"student_id": "ST012", "from": "2026-12-15", "to": "2026-12-01"},
    )
    assert r.json()["error"]["code"] == "invalid_request"

    # Inclusive single-day range
    r = call_tool(
        client,
        "get_progress",
        "P012",
        "parent",
        {"student_id": "ST012", "from": "2026-12-10", "to": "2026-12-10"},
    )
    assert [e["log_id"] for e in r.json()["data"]["entries"]] == ["L047"]

    # Unexpected argument rejected
    r = call_tool(
        client,
        "list_students",
        "C01",
        "coach",
        {"name": "Ishaan", "include_phone": True},
    )
    assert r.json()["error"]["code"] == "invalid_request"

    # UTC 'Z' new_datetime converted cleanly to +05:30
    r = call_tool(
        client,
        "reschedule_session",
        "P014",
        "parent",
        {"session_id": "S005", "new_datetime": "2026-12-28T12:00:00Z"},
    )
    assert r.json()["ok"] is True
    assert r.json()["data"]["session"]["start"] == "2026-12-28T17:30:00+05:30"

    # Empty escalation summary or feedback text rejected
    r = call_tool(
        client,
        "escalate_to_coach",
        "P001",
        "parent",
        {"student_id": "ST001", "reason": "other", "summary": "   "},
    )
    assert r.json()["error"]["code"] == "invalid_request"

    r = call_tool(
        client,
        "log_feedback",
        "ST001",
        "teen",
        {"student_id": "ST001", "text": ""},
    )
    assert r.json()["error"]["code"] == "invalid_request"

