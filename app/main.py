"""HTTP server exposing the Alcovia assistant tool layer."""

from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.auth import ToolError, authenticate_caller
from app.store import DataStore
from app.tools import TOOL_DEFINITIONS, TOOL_HANDLERS

store = DataStore()
app = FastAPI(
    title="Alcovia Assistant Tool Layer",
    version="1.0.0",
    description="Safe, deterministic HTTP tool service for the Alcovia AI assistant.",
)


def _error_response(code: str, message: str, status_code: int = 200) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={"ok": False, "error": {"code": code, "message": message}},
    )


@app.get("/tools")
def get_tools() -> dict[str, Any]:
    """Return tool definitions and JSON schemas for the LLM caller."""
    return {"tools": TOOL_DEFINITIONS}


@app.post("/reset")
def reset_state() -> dict[str, Any]:
    """Restore original dataset state and clear actions_log.jsonl."""
    store.reset()
    return {"ok": True, "data": {"reset": True}}


@app.post("/tools/{tool_name}")
async def call_tool(tool_name: str, request: Request) -> JSONResponse:
    """Authenticate the caller, validate arguments, and invoke the named tool."""
    handler = TOOL_HANDLERS.get(tool_name)
    if handler is None:
        return _error_response(
            "not_found", f"Unknown tool '{tool_name}'.", status_code=404
        )

    try:
        body = await request.json()
    except (json.JSONDecodeError, ValueError):
        return _error_response("invalid_request", "Request body must be valid JSON.")

    if not isinstance(body, dict):
        return _error_response(
            "invalid_request", "Request body must be a JSON object."
        )

    args = body.get("args", {})
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return _error_response("invalid_request", "'args' must be a JSON object.")

    try:
        caller = authenticate_caller(body.get("caller_id"), body.get("role"), store)
        data = handler(caller, args, store)
    except ToolError as exc:
        return _error_response(exc.code, exc.message)

    return JSONResponse(status_code=200, content={"ok": True, "data": data})
