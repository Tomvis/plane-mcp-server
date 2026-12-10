"""LOG_PAYLOADS=false keeps tool arguments and Plane content out of log lines."""

import json
import logging
import os
import subprocess
import sys

import pydantic

from plane_mcp.log_redaction import REDACTED, redacted_error, redacted_message

SECRET = "private note about lunch"


class Item(pydantic.BaseModel):
    parent: str


def _validation_error() -> pydantic.ValidationError:
    try:
        Item(parent={"id": "x", "name": SECRET})
    except pydantic.ValidationError as exc:
        return exc
    raise AssertionError("expected a ValidationError")


def _record(msg: str, *args) -> logging.LogRecord:
    return logging.LogRecord("fastmcp.x", logging.WARNING, __file__, 1, msg, args, None)


def test_pydantic_error_text_loses_input_value():
    out = redacted_error(_validation_error())
    assert SECRET not in out
    assert f"input_value={REDACTED}, input_type=dict" in out
    assert "parent" in out


def test_invalid_arguments_warning_drops_input():
    errors = _validation_error().errors(include_url=False)
    out = redacted_message(_record("Invalid arguments for tool %r: %s", "workitem", errors))
    assert SECRET not in out
    assert "'workitem'" in out and "'parent'" in out and "string_type" in out


def test_invalid_pql_warning_hides_pql_and_echo():
    rec = _record("%s %s: invalid PQL %r -> %s", "workitem", "list", f'name ~ "{SECRET}"', {"error": SECRET})
    out = redacted_message(rec)
    assert SECRET not in out
    assert out.startswith("workitem list: invalid PQL")


def test_middleware_json_error_is_scrubbed():
    msg = json.dumps({"event": "request_error", "tool": "workitem", "error": str(_validation_error())})
    out = redacted_message(_record(msg))
    assert SECRET not in out
    assert json.loads(out)["tool"] == "workitem"


def test_plain_messages_unchanged():
    rec = _record("Plane MCP: %s sent %s as string(s); decoded before validation", "workitem", "labels")
    assert redacted_message(rec) == "Plane MCP: workitem sent labels as string(s); decoded before validation"


def _format_in_subprocess(log_payloads: str) -> dict:
    # __main__ reconfigures the fastmcp logger at import, so keep it out of this process.
    code = f"""
import json, logging, sys
from plane_mcp.__main__ import JSONFormatter
try:
    raise ValueError("bad input_value={{'name': {SECRET!r}}}, input_type=dict")
except ValueError:
    exc = sys.exc_info()
rec = logging.LogRecord("fastmcp.x", logging.ERROR, "f", 1, "Invalid arguments for tool %r: %s",
                        ("workitem", [{{"loc": ("parent",), "input": {SECRET!r}}}]), exc)
print(JSONFormatter().format(rec))
"""
    env = {**os.environ, "LOG_PAYLOADS": log_payloads}
    out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_formatter_redacts_when_payloads_off():
    entry = _format_in_subprocess("false")
    assert SECRET not in json.dumps(entry)
    assert entry["error_type"] == "ValueError"


def test_formatter_unchanged_when_payloads_on():
    entry = _format_in_subprocess("true")
    assert SECRET in entry["message"] and SECRET in entry["error"]
