"""Keep tool arguments and Plane content out of log lines when LOG_PAYLOADS=false.

LOG_PAYLOADS=false drops the request payload from the structured-logging middleware, but
arguments and returned content still reach the log through error paths:

- pydantic's error text embeds offending values (`input_value=..., input_type=...`);
- fastmcp's "Invalid arguments for tool" warning logs `errors()` dicts carrying `input`;
- the invalid-PQL warning logs the PQL and Plane's echo of it.

`redacted_message` and `redacted_error` rewrite those spots and leave everything else
(tool, action, error type, field locations) intact.
"""

from __future__ import annotations

import logging
import re
from typing import Any

REDACTED = "<redacted>"

# pydantic truncates long values with "...", so the value never spans ", input_type=".
_INPUT_VALUE = re.compile(r"input_value=.*?, input_type=", re.DOTALL)
# errors() keys that carry caller- or Plane-supplied values.
_VALUE_KEYS = ("input", "ctx")
# Templates whose positional args hold values, by message format -> arg indexes.
_VALUE_ARGS = {"%s %s: invalid PQL %r -> %s": (2, 3)}


def scrub_text(text: str) -> str:
    """Replace pydantic's embedded input values."""
    return _INPUT_VALUE.sub(f"input_value={REDACTED}, input_type=", text)


def _scrub_arg(arg: Any) -> Any:
    if isinstance(arg, list | tuple) and arg and all(isinstance(e, dict) for e in arg):
        return [{k: v for k, v in e.items() if k not in _VALUE_KEYS} for e in arg]
    if isinstance(arg, str):
        return scrub_text(arg)
    return arg


def redacted_message(record: logging.LogRecord) -> str:
    """The record's message with argument and content values removed."""
    args = record.args
    if isinstance(args, tuple) and args:
        hidden = _VALUE_ARGS.get(record.msg, ()) if isinstance(record.msg, str) else ()
        args = tuple(REDACTED if i in hidden else _scrub_arg(a) for i, a in enumerate(args))
        try:
            return scrub_text(str(record.msg) % args)
        except (TypeError, ValueError):
            pass
    return scrub_text(record.getMessage())


def redacted_error(error: BaseException) -> str:
    return scrub_text(str(error))
