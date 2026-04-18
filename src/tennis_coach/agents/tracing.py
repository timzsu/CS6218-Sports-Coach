import json
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

from tennis_coach.paths import REPO_ROOT, TRACES_DIR


_TRACE_ENABLED = False
_TRACE_FILE: Path | None = None
_TRACE_LOCK = Lock()


def _default_trace_file() -> Path:
    TRACES_DIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    pid = os.getpid()
    return TRACES_DIR / f"agent_trace_{stamp}_{pid}.jsonl"


def configure_tracing(enabled: bool, trace_file: str | None = None) -> Path | None:
    global _TRACE_ENABLED, _TRACE_FILE
    _TRACE_ENABLED = bool(enabled)
    if not _TRACE_ENABLED:
        _TRACE_FILE = None
        return None

    if trace_file:
        path = Path(trace_file).expanduser()
        if not path.is_absolute():
            path = REPO_ROOT / path
        path.parent.mkdir(parents=True, exist_ok=True)
        _TRACE_FILE = path
    else:
        _TRACE_FILE = _default_trace_file()
    return _TRACE_FILE


def is_tracing_enabled() -> bool:
    return _TRACE_ENABLED and _TRACE_FILE is not None


def current_trace_file() -> str | None:
    if _TRACE_FILE is None:
        return None
    return str(_TRACE_FILE)


def _sanitize(value: Any, max_len: int = 8000) -> Any:
    try:
        rendered = json.dumps(value, ensure_ascii=False)
    except Exception:
        rendered = repr(value)
    if len(rendered) > max_len:
        rendered = rendered[:max_len] + "...<truncated>"
    try:
        return json.loads(rendered)
    except Exception:
        return rendered


def trace_event(
    event_type: str,
    name: str,
    *,
    input_data: Any = None,
    output_data: Any = None,
    ok: bool = True,
    error: str | None = None,
    duration_ms: int | None = None,
    metadata: dict[str, Any] | None = None,
) -> None:
    if not is_tracing_enabled() or _TRACE_FILE is None:
        return

    event = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "name": name,
        "ok": bool(ok),
    }
    if input_data is not None:
        event["input"] = _sanitize(input_data)
    if output_data is not None:
        event["output"] = _sanitize(output_data)
    if error is not None:
        event["error"] = str(error)
    if duration_ms is not None:
        event["duration_ms"] = int(duration_ms)
    if metadata:
        event["metadata"] = _sanitize(metadata)

    line = json.dumps(event, ensure_ascii=False)
    with _TRACE_LOCK:
        _TRACE_FILE.parent.mkdir(parents=True, exist_ok=True)
        with _TRACE_FILE.open("a", encoding="utf-8") as f:
            f.write(line + "\n")
