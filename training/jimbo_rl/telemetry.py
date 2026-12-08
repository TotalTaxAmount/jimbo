"""Small thread-safe JSONL event log for the local training dashboard.

The online trainer writes one structured event per line to
``<output_dir>/events.jsonl``. Events are deliberately additive: consumers
should ignore unknown keys, and producers can attach new fields without a
schema bump. The common envelope is::

    {"schema": "jimbo.dashboard.event",
     "version": 1,
     "ts": 1760000000.123,
     "run_id": "online_q_example",
     "source": "online_q",
     "event": "decision",
     ...}

``EventWriter`` only writes public telemetry: legal action keys and public
observation fields. It never sees or records hidden card/Joker identities.

Only the standard library is required, so the dashboard can read event files
without importing PyTorch or the trainer.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path
from typing import Any, Mapping

SCHEMA = "jimbo.dashboard.event"
VERSION = 1
DEFAULT_SOURCE = "online_q"
EVENTS_FILENAME = "events.jsonl"


class EventWriter:
    """Append dashboard events to one JSONL file, safe across threads.

    The writer owns a single file handle and serialises every append with a
    lock. Each line is flushed immediately so a running dashboard sees events
    without waiting for a buffer to fill. ``append=False`` truncates the file
    when the writer is created (fresh runs); ``append=True`` keeps existing
    events (resumes).

    Event dictionaries are copied and never mutated. The envelope fields
    ``schema``, ``version``, ``ts``, ``run_id`` and ``source`` always win over
    caller-provided values so the file stays self-describing.
    """

    def __init__(
        self,
        path: str | Path,
        *,
        run_id: str | None = None,
        source: str = DEFAULT_SOURCE,
        append: bool = True,
        clock: Any = time.time,
    ) -> None:
        if not isinstance(source, str) or not source:
            raise ValueError("event source must be a non-empty string")
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        resolved_run_id = run_id if run_id is not None else self.path.parent.name
        if not isinstance(resolved_run_id, str) or not resolved_run_id:
            raise ValueError("event run_id must be a non-empty string")
        self.run_id = resolved_run_id
        self.source = source
        self._clock = clock
        self._lock = threading.Lock()
        self._closed = False
        self._handle = self.path.open(
            "a" if append else "w", encoding="utf-8", newline="\n"
        )

    @classmethod
    def for_run_dir(
        cls,
        output_dir: str | Path,
        *,
        run_id: str | None = None,
        source: str = DEFAULT_SOURCE,
        append: bool = True,
    ) -> "EventWriter":
        """Create a writer at ``<output_dir>/events.jsonl``."""

        directory = Path(output_dir).expanduser()
        return cls(
            directory / EVENTS_FILENAME,
            run_id=run_id,
            source=source,
            append=append,
        )

    @property
    def closed(self) -> bool:
        return self._closed

    def emit(
        self,
        event: str | Mapping[str, Any],
        **fields: Any,
    ) -> dict[str, Any]:
        """Append one event and return the fully enveloped payload.

        ``event`` may be an event-name string with keyword fields, or a mapping
        containing an ``event`` key. The mapping form is the primary API; the
        string form is a small convenience for one-off events.
        """

        if isinstance(event, Mapping):
            payload = dict(event)
        else:
            payload = {"event": event, **fields}
        name = payload.get("event")
        if not isinstance(name, str) or not name:
            raise ValueError("event payload needs a non-empty 'event' string")

        payload["schema"] = SCHEMA
        payload["version"] = VERSION
        payload["ts"] = float(self._clock())
        payload["run_id"] = self.run_id
        payload["source"] = self.source

        line = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        with self._lock:
            if self._closed:
                raise ValueError("event writer is closed")
            self._handle.write(line + "\n")
            self._handle.flush()
        return payload

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._handle.close()

    def __enter__(self) -> "EventWriter":
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


__all__ = [
    "DEFAULT_SOURCE",
    "EVENTS_FILENAME",
    "EventWriter",
    "SCHEMA",
    "VERSION",
]
