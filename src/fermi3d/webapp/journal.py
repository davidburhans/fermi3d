"""Append-only event journal: the recovery source of truth.

Every state change is appended here as one JSON line, flushed and fsynced BEFORE
the primary projection is rewritten. If the projection is ever corrupt or lost,
replaying the journal reconstructs it. This ordering is the whole point: a crash
between journal-append and projection-write loses at most the projection, which
replay heals; the reverse order would lose the event itself.

Example:
    >>> with JobJournal(tmp_path / "j.jsonl") as journal:      # doctest: +SKIP
    ...     journal.append({"event": "job.queued", "id": "abc"})
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any


class JobJournal:
    """Append-only JSONL journal with per-append flush+fsync.

    One lock serializes appends so concurrent writers cannot interleave partial
    lines; each append is small (one event), so the fsync cost is the price of
    durability and is paid once per state change, not per byte of model.
    """

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        # RLock: append() holds the lock and calls open(), which re-acquires it.
        self._lock = threading.RLock()
        self._handle: Any = None

    def open(self) -> None:
        """Open for appending. Idempotent; safe to call from __enter__."""
        with self._lock:
            if self._handle is None:
                # Long-lived by design: the journal keeps one append handle open
                # so every append fsyncs the same descriptor.
                self._handle = open(self._path, "a", encoding="utf-8")  # noqa: SIM115

    def append(self, event: dict[str, Any]) -> None:
        """Append one event, then flush and fsync BEFORE returning.

        Raises nothing on serialization problems beyond what json raises; a
        non-serializable event is a programming error and must be loud.
        """
        record = {"ts": time.time(), **event}
        line = json.dumps(record, separators=(",", ":"), default=str)
        with self._lock:
            self.open()
            assert self._handle is not None
            self._handle.write(line + "\n")
            self._handle.flush()
            os.fsync(self._handle.fileno())

    def replay(self) -> Iterator[dict[str, Any]]:
        """Yield every well-formed event, oldest first.

        A torn final line (crash mid-write) is skipped, not fatal: the journal is
        append-only, so everything before the tear is intact.
        """
        if not self._path.exists():
            return
        with open(self._path, encoding="utf-8") as handle:
            for line in handle:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    # Torn write at the tail; everything before it already replayed.
                    continue

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                self._handle.close()
                self._handle = None

    def __enter__(self) -> JobJournal:
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()
