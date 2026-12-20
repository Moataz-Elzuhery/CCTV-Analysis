"""Real-time (streaming) CSV writers with immediate flush for 24/7 CCTV runs.

Rows are written and flushed as soon as they happen, so a power outage or
Ctrl+C never loses previously recorded counts.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterable

from src.schemas import ZoneCountEvent


class StreamingEventsWriter:
    """Streams `ZoneCountEvent` rows to `frame_index,zone,count,time_s`."""

    def __init__(self, path: Path, fps: float) -> None:
        self._path = path
        self._fps = fps
        self._file = None
        self._writer = None

    def __enter__(self) -> "StreamingEventsWriter":
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["frame_index", "zone", "count", "time_s"])
        self._file.flush()
        return self

    def write(self, events: Iterable[ZoneCountEvent]) -> None:
        if self._writer is None or self._file is None:
            return
        wrote = False
        for event in events:
            time_s = round(event.frame_index / self._fps, 2) if self._fps > 0 else 0.0
            self._writer.writerow([event.frame_index, event.zone, event.count, time_s])
            wrote = True
        if wrote:
            self._file.flush()

    def __exit__(self, *exc_info) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
            self._writer = None


class StreamingOccupancyWriter:
    """Streams per-second occupancy snapshots to `time_s,<zone1>,...,staff`."""

    def __init__(self, path: Path, zone_names: Iterable[str]) -> None:
        self._path = path
        self._zone_names = list(zone_names)
        self._file = None
        self._writer = None

    def __enter__(self) -> "StreamingOccupancyWriter":
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._file = self._path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._file)
        self._writer.writerow(["time_s", *self._zone_names, "staff"])
        self._file.flush()
        return self

    def write(self, time_s: float, counts: dict[str, int]) -> None:
        if self._writer is None or self._file is None:
            return
        row = [time_s, *(counts.get(name, 0) for name in self._zone_names), counts.get("staff", 0)]
        self._writer.writerow(row)
        self._file.flush()

    def __exit__(self, *exc_info) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
            self._writer = None
