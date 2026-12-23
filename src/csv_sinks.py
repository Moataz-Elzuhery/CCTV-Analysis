"""Real-time (streaming) CSV writers with immediate flush for 24/7 CCTV runs.

Rows are written and flushed as soon as they happen, so a power outage or
Ctrl+C never loses previously recorded counts.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path
from typing import Iterable, TextIO

from src.schemas import CountEvent, DwellRecord, OperationalIssue, ZoneCountEvent


def now_iso() -> str:
    """Current local wall-clock time as an ISO-8601 string with timezone offset."""
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def _open_csv(path: Path, header: list[str], append: bool) -> tuple[TextIO, csv.writer]:
    """Open a CSV in write or safe-append mode (validates existing header on append)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    exists_nonempty = append and path.exists() and path.stat().st_size > 0
    if exists_nonempty:
        with path.open("r", newline="", encoding="utf-8") as check_fh:
            existing_header = next(csv.reader(check_fh), [])
        if existing_header != header:
            raise ValueError(
                f"CSV header mismatch in {path}: existing={existing_header} != expected={header}. "
                "Use a new --output path or archive the old CSV before changing zones/line settings."
            )
    fh = path.open(mode, newline="", encoding="utf-8")
    writer = csv.writer(fh)
    if not exists_nonempty:
        writer.writerow(header)
        fh.flush()
    return fh, writer


class StreamingEventsWriter:
    """Streams `ZoneCountEvent` rows to `timestamp,frame_index,zone,count,time_s`."""

    HEADER = ["timestamp", "frame_index", "zone", "count", "time_s"]

    def __init__(self, path: Path, fps: float, *, append: bool = False) -> None:
        self._path = path
        self._fps = fps
        self._append = append
        self._file = None
        self._writer = None

    def __enter__(self) -> "StreamingEventsWriter":
        self._file, self._writer = _open_csv(self._path, self.HEADER, self._append)
        return self

    def write(
        self,
        events: Iterable[ZoneCountEvent],
        *,
        time_s: float | None = None,
        timestamp: str | None = None,
    ) -> None:
        if self._writer is None or self._file is None:
            return
        wrote = False
        for event in events:
            ts = event.timestamp or timestamp or now_iso()
            if time_s is not None:
                t_s = round(time_s, 2)
            elif self._fps > 0:
                t_s = round(event.frame_index / self._fps, 2)
            else:
                t_s = 0.0
            self._writer.writerow([ts, event.frame_index, event.zone, event.count, t_s])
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
    """Streams per-second occupancy snapshots to `timestamp,time_s,<zone1>,...,staff`
    (plus `,entries,exits` when an entry counting line is active)."""

    def __init__(
        self,
        path: Path,
        zone_names: Iterable[str],
        *,
        include_line_counts: bool = False,
        append: bool = False,
    ) -> None:
        self._path = path
        self._zone_names = list(zone_names)
        self._include_line_counts = include_line_counts
        self._append = append
        self._file = None
        self._writer = None

    def __enter__(self) -> "StreamingOccupancyWriter":
        header = ["timestamp", "time_s", *self._zone_names, "staff"]
        if self._include_line_counts:
            header.extend(["entries", "exits"])
        self._file, self._writer = _open_csv(self._path, header, self._append)
        return self

    def write(
        self,
        time_s: float,
        counts: dict[str, int],
        timestamp: str | None = None,
    ) -> None:
        if self._writer is None or self._file is None:
            return
        ts = timestamp or now_iso()
        row = [
            ts,
            time_s,
            *(counts.get(name, 0) for name in self._zone_names),
            counts.get("staff", 0),
        ]
        if self._include_line_counts:
            row.extend([counts.get("entries", 0), counts.get("exits", 0)])
        self._writer.writerow(row)
        self._file.flush()

    def __exit__(self, *exc_info) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
            self._writer = None


class StreamingLineEventsWriter:
    """Streams `CountEvent` crossings to `timestamp,frame_index,track_id,direction,time_s`."""

    HEADER = ["timestamp", "frame_index", "track_id", "direction", "time_s"]

    def __init__(self, path: Path, fps: float, *, append: bool = False) -> None:
        self._path = path
        self._fps = fps
        self._append = append
        self._file = None
        self._writer = None

    def __enter__(self) -> "StreamingLineEventsWriter":
        self._file, self._writer = _open_csv(self._path, self.HEADER, self._append)
        return self

    def write(
        self,
        events: Iterable[CountEvent],
        *,
        time_s: float | None = None,
        timestamp: str | None = None,
    ) -> None:
        if self._writer is None or self._file is None:
            return
        wrote = False
        for event in events:
            ts = event.timestamp or timestamp or now_iso()
            if time_s is not None:
                t_s = round(time_s, 2)
            elif self._fps > 0:
                t_s = round(event.frame_index / self._fps, 2)
            else:
                t_s = 0.0
            self._writer.writerow(
                [ts, event.frame_index, event.track_id, event.direction.value, t_s]
            )
            wrote = True
        if wrote:
            self._file.flush()

    def __exit__(self, *exc_info) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
            self._writer = None


class StreamingDwellWriter:
    """Streams completed `DwellRecord` visits to CSV with immediate flush."""

    HEADER = ["zone", "track_id", "entered_at", "exited_at", "enter_time_s", "exit_time_s", "duration_s"]

    def __init__(self, path: Path, *, append: bool = False) -> None:
        self._path = path
        self._append = append
        self._file = None
        self._writer = None

    def __enter__(self) -> "StreamingDwellWriter":
        self._file, self._writer = _open_csv(self._path, self.HEADER, self._append)
        return self

    def write(self, records: Iterable[DwellRecord]) -> None:
        if self._writer is None or self._file is None:
            return
        wrote = False
        for rec in records:
            self._writer.writerow([
                rec.zone,
                rec.track_id,
                rec.entered_at,
                rec.exited_at,
                rec.enter_time_s,
                rec.exit_time_s,
                rec.duration_s,
            ])
            wrote = True
        if wrote:
            self._file.flush()

    def __exit__(self, *exc_info) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
            self._writer = None


class StreamingIssuesWriter:
    """Streams `OperationalIssue` rows to CSV with immediate flush and header validation."""

    HEADER = ["issue_type", "department", "severity", "started_at", "ended_at", "duration_s", "details"]

    def __init__(self, path: Path, *, append: bool = False) -> None:
        self._path = path
        self._append = append
        self._file = None
        self._writer = None

    def __enter__(self) -> "StreamingIssuesWriter":
        self._file, self._writer = _open_csv(self._path, self.HEADER, self._append)
        return self

    def write(self, issues: Iterable[OperationalIssue]) -> None:
        if self._writer is None or self._file is None:
            return
        wrote = False
        for issue in issues:
            self._writer.writerow([
                issue.issue_type,
                issue.department,
                issue.severity,
                issue.started_at,
                issue.ended_at,
                issue.duration_s,
                issue.details,
            ])
            wrote = True
        if wrote:
            self._file.flush()

    def __exit__(self, *exc_info) -> None:
        if self._file is not None:
            self._file.flush()
            self._file.close()
            self._file = None
            self._writer = None
