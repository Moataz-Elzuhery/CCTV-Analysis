"""Central place for every tunable value. Change settings here, not in the logic.

Where a value comes from (highest priority first):
    1. command-line flag            (see main.py)
    2. environment / `.env` file    (see `.env.example`)
    3. the defaults below
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Mapping

from src.schemas import Point

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Per-track state older than this many frames is dropped, so memory stays
# bounded on 24/7 streams.
STALE_TRACK_FRAMES = 300

# Default customer walkway polygon (normalized 0-1 coordinates) tuned for Camera 04,
# excluding staff behind the left and right counters. Adjust per camera.
DEFAULT_CUSTOMER_ZONE: tuple[Point, ...] = (
       ((0.0135, 0.3759), (0.074, 0.1806), (0.3969, 0.0278), (0.5984, 0.0481), (0.9172, 0.1778), (0.7531, 0.9944), (0.05, 0.9833), (0.0125, 0.3778))
)

# Staff-only counter areas (normalized 0-1). Anyone standing inside these zones
# is marked as staff regardless of uniform color (e.g. cashiers in dark suits).
DEFAULT_STAFF_ZONES: dict[str, tuple[Point, ...]] = {
    "left_counter": (
        (0.00, 0.42),
        (0.19, 0.42),
        (0.19, 0.65),
        (0.00, 0.65),
    ),
    "right_counter": (
        (0.76, 0.20),
        (1.00, 0.20),
        (1.00, 1.00),
        (0.58, 1.00),
    ),
}


@dataclass(frozen=True)
class Settings:
    # Input / output. `video_source` may be a file path or an RTSP/HTTP URL.
    video_source: str = str(PROJECT_ROOT / "data" / "raw" / "test.mp4")
    output_path: Path = PROJECT_ROOT / "data" / "output" / "tracked_video.mp4"
    log_dir: Path = PROJECT_ROOT / "data" / "output" / "logs"

    # 24/7 live-stream resilience (only used when `video_source` is a stream URL)
    reconnect_delay_s: float = 3.0
    max_reconnect_attempts: int = 0  # 0 = infinite retries
    stall_timeout_s: float = 15.0  # reconnect if no frame arrives for this long (0 = disabled)

    # Model & tracker
    model_path: Path = PROJECT_ROOT / "models" / "yolo26n.pt"
    # Keep low enough (0.20) so BoT-SORT's second-stage recovery (`track_low_thresh: 0.1`)
    # can re-associate briefly occluded people instead of dropping them before tracking.
    confidence: float = 0.20
    iou: float = 0.5  # NMS overlap threshold (lower = fewer duplicate boxes on one person)
    image_size: int = 640
    device: str = "auto"  # "auto" | "cpu" | "0" (first GPU)
    tracker_config: str = str(PROJECT_ROOT / "configs" / "botsort_cctv.yaml")
    # Process at most this many frames/sec (0 = every frame). Use e.g. 6 on 24/7 CCTV.
    process_fps: float = 0.0
    save_video: bool = True
    # A track must live this long before it is trusted (filters flickering ghosts).
    min_track_seconds: float = 0.5
    # Upper-body white ratio above which a person is classified as white-uniform staff.
    # Set > 1.0 (e.g. 1.1) to disable staff filtering.
    staff_white_threshold: float = 0.40
    # Optional trained crop classifier (e.g. models/staff_cls.pt). When set, replaces
    # the color heuristic with batched neural classification + per-track voting.
    staff_classifier_path: Path | None = None

    # Named polygon zones (fractions of frame width/height so they work at any
    # resolution). People whose feet fall inside a zone are counted live.
    zones: dict[str, tuple[Point, ...]] = field(
        default_factory=lambda: {"customers": DEFAULT_CUSTOMER_ZONE}
    )
    staff_zones: dict[str, tuple[Point, ...]] = field(
        default_factory=lambda: dict(DEFAULT_STAFF_ZONES)
    )
    # Optional cashier queue polygon (normalized 0-1 coordinates). When set,
    # added as a `"queue"` zone for live queue length and waiting-time metrics.
    queue_zone: tuple[Point, ...] | None = None
    # Optional virtual entrance counting line ((x1, y1), (x2, y2)) in normalized 0-1
    # coordinates. When set, confirmed customers crossing it increment entries/exits.
    entry_line: tuple[Point, Point] | None = None

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> "Settings":
        """Defaults, overridden by any variable that is set (and not blank)."""
        environ = os.environ if environ is None else environ
        overrides = {}
        for variable, (field_name, parse) in _ENV_VARIABLES.items():
            raw = environ.get(variable, "").strip()
            if not raw:
                continue  # unset or blank -> keep the default
            try:
                overrides[field_name] = parse(raw)
            except ValueError as error:
                raise ValueError(f"Invalid value for {variable}: {raw!r}") from error
        return replace(cls(), **overrides)

    def min_track_frames(self, fps: float) -> int:
        return max(1, round(self.min_track_seconds * fps))

    def zones_in_pixels(self, width: int, height: int) -> dict[str, tuple[Point, ...]]:
        all_zones = dict(self.zones)
        if self.queue_zone is not None:
            all_zones["queue"] = self.queue_zone
        return {
            name: tuple((x * width, y * height) for x, y in polygon)
            for name, polygon in all_zones.items()
        }

    def staff_zones_in_pixels(self, width: int, height: int) -> dict[str, tuple[Point, ...]]:
        return {
            name: tuple((x * width, y * height) for x, y in polygon)
            for name, polygon in self.staff_zones.items()
        }

    def entry_line_in_pixels(self, width: int, height: int) -> tuple[Point, Point] | None:
        if self.entry_line is None:
            return None
        (x1, y1), (x2, y2) = self.entry_line
        return (x1 * width, y1 * height), (x2 * width, y2 * height)


def _as_path(value: str) -> Path:
    """Relative paths in `.env` are relative to the project root, not the cwd."""
    path = Path(value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def _as_video_source(value: str) -> str:
    """URLs (rtsp://, http://) are kept as-is; file paths are resolved."""
    return value if "://" in value else str(_as_path(value))


def _as_tracker_config(value: str) -> str:
    """Resolve local tracker YAML files relative to project root; keep Ultralytics presets as-is."""
    candidate = _as_path(value)
    return str(candidate) if candidate.is_file() else value


def _as_entry_line(value: str) -> tuple[Point, Point]:
    """Parse `x1,y1,x2,y2` (normalized 0-1 coordinates) into two line endpoints."""
    parts = [p.strip() for p in value.split(",")]
    if len(parts) != 4:
        raise ValueError("Expected 4 comma-separated floats: x1,y1,x2,y2")
    x1, y1, x2, y2 = (float(p) for p in parts)
    if (x1, y1) == (x2, y2):
        raise ValueError("Entry line endpoints must be two distinct points")
    return (x1, y1), (x2, y2)


def _as_polygon(value: str) -> tuple[Point, ...]:
    """Parse `x1,y1;x2,y2;x3,y3;...` (normalized 0-1 coordinates) into a polygon."""
    raw_points = [p.strip() for p in value.split(";") if p.strip()]
    if len(raw_points) < 3:
        raise ValueError("Expected at least 3 semicolon-separated x,y points")
    points: list[Point] = []
    for item in raw_points:
        coords = [c.strip() for c in item.split(",")]
        if len(coords) != 2:
            raise ValueError(f"Invalid point {item!r}; expected x,y")
        points.append((float(coords[0]), float(coords[1])))
    return tuple(points)


# environment variable -> (Settings field, converter)
_ENV_VARIABLES: dict[str, tuple[str, Callable[[str], object]]] = {
    "VIDEO_SOURCE": ("video_source", _as_video_source),
    "OUTPUT_PATH": ("output_path", _as_path),
    "MODEL_PATH": ("model_path", _as_path),
    "CONFIDENCE": ("confidence", float),
    "IOU": ("iou", float),
    "IMAGE_SIZE": ("image_size", int),
    "DEVICE": ("device", str),
    "TRACKER_CONFIG": ("tracker_config", _as_tracker_config),
    "PROCESS_FPS": ("process_fps", float),
    "MIN_TRACK_SECONDS": ("min_track_seconds", float),
    "STAFF_WHITE_THRESHOLD": ("staff_white_threshold", float),
    "STAFF_CLASSIFIER_PATH": ("staff_classifier_path", _as_path),
    "LOG_DIR": ("log_dir", _as_path),
    "RECONNECT_DELAY_S": ("reconnect_delay_s", float),
    "MAX_RECONNECT_ATTEMPTS": ("max_reconnect_attempts", int),
    "STALL_TIMEOUT_S": ("stall_timeout_s", float),
    "QUEUE_ZONE": ("queue_zone", _as_polygon),
    "ENTRY_LINE": ("entry_line", _as_entry_line),
}


def resolve_device(requested: str) -> str:
    """Turn "auto" into "0" when a CUDA GPU exists, otherwise "cpu"."""
    if requested != "auto":
        return requested
    try:
        import torch
    except ImportError:
        return "cpu"
    return "0" if torch.cuda.is_available() else "cpu"
