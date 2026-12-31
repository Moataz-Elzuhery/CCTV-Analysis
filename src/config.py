"""Central place for every tunable value. Change settings here, not in the logic.

Where a value comes from (highest priority first):
    1. command-line flag            (see main.py)
    2. environment / `.env` file    (see `.env.example`)
    3. the defaults below
"""

from __future__ import annotations

import json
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
        (0.00, 0.41),
        (0.12, 0.41),
        (0.17, 0.45),
        (0.17, 0.65),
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
    # Optional operating hours (open_hour, close_hour) in 0..23; supports overnight e.g. (9, 2).
    # When set, cashier-absence alerts are suppressed outside business hours.
    business_hours: tuple[int, int] | None = None
    # Periodic heatmap save interval in seconds for 24/7 runs (0 = only save on exit).
    heatmap_save_interval_s: float = 300.0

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
    staff_cls_threshold: float = 0.65
    # Frames a person must stand inside a staff zone before becoming sticky staff.
    staff_zone_confirm_frames: int = 12
    # Optional trained PPE detection model (gloves, mask, hair_cover). When set,
    # violations are emitted to *.issues.csv under department="food_safety".
    ppe_model_path: Path | None = None
    ppe_confidence: float = 0.35
    # Seconds an item must remain unseen/missing before confirming a violation.
    ppe_violation_after_s: float = 10.0
    # Occlusion grace: once an item is seen on a staff member, ignore temporary
    # disappearance (turning away / counter occlusion) for this many seconds.
    ppe_seen_grace_s: float = 20.0

    # Optional per-camera JSON config (see configs/cameras/cam04.json).
    branch_name: str = "default"
    camera_name: str = "cam04"
    camera_config: Path | None = None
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
        settings = replace(cls(), **overrides)
        if settings.camera_config is not None:
            settings = settings.with_camera_config(settings.camera_config)
        return settings

    def with_camera_config(self, config_path: Path) -> "Settings":
        """Load per-camera identity and polygons (`branch`, `name`, `zones`, `staff_zones`, `queue_zone`, `entry_line`)."""
        data = load_camera_config(config_path)
        updates: dict[str, object] = {"camera_config": config_path}
        if "branch_name" in data:
            updates["branch_name"] = data["branch_name"]
        if "camera_name" in data:
            updates["camera_name"] = data["camera_name"]
        if "zones" in data:
            updates["zones"] = data["zones"]
        if "staff_zones" in data:
            updates["staff_zones"] = data["staff_zones"]
        if "queue_zone" in data:
            updates["queue_zone"] = data["queue_zone"]
        if "entry_line" in data:
            updates["entry_line"] = data["entry_line"]
        if "business_hours" in data:
            updates["business_hours"] = data["business_hours"]
        return replace(self, **updates)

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


def _as_business_hours(value: str) -> tuple[int, int]:
    """Parse `HH-HH` or `HH:MM-HH:MM` into `(open_hour, close_hour)` in 0..23."""
    parts = [p.strip() for p in value.split("-")]
    if len(parts) != 2 or not parts[0] or not parts[1]:
        raise ValueError("Expected format HH-HH or HH:MM-HH:MM (e.g. 9-2 or 09:00-23:00)")
    hours: list[int] = []
    for part in parts:
        hour_str = part.split(":", 1)[0].strip()
        hour = int(hour_str)
        if not 0 <= hour <= 23:
            raise ValueError(f"Hour must be between 0 and 23; got {hour}")
        hours.append(hour)
    return hours[0], hours[1]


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


def _to_polygon(raw_points: object, label: str) -> tuple[Point, ...]:
    if not isinstance(raw_points, list) or len(raw_points) < 3:
        raise ValueError(f"{label} must be a list of at least 3 [x, y] points")
    points: list[Point] = []
    for pt in raw_points:
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            raise ValueError(f"Invalid point {pt!r} in {label}; expected [x, y]")
        points.append((float(pt[0]), float(pt[1])))
    return tuple(points)


def load_camera_config(config_path: Path) -> dict[str, object]:
    """Read a per-camera JSON config file and validate its polygons/entry line."""
    if not config_path.is_file():
        raise FileNotFoundError(f"Camera config not found: {config_path}")
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Camera config must be a JSON object: {config_path}")

    parsed: dict[str, object] = {}
    if isinstance(raw.get("branch"), str) and raw["branch"].strip():
        parsed["branch_name"] = raw["branch"].strip()
    if isinstance(raw.get("name"), str) and raw["name"].strip():
        parsed["camera_name"] = raw["name"].strip()
    if raw.get("zones") is not None:
        if not isinstance(raw["zones"], dict) or not raw["zones"]:
            raise ValueError("Camera config 'zones' must be a non-empty object")
        parsed["zones"] = {
            name: _to_polygon(pts, f"zones.{name}") for name, pts in raw["zones"].items()
        }
    if raw.get("staff_zones") is not None:
        if not isinstance(raw["staff_zones"], dict):
            raise ValueError("Camera config 'staff_zones' must be an object")
        parsed["staff_zones"] = {
            name: _to_polygon(pts, f"staff_zones.{name}")
            for name, pts in raw["staff_zones"].items()
        }
    if "queue_zone" in raw and raw["queue_zone"] is not None:
        parsed["queue_zone"] = _to_polygon(raw["queue_zone"], "queue_zone")
    if "entry_line" in raw and raw["entry_line"] is not None:
        line = raw["entry_line"]
        if not isinstance(line, list) or len(line) != 2:
            raise ValueError("Camera config 'entry_line' must be [[x1, y1], [x2, y2]]")
        p1 = (float(line[0][0]), float(line[0][1]))
        p2 = (float(line[1][0]), float(line[1][1]))
        if p1 == p2:
            raise ValueError("Camera config 'entry_line' endpoints must be distinct")
        parsed["entry_line"] = (p1, p2)
    if "business_hours" in raw and raw["business_hours"] is not None:
        raw_hours = raw["business_hours"]
        if isinstance(raw_hours, str):
            parsed["business_hours"] = _as_business_hours(raw_hours)
        elif isinstance(raw_hours, list) and len(raw_hours) == 2:
            open_hour, close_hour = raw_hours
            valid_open = isinstance(open_hour, int) and not isinstance(open_hour, bool) and 0 <= open_hour <= 23
            valid_close = isinstance(close_hour, int) and not isinstance(close_hour, bool) and 0 <= close_hour <= 23
            if not (valid_open and valid_close):
                raise ValueError("Camera config 'business_hours' hours must be integers in 0..23")
            parsed["business_hours"] = (open_hour, close_hour)
        else:
            raise ValueError("Camera config 'business_hours' must be [open_hour, close_hour] or 'HH-HH'")
    return parsed


# environment variable -> (Settings field, converter)
_ENV_VARIABLES: dict[str, tuple[str, Callable[[str], object]]] = {
    "BRANCH_NAME": ("branch_name", str),
    "CAMERA_NAME": ("camera_name", str),
    "CAMERA_CONFIG": ("camera_config", _as_path),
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
    "STAFF_CLS_THRESHOLD": ("staff_cls_threshold", float),
    "STAFF_ZONE_CONFIRM_FRAMES": ("staff_zone_confirm_frames", int),
    "PPE_MODEL_PATH": ("ppe_model_path", _as_path),
    "PPE_CONFIDENCE": ("ppe_confidence", float),
    "PPE_VIOLATION_AFTER_S": ("ppe_violation_after_s", float),
    "PPE_SEEN_GRACE_S": ("ppe_seen_grace_s", float),
    "LOG_DIR": ("log_dir", _as_path),
    "RECONNECT_DELAY_S": ("reconnect_delay_s", float),
    "MAX_RECONNECT_ATTEMPTS": ("max_reconnect_attempts", int),
    "STALL_TIMEOUT_S": ("stall_timeout_s", float),
    "BUSINESS_HOURS": ("business_hours", _as_business_hours),
    "HEATMAP_SAVE_INTERVAL_S": ("heatmap_save_interval_s", float),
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
