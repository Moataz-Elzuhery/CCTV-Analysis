"""Multi-branch and multi-camera fleet manifest loader.

Defines a single JSON file listing every branch and camera so operators can launch
all cameras across branches (via `python -m src.multi_camera`) and ingest all
CSV streams (via `python -m src.backend.ingest --fleet ...`) from one source of truth.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

from src.config import PROJECT_ROOT

_CREDENTIALS_PATTERN = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://)([^/@\s]+)@")


def _resolve_optional_path(raw_value: object, *, field_name: str) -> Path | None:
    if raw_value is None:
        return None
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ValueError(f"Expected non-empty string path for '{field_name}'")
    candidate = Path(raw_value.strip())
    return candidate if candidate.is_absolute() else PROJECT_ROOT / candidate


def _resolve_source_value(raw_source: str) -> str:
    """Keep stream URLs (`rtsp://`, `http://`) as-is; resolve local file paths relative to root."""
    if "://" in raw_source:
        return raw_source
    candidate = Path(raw_source)
    return str(candidate if candidate.is_absolute() else PROJECT_ROOT / candidate)


def redact_source(source: str) -> str:
    """Mask embedded credentials in stream URLs (e.g. `rtsp://user:pass@ip` -> `rtsp://***@ip`)."""
    return _CREDENTIALS_PATTERN.sub(r"\1***@", source)


@dataclass(frozen=True)
class CameraSpec:
    """Configuration for a single camera belonging to a specific branch."""

    branch: str
    name: str
    config_path: Path | None
    source: str | None
    source_env: str | None
    output_dir: Path
    enabled: bool = True
    process_fps: float | None = None
    model_path: Path | None = None
    ppe_model_path: Path | None = None
    staff_classifier_path: Path | None = None

    @property
    def identifier(self) -> str:
        """Unique `branch/camera` identifier used in logs and duplicate checks."""
        return f"{self.branch}/{self.name}"

    @property
    def output_video_path(self) -> Path:
        return self.output_dir / f"{self.name}.mp4"

    @property
    def occupancy_csv_path(self) -> Path:
        return self.output_dir / f"{self.name}.occupancy.csv"

    def resolve_source(self, environ: Mapping[str, str] | None = None) -> str:
        """Resolve the camera's stream URL or local video path.

        Priority: environment variable named by `source_env` -> literal `source` fallback.
        """
        env = os.environ if environ is None else environ
        if self.source_env:
            env_value = env.get(self.source_env, "").strip()
            if env_value:
                return _resolve_source_value(env_value)
        if self.source and self.source.strip():
            return _resolve_source_value(self.source.strip())
        env_hint = f" (or set env var {self.source_env})" if self.source_env else ""
        raise ValueError(f"Camera '{self.identifier}' has no video source configured{env_hint}")


def _validate_name(raw_value: object, *, label: str) -> str:
    if not isinstance(raw_value, str) or not raw_value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return raw_value.strip()


def load_fleet_config(
    fleet_path: Path,
    *,
    branch_filter: str | None = None,
    include_disabled: bool = False,
    output_root: Path | None = None,
) -> list[CameraSpec]:
    """Load and validate a multi-branch fleet JSON manifest into `CameraSpec` objects."""
    if not fleet_path.is_file():
        raise FileNotFoundError(f"Fleet config not found: {fleet_path}")

    raw_manifest = json.loads(fleet_path.read_text(encoding="utf-8"))
    if not isinstance(raw_manifest, dict):
        raise ValueError(f"Fleet config must be a JSON object: {fleet_path}")

    branches_raw = raw_manifest.get("branches")
    if not isinstance(branches_raw, list) or not branches_raw:
        raise ValueError("Fleet config 'branches' must be a non-empty list")

    default_output_root = (
        output_root
        if output_root is not None
        else (
            _resolve_optional_path(raw_manifest.get("output_root"), field_name="output_root")
            or (PROJECT_ROOT / "data" / "output" / "fleet")
        )
    )

    specs: list[CameraSpec] = []
    seen_identifiers: set[str] = set()
    normalized_filter = branch_filter.strip() if branch_filter else None

    for branch_entry in branches_raw:
        if not isinstance(branch_entry, dict):
            raise ValueError("Each entry in 'branches' must be a JSON object")
        branch_name = _validate_name(branch_entry.get("branch"), label="branches[].branch")
        cameras_raw = branch_entry.get("cameras")
        if not isinstance(cameras_raw, list):
            raise ValueError(f"Branch '{branch_name}' must define a 'cameras' list")

        for camera_entry in cameras_raw:
            if not isinstance(camera_entry, dict):
                raise ValueError(f"Each camera entry in branch '{branch_name}' must be a JSON object")

            camera_name = _validate_name(camera_entry.get("name"), label=f"{branch_name}.cameras[].name")
            identifier = f"{branch_name}/{camera_name}"
            if identifier in seen_identifiers:
                raise ValueError(f"Duplicate camera identifier in fleet config: '{identifier}'")
            seen_identifiers.add(identifier)

            enabled = bool(camera_entry.get("enabled", True))
            if not include_disabled and not enabled:
                continue
            if normalized_filter and branch_name != normalized_filter:
                continue

            raw_source = camera_entry.get("source")
            if raw_source is not None and not isinstance(raw_source, str):
                raise ValueError(f"Camera '{identifier}' field 'source' must be a string or null")
            raw_source_env = camera_entry.get("source_env")
            if raw_source_env is not None and not isinstance(raw_source_env, str):
                raise ValueError(f"Camera '{identifier}' field 'source_env' must be a string or null")

            explicit_output_dir = _resolve_optional_path(
                camera_entry.get("output_dir"),
                field_name=f"{identifier}.output_dir",
            )
            camera_output_dir = (
                explicit_output_dir
                if explicit_output_dir is not None
                else (default_output_root / branch_name / camera_name)
            )

            raw_fps = camera_entry.get("process_fps")
            process_fps = float(raw_fps) if raw_fps is not None else None

            specs.append(
                CameraSpec(
                    branch=branch_name,
                    name=camera_name,
                    config_path=_resolve_optional_path(
                        camera_entry.get("config"),
                        field_name=f"{identifier}.config",
                    ),
                    source=raw_source.strip() if isinstance(raw_source, str) and raw_source.strip() else None,
                    source_env=(
                        raw_source_env.strip()
                        if isinstance(raw_source_env, str) and raw_source_env.strip()
                        else None
                    ),
                    output_dir=camera_output_dir,
                    enabled=enabled,
                    process_fps=process_fps,
                    model_path=_resolve_optional_path(
                        camera_entry.get("model_path"),
                        field_name=f"{identifier}.model_path",
                    ),
                    ppe_model_path=_resolve_optional_path(
                        camera_entry.get("ppe_model_path"),
                        field_name=f"{identifier}.ppe_model_path",
                    ),
                    staff_classifier_path=_resolve_optional_path(
                        camera_entry.get("staff_classifier_path"),
                        field_name=f"{identifier}.staff_classifier_path",
                    ),
                )
            )

    return specs
