"""Bounded-memory customer movement/dwell heatmap accumulator.

Stores counts on a fixed low-resolution float32 grid (`160x90` by default = ~57 KB RAM),
so it stays safe for 24/7 streams. Renders a smoothed color heatmap optionally blended
over a reference camera frame.
"""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from src.schemas import TrackedPerson


class HeatmapAccumulator:
    """Accumulates customer foot positions onto a fixed-size density grid."""

    def __init__(
        self,
        frame_width: int,
        frame_height: int,
        *,
        grid_width: int = 160,
        grid_height: int = 90,
    ) -> None:
        self._frame_w = max(1, frame_width)
        self._frame_h = max(1, frame_height)
        self._grid_w = max(8, grid_width)
        self._grid_h = max(8, grid_height)
        self._grid = np.zeros((self._grid_h, self._grid_w), dtype=np.float32)
        self.samples: int = 0

    def update(self, people: list[TrackedPerson]) -> None:
        for person in people:
            foot_x, foot_y = person.box.bottom_center
            grid_x = int(np.clip((foot_x / self._frame_w) * self._grid_w, 0, self._grid_w - 1))
            grid_y = int(np.clip((foot_y / self._frame_h) * self._grid_h, 0, self._grid_h - 1))
            self._grid[grid_y, grid_x] += 1.0
            self.samples += 1

    def render(
        self,
        background: np.ndarray | None = None,
        *,
        alpha: float = 0.55,
    ) -> np.ndarray:
        """Return a BGR heatmap image (blended over `background` when provided)."""
        output_width, output_height = (
            (background.shape[1], background.shape[0])
            if background is not None
            else (self._frame_w, self._frame_h)
        )
        if self._grid.max() <= 0:
            if background is not None:
                return background.copy()
            return np.zeros((output_height, output_width, 3), dtype=np.uint8)

        blurred_grid = cv2.GaussianBlur(self._grid, (0, 0), sigmaX=3.0, sigmaY=3.0)
        normalized_grid = cv2.normalize(blurred_grid, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        resized_heatmap = cv2.resize(
            normalized_grid, (output_width, output_height), interpolation=cv2.INTER_LINEAR
        )
        colored_heatmap = cv2.applyColorMap(resized_heatmap, cv2.COLORMAP_JET)

        if background is None:
            return colored_heatmap

        blend_mask = (resized_heatmap > 15).astype(np.float32)[:, :, None] * alpha
        blended = (
            background.astype(np.float32) * (1.0 - blend_mask)
            + colored_heatmap.astype(np.float32) * blend_mask
        )
        return np.clip(blended, 0, 255).astype(np.uint8)

    def save(self, output_path: Path, background: np.ndarray | None = None) -> Path:
        image = self.render(background)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        temp_path = output_path.with_name(f".{output_path.stem}.tmp{output_path.suffix}")
        written = cv2.imwrite(str(temp_path), image)
        if not written:
            if temp_path.exists():
                temp_path.unlink(missing_ok=True)
            raise OSError(f"Failed to write heatmap image to {output_path}")
        os.replace(temp_path, output_path)
        return output_path
