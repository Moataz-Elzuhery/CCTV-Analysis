"""Bounded-memory customer movement/dwell heatmap accumulator.

Stores counts on a fixed low-resolution float32 grid (`160x90` by default = ~57 KB RAM),
so it stays safe for 24/7 streams. Renders a smoothed color heatmap optionally blended
over a reference camera frame.
"""

from __future__ import annotations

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
            fx, fy = person.box.bottom_center
            gx = int(np.clip((fx / self._frame_w) * self._grid_w, 0, self._grid_w - 1))
            gy = int(np.clip((fy / self._frame_h) * self._grid_h, 0, self._grid_h - 1))
            self._grid[gy, gx] += 1.0
            self.samples += 1

    def render(
        self,
        background: np.ndarray | None = None,
        *,
        alpha: float = 0.55,
    ) -> np.ndarray:
        """Return a BGR heatmap image (blended over `background` when provided)."""
        out_w, out_h = (
            (background.shape[1], background.shape[0])
            if background is not None
            else (self._frame_w, self._frame_h)
        )
        if self._grid.max() <= 0:
            if background is not None:
                return background.copy()
            return np.zeros((out_h, out_w, 3), dtype=np.uint8)

        blurred = cv2.GaussianBlur(self._grid, (0, 0), sigmaX=3.0, sigmaY=3.0)
        norm = cv2.normalize(blurred, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        resized = cv2.resize(norm, (out_w, out_h), interpolation=cv2.INTER_LINEAR)
        colored = cv2.applyColorMap(resized, cv2.COLORMAP_JET)

        if background is None:
            return colored

        mask = (resized > 15).astype(np.float32)[:, :, None] * alpha
        blended = background.astype(np.float32) * (1.0 - mask) + colored.astype(np.float32) * mask
        return np.clip(blended, 0, 255).astype(np.uint8)

    def save(self, output_path: Path, background: np.ndarray | None = None) -> Path:
        image = self.render(background)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(output_path), image)
        return output_path
