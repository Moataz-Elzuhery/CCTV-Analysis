"""Click points on a camera frame and print them as fractions (0-1) of the frame,
ready to paste into `src/config.py` (e.g. `counting_line`, or zone polygons later).

Examples (run from the project root):
    python -m tools.pick_points --video data/raw/test.mp4 --frame 300 --points 2
    python -m tools.pick_points --video snapshot.jpg

Keys:  left click = add point | u = undo | Enter = finish | Esc = cancel
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from dotenv import load_dotenv

from src.config import PROJECT_ROOT, Settings
from src.video_reader import mask_credentials

WINDOW_NAME = "Pick points (click, u=undo, Enter=done, Esc=cancel)"
MAX_DISPLAY_SIZE = (1280, 720)  # big frames are shrunk to fit small screens
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
KEY_ENTER, KEY_ESC = 13, 27
POINT_COLOR = (0, 0, 255)


def load_frame(source: str, frame_number: int = 0) -> np.ndarray:
    """Return an image file as-is, or frame `frame_number` of a video/stream."""
    if "://" not in source and not Path(source).is_file():
        raise FileNotFoundError(f"File not found: {mask_credentials(source)}")

    if Path(source).suffix.lower() in IMAGE_SUFFIXES:
        frame = cv2.imread(source)
        if frame is None:
            raise ValueError(f"Cannot read image: {mask_credentials(source)}")
        return frame

    capture = cv2.VideoCapture(source)
    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = capture.read()
    capture.release()
    if not success:
        raise ValueError(f"Cannot read frame {frame_number} from {mask_credentials(source)}")
    return frame


def to_fractions(points_px: list[tuple[int, int]], width: int, height: int) -> list[tuple[float, float]]:
    """Convert pixel coordinates `(x, y)` into resolution-independent fractions (0.0-1.0)."""
    return [(round(x / width, 4), round(y / height, 4)) for x, y in points_px]


class PointPicker:
    """Collects clicks. Works in original-frame pixels even when the preview is shrunk."""

    def __init__(self, frame: np.ndarray, max_points: int | None = None) -> None:
        self._frame = frame
        self._max_points = max_points
        self.height, self.width = frame.shape[:2]
        self.scale = min(1.0, MAX_DISPLAY_SIZE[0] / self.width, MAX_DISPLAY_SIZE[1] / self.height)
        self.points_px: list[tuple[int, int]] = []

    @property
    def is_full(self) -> bool:
        return self._max_points is not None and len(self.points_px) >= self._max_points

    def click(self, display_x: int, display_y: int) -> None:
        """Map a click on the shrunk preview window back to original frame pixel coordinates."""
        if not self.is_full:
            self.points_px.append((round(display_x / self.scale), round(display_y / self.scale)))

    def undo(self) -> None:
        if self.points_px:
            self.points_px.pop()

    def render(self) -> np.ndarray:
        """Return a preview-sized copy of the frame with picked points and connecting lines."""
        size = (round(self.width * self.scale), round(self.height * self.scale))
        image = cv2.resize(self._frame, size)
        shown = [(round(x * self.scale), round(y * self.scale)) for x, y in self.points_px]
        for start, end in zip(shown, shown[1:]):
            cv2.line(image, start, end, POINT_COLOR, 2)
        for point in shown:
            cv2.circle(image, point, 5, POINT_COLOR, -1)
        return image


def pick_points(frame: np.ndarray, max_points: int | None) -> list[tuple[float, float]] | None:
    """Open the window; returns fractions, or None if cancelled."""
    picker = PointPicker(frame, max_points)

    def on_mouse(event, x, y, flags, param) -> None:
        if event == cv2.EVENT_LBUTTONDOWN:
            picker.click(x, y)

    cv2.namedWindow(WINDOW_NAME)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    try:
        while True:
            cv2.imshow(WINDOW_NAME, picker.render())
            key = cv2.waitKey(30) & 0xFF
            if key == KEY_ESC:
                return None
            if key == ord("u"):
                picker.undo()
            if (key == KEY_ENTER or picker.is_full) and picker.points_px:
                cv2.imshow(WINDOW_NAME, picker.render())
                cv2.waitKey(300)  # let the last point show before closing
                return to_fractions(picker.points_px, picker.width, picker.height)
    finally:
        cv2.destroyAllWindows()


def main() -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Pick points on a camera frame")
    parser.add_argument("--video", default=Settings.from_env().video_source, help="video, stream URL or image")
    parser.add_argument("--frame", type=int, default=0, help="which frame to show")
    parser.add_argument("--points", type=int, default=None, help="stop after N points (2 = a line)")
    args = parser.parse_args()

    points = pick_points(load_frame(args.video, args.frame), args.points)
    if points is None:
        print("Cancelled.")
        return
    print("\nPaste this into src/config.py:\n")
    print(f"    {tuple(points)}")


if __name__ == "__main__":
    main()
