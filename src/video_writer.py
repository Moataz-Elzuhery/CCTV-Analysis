"""Write annotated frames to an MP4 file."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from src.video_reader import VideoInfo


class VideoWriter:
    """Context manager that encodes frames into an MP4 file using the `mp4v` codec."""

    def __init__(self, output_path: Path, info: VideoInfo) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            info.fps,
            (info.width, info.height),
        )
        if not self._writer.isOpened():
            raise RuntimeError(f"Cannot create output video: {output_path}")

    def write(self, frame: np.ndarray) -> None:
        self._writer.write(frame)

    def close(self) -> None:
        self._writer.release()

    def __enter__(self) -> "VideoWriter":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()
