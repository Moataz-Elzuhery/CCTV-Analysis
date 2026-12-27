"""Fast, offline OpenCV bounding-box labeling tool for Remas Land PPE crops.

Draws YOLOv8 labels directly into `data/ppe_dataset/{images,labels}/{train,val}/`
with NO Roboflow or internet required. Splits deterministically by track group so
crops of the same chef never leak across train and val.

When re-opening images with `--no-resume`, any existing `.txt` labels (for example,
previously drawn `gloves` boxes) are automatically loaded onto the screen so you
only need to add the new classes (`mask`, `hair_cover`, etc.).

Controls:
    Mouse drag       draw box for active class
    1 .. 6           select class:
                       1=gloves  2=no_gloves  3=mask  4=no_mask  5=hair_cover  6=no_hair_cover
    u                undo last box
    c                clear all boxes on current image
    Enter / Space    save image + labels and move to next image
    s                skip current image (do not save)
    q / Esc          quit (all previously saved labels are kept)

Usage:
    python -m tools.label_ppe --in data/ppe_raw --out data/ppe_dataset
"""

from __future__ import annotations

import argparse
import hashlib
import re
import shutil
from pathlib import Path

import cv2

from src.config import PROJECT_ROOT

PPE_CLASSES: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("gloves", (0, 200, 0)),
    ("no_gloves", (0, 0, 230)),
    ("mask", (255, 220, 0)),
    ("no_mask", (0, 120, 255)),
    ("hair_cover", (0, 255, 255)),
    ("no_hair_cover", (220, 0, 220)),
)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
MIN_BOX_SIZE_PX = 4
_TRACK_ID_PATTERN = re.compile(r"^(.+_tid\d+)_f\d+$")

# (class_id, left_px, top_px, right_px, bottom_px)
PixelBox = tuple[int, float, float, float, float]


def format_yolo_bbox(
    class_id: int,
    left: float,
    top: float,
    right: float,
    bottom: float,
    image_width: int,
    image_height: int,
) -> str:
    """Convert pixel corners into a normalized YOLOv8 label line."""
    clamped_left = max(0.0, min(left, right))
    clamped_right = min(float(image_width), max(left, right))
    clamped_top = max(0.0, min(top, bottom))
    clamped_bottom = min(float(image_height), max(top, bottom))

    box_width = clamped_right - clamped_left
    box_height = clamped_bottom - clamped_top
    center_x = (clamped_left + clamped_right) / 2.0 / image_width
    center_y = (clamped_top + clamped_bottom) / 2.0 / image_height
    norm_width = box_width / image_width
    norm_height = box_height / image_height
    return f"{class_id} {center_x:.6f} {center_y:.6f} {norm_width:.6f} {norm_height:.6f}"


def load_existing_yolo_boxes(
    label_path: Path,
    image_width: int,
    image_height: int,
) -> list[PixelBox]:
    """Load existing YOLOv8 `.txt` boxes back into pixel coordinates so nothing is lost."""
    if not label_path.is_file():
        return []

    loaded_boxes: list[PixelBox] = []
    for raw_line in label_path.read_text(encoding="utf-8").splitlines():
        parts = raw_line.strip().split()
        if len(parts) != 5:
            continue
        class_id = int(parts[0])
        center_x, center_y, norm_width, norm_height = (float(value) for value in parts[1:])
        half_width = (norm_width * image_width) / 2.0
        half_height = (norm_height * image_height) / 2.0
        center_pixel_x = center_x * image_width
        center_pixel_y = center_y * image_height
        loaded_boxes.append((
            class_id,
            center_pixel_x - half_width,
            center_pixel_y - half_height,
            center_pixel_x + half_width,
            center_pixel_y + half_height,
        ))
    return loaded_boxes


def choose_split(image_path: Path, val_ratio: float = 0.2) -> str:
    """Deterministic train/val assignment grouped by chef track ID."""
    match = _TRACK_ID_PATTERN.match(image_path.stem)
    group_key = match.group(1) if match else image_path.stem
    bucket = int(hashlib.md5(group_key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if bucket < val_ratio else "train"


def _compute_display_scale(image_width: int, image_height: int, target_height: int = 720) -> float:
    if image_height <= 0 or image_width <= 0:
        return 1.0
    return min(4.0, max(1.0, target_height / float(image_height)))


def label_images(
    input_dir: Path,
    output_dir: Path,
    *,
    val_ratio: float = 0.2,
    resume: bool = True,
) -> int:
    """Open images in an interactive OpenCV window and save YOLOv8 labels."""
    image_paths = sorted(
        path for path in input_dir.iterdir()
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        print(f"No images found in {input_dir}")
        return 0

    for split_name in ("train", "val"):
        (output_dir / "images" / split_name).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split_name).mkdir(parents=True, exist_ok=True)

    window_name = "Remas PPE Labeler (1-6 class | drag box | Enter save | u undo | s skip | q quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    saved_count = 0
    active_class_id = 0

    try:
        for image_index, image_path in enumerate(image_paths, start=1):
            split_name = choose_split(image_path, val_ratio=val_ratio)
            output_image_path = output_dir / "images" / split_name / image_path.name
            output_label_path = output_dir / "labels" / split_name / f"{image_path.stem}.txt"
            if resume and output_image_path.exists() and output_label_path.exists():
                continue

            original_frame = cv2.imread(str(image_path))
            if original_frame is None:
                continue
            image_height, image_width = original_frame.shape[:2]
            display_scale = _compute_display_scale(image_width, image_height)
            display_width = int(image_width * display_scale)
            display_height = int(image_height * display_scale)

            # Automatically preserve existing labels (e.g. gloves) when adding new classes
            boxes: list[PixelBox] = load_existing_yolo_boxes(
                output_label_path, image_width, image_height
            )
            is_drawing = False
            drag_start_point = (0, 0)
            drag_current_point = (0, 0)

            def _handle_mouse(event, mouse_x, mouse_y, _flags, _param):
                nonlocal is_drawing, drag_start_point, drag_current_point
                if event == cv2.EVENT_LBUTTONDOWN:
                    is_drawing = True
                    drag_start_point = (mouse_x, mouse_y)
                    drag_current_point = (mouse_x, mouse_y)
                elif event == cv2.EVENT_MOUSEMOVE and is_drawing:
                    drag_current_point = (mouse_x, mouse_y)
                elif event == cv2.EVENT_LBUTTONUP and is_drawing:
                    is_drawing = False
                    width_moved = abs(mouse_x - drag_start_point[0])
                    height_moved = abs(mouse_y - drag_start_point[1])
                    if width_moved >= MIN_BOX_SIZE_PX and height_moved >= MIN_BOX_SIZE_PX:
                        boxes.append((
                            active_class_id,
                            drag_start_point[0] / display_scale,
                            drag_start_point[1] / display_scale,
                            mouse_x / display_scale,
                            mouse_y / display_scale,
                        ))

            cv2.setMouseCallback(window_name, _handle_mouse)

            while True:
                canvas = cv2.resize(
                    original_frame, (display_width, display_height), interpolation=cv2.INTER_LINEAR
                )
                for class_id, left, top, right, bottom in boxes:
                    class_name, class_color = PPE_CLASSES[class_id]
                    top_left = (int(left * display_scale), int(top * display_scale))
                    bottom_right = (int(right * display_scale), int(bottom * display_scale))
                    cv2.rectangle(canvas, top_left, bottom_right, class_color, 2)
                    cv2.putText(
                        canvas,
                        class_name,
                        (top_left[0], max(14, top_left[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        class_color,
                        1,
                        cv2.LINE_AA,
                    )

                if is_drawing:
                    _, active_color = PPE_CLASSES[active_class_id]
                    cv2.rectangle(canvas, drag_start_point, drag_current_point, active_color, 2)

                active_name, active_color = PPE_CLASSES[active_class_id]
                status_text = (
                    f"[{image_index}/{len(image_paths)}] {split_name} | "
                    f"{active_class_id + 1}:{active_name} | boxes:{len(boxes)}"
                )
                cv2.rectangle(canvas, (0, 0), (display_width, 26), (0, 0, 0), -1)
                cv2.putText(
                    canvas, status_text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, active_color, 1, cv2.LINE_AA
                )

                cv2.imshow(window_name, canvas)
                pressed_key = cv2.waitKey(20) & 0xFF

                if ord("1") <= pressed_key <= ord("6"):
                    active_class_id = pressed_key - ord("1")
                elif pressed_key == ord("u") and boxes:
                    boxes.pop()
                elif pressed_key == ord("c"):
                    boxes.clear()
                elif pressed_key in (13, 32):  # Enter or Space -> save & next
                    label_lines = [
                        format_yolo_bbox(class_id, left, top, right, bottom, image_width, image_height)
                        for class_id, left, top, right, bottom in boxes
                    ]
                    shutil.copy2(image_path, output_image_path)
                    output_label_path.write_text(
                        "\n".join(label_lines) + ("\n" if label_lines else ""),
                        encoding="utf-8",
                    )
                    saved_count += 1
                    break
                elif pressed_key == ord("s"):  # skip
                    break
                elif pressed_key in (ord("q"), 27):  # q or Esc
                    return saved_count
    finally:
        cv2.destroyAllWindows()

    return saved_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline OpenCV bounding-box labeler for PPE crops")
    parser.add_argument("--in", dest="input_dir", type=Path, default=PROJECT_ROOT / "data" / "ppe_raw")
    parser.add_argument("--out", dest="output_dir", type=Path, default=PROJECT_ROOT / "data" / "ppe_dataset")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--no-resume", action="store_true", help="re-open already labeled images (keeps existing boxes)")
    args = parser.parse_args()

    saved_count = label_images(
        args.input_dir,
        args.output_dir,
        val_ratio=args.val_ratio,
        resume=not args.no_resume,
    )
    print(f"Saved {saved_count} labeled image(s) into {args.output_dir}")


if __name__ == "__main__":
    main()
