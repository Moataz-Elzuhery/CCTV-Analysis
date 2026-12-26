"""Fast, offline OpenCV bounding-box labeling tool for Remas Land PPE crops.

Draws YOLOv8 labels directly into `data/ppe_dataset/{images,labels}/{train,val}/`
with NO Roboflow or internet required. Splits deterministically by track group so
crops of the same chef never leak across train and val.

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
import numpy as np

from src.config import PROJECT_ROOT

PPE_CLASSES: tuple[tuple[str, tuple[int, int, int]], ...] = (
    ("gloves", (0, 200, 0)),
    ("no_gloves", (0, 0, 230)),
    ("mask", (255, 220, 0)),
    ("no_mask", (0, 120, 255)),
    ("hair_cover", (0, 255, 255)),
    ("no_hair_cover", (220, 0, 220)),
)
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
_TRACK_RE = re.compile(r"^(.+_tid\d+)_f\d+$")


def format_yolo_bbox(
    class_id: int,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    img_w: int,
    img_h: int,
) -> str:
    """Convert pixel corners `(x1, y1, x2, y2)` into a normalized YOLOv8 label line."""
    lx1, lx2 = max(0.0, min(x1, x2)), min(float(img_w), max(x1, x2))
    ly1, ly2 = max(0.0, min(y1, y2)), min(float(img_h), max(y1, y2))
    bw = lx2 - lx1
    bh = ly2 - ly1
    cx = (lx1 + lx2) / 2.0 / img_w
    cy = (ly1 + ly2) / 2.0 / img_h
    return f"{class_id} {cx:.6f} {cy:.6f} {bw / img_w:.6f} {bh / img_h:.6f}"


def choose_split(image_path: Path, val_ratio: float = 0.2) -> str:
    """Deterministic train/val assignment grouped by chef track ID."""
    match = _TRACK_RE.match(image_path.stem)
    group_key = match.group(1) if match else image_path.stem
    bucket = int(hashlib.md5(group_key.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "val" if bucket < val_ratio else "train"


def _compute_display_scale(img_w: int, img_h: int, target_height: int = 720) -> float:
    if img_h <= 0 or img_w <= 0:
        return 1.0
    return min(4.0, max(1.0, target_height / float(img_h)))


def label_images(
    input_dir: Path,
    output_dir: Path,
    *,
    val_ratio: float = 0.2,
    resume: bool = True,
) -> int:
    images = sorted(
        p for p in input_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not images:
        print(f"No images found in {input_dir}")
        return 0

    for split in ("train", "val"):
        (output_dir / "images" / split).mkdir(parents=True, exist_ok=True)
        (output_dir / "labels" / split).mkdir(parents=True, exist_ok=True)

    window_name = "Remas PPE Labeler (1-6 class | drag box | Enter save | u undo | s skip | q quit)"
    cv2.namedWindow(window_name, cv2.WINDOW_AUTOSIZE)

    saved_count = 0
    active_cls = 0

    try:
        for idx, img_path in enumerate(images, start=1):
            split = choose_split(img_path, val_ratio=val_ratio)
            out_img = output_dir / "images" / split / img_path.name
            out_lbl = output_dir / "labels" / split / f"{img_path.stem}.txt"
            if resume and out_img.exists() and out_lbl.exists():
                continue

            frame = cv2.imread(str(img_path))
            if frame is None:
                continue
            img_h, img_w = frame.shape[:2]
            scale = _compute_display_scale(img_w, img_h)
            disp_w, disp_h = int(img_w * scale), int(img_h * scale)

            boxes: list[tuple[int, float, float, float, float]] = []
            drawing = False
            start_pt = (0, 0)
            curr_pt = (0, 0)

            def _on_mouse(event, x, y, _flags, _param):
                nonlocal drawing, start_pt, curr_pt
                if event == cv2.EVENT_LBUTTONDOWN:
                    drawing = True
                    start_pt = (x, y)
                    curr_pt = (x, y)
                elif event == cv2.EVENT_MOUSEMOVE and drawing:
                    curr_pt = (x, y)
                elif event == cv2.EVENT_LBUTTONUP and drawing:
                    drawing = False
                    if abs(x - start_pt[0]) >= 4 and abs(y - start_pt[1]) >= 4:
                        boxes.append((
                            active_cls,
                            start_pt[0] / scale,
                            start_pt[1] / scale,
                            x / scale,
                            y / scale,
                        ))

            cv2.setMouseCallback(window_name, _on_mouse)

            while True:
                canvas = cv2.resize(frame, (disp_w, disp_h), interpolation=cv2.INTER_LINEAR)
                for cls_id, x1, y1, x2, y2 in boxes:
                    name, color = PPE_CLASSES[cls_id]
                    p1 = (int(x1 * scale), int(y1 * scale))
                    p2 = (int(x2 * scale), int(y2 * scale))
                    cv2.rectangle(canvas, p1, p2, color, 2)
                    cv2.putText(canvas, name, (p1[0], max(14, p1[1] - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

                if drawing:
                    _, color = PPE_CLASSES[active_cls]
                    cv2.rectangle(canvas, start_pt, curr_pt, color, 2)

                cls_name, cls_color = PPE_CLASSES[active_cls]
                hud = f"[{idx}/{len(images)}] {split} | {active_cls + 1}:{cls_name} | boxes:{len(boxes)}"
                cv2.rectangle(canvas, (0, 0), (disp_w, 26), (0, 0, 0), -1)
                cv2.putText(canvas, hud, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, cls_color, 1, cv2.LINE_AA)

                cv2.imshow(window_name, canvas)
                key = cv2.waitKey(20) & 0xFF

                if ord("1") <= key <= ord("6"):
                    active_cls = key - ord("1")
                elif key == ord("u") and boxes:
                    boxes.pop()
                elif key == ord("c"):
                    boxes.clear()
                elif key in (13, 32):  # Enter or Space -> save & next
                    lines = [
                        format_yolo_bbox(cls_id, x1, y1, x2, y2, img_w, img_h)
                        for cls_id, x1, y1, x2, y2 in boxes
                    ]
                    shutil.copy2(img_path, out_img)
                    out_lbl.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
                    saved_count += 1
                    break
                elif key == ord("s"):  # skip
                    break
                elif key in (ord("q"), 27):  # q or Esc
                    return saved_count
    finally:
        cv2.destroyAllWindows()

    return saved_count


def main() -> None:
    parser = argparse.ArgumentParser(description="Offline OpenCV bounding-box labeler for PPE crops")
    parser.add_argument("--in", dest="input_dir", type=Path, default=PROJECT_ROOT / "data" / "ppe_raw")
    parser.add_argument("--out", dest="output_dir", type=Path, default=PROJECT_ROOT / "data" / "ppe_dataset")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--no-resume", action="store_true", help="re-label images already saved in --out")
    args = parser.parse_args()

    saved = label_images(
        args.input_dir,
        args.output_dir,
        val_ratio=args.val_ratio,
        resume=not args.no_resume,
    )
    print(f"Saved {saved} labeled image(s) into {args.output_dir}")


if __name__ == "__main__":
    main()
