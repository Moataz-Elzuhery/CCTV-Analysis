"""Train a lightweight YOLO PPE detector (gloves, mask, hair_cover) on staff crops.

Workflow:
  1) Extract staff-only crops (ignores customers):
       python -m tools.extract_crops --video data/raw/test.mp4 --out data/ppe_raw --staff-only
  2) Label in Roboflow or LabelImg using the 6 classes in configs/ppe_dataset.yaml:
       gloves, no_gloves, mask, no_mask, hair_cover, no_hair_cover
  3) Export YOLOv8 dataset into data/ppe_dataset/ and run:
       python -m tools.train_ppe --data configs/ppe_dataset.yaml --out models/ppe.pt
  4) Enable in .env:
       PPE_MODEL_PATH=models/ppe.pt

       PPE اختصار لـ Personal Protective Equipment — بالعربي: معدات الحماية والوقاية الشخصية (زي القفازات والكمامة وغطاء الشعر).
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from src.config import PROJECT_ROOT, resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Train YOLO PPE compliance detector on staff crops")
    parser.add_argument(
        "--data",
        type=Path,
        default=PROJECT_ROOT / "configs" / "ppe_dataset.yaml",
        help="path to YOLOv8 dataset YAML file",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=PROJECT_ROOT / "models" / "ppe.pt",
        help="destination path for best trained weights",
    )
    parser.add_argument(
        "--base",
        default=str(PROJECT_ROOT / "models" / "yolo26n.pt"),
        help="base YOLO detection weights (e.g. models/yolo26n.pt or yolo26s.pt)",
    )
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=320)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--device", default="auto", help="auto | cpu | 0")
    args = parser.parse_args()

    if not args.data.is_file():
        raise FileNotFoundError(f"PPE dataset YAML not found: {args.data}")

    from ultralytics import YOLO

    device = resolve_device(args.device)
    model = YOLO(args.base)
    results = model.train(
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        # Mild lighting/flip augmentation helps white uniforms generalize across day/night
        hsv_h=0.015,
        hsv_s=0.45,
        hsv_v=0.40,
        fliplr=0.5,
        project=str(PROJECT_ROOT / "data" / "output" / "ppe_runs"),
        name="ppe",
        exist_ok=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, args.out)
    print(f"Saved best PPE weights to: {args.out}")


if __name__ == "__main__":
    main()
