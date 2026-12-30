"""Train a lightweight staff/customer crop classifier (Phase 3).

Splits images into train/val BY TRACK GROUP (`<video>_tid<id>`) so crops of the
same person never leak across train and val. After training, reports both
per-image accuracy and per-track majority-vote accuracy on the validation set,
and saves the best weights to `models/staff_cls.pt`.

Usage:
    python -m tools.train_staff_classifier --data data/crops --out models/staff_cls.pt
"""

from __future__ import annotations

import argparse
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

from src.config import PROJECT_ROOT, resolve_device

TRACK_KEY_RE = re.compile(r"^(.+_tid\d+)_f\d+$")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}


def track_group_key(image_path: Path) -> str:
    """Group key so all crops of the same person stay together in train or val."""
    match = TRACK_KEY_RE.match(image_path.stem)
    return match.group(1) if match else image_path.stem


def split_dataset_by_track(
    source_dir: Path,
    split_dir: Path,
    val_ratio: float = 0.2,
    test_ratio: float = 0.0,
    seed: int = 42,
) -> dict[str, dict[str, int]]:
    """Copy `<source_dir>/{staff,customer}` into `<split_dir>/{train,val[,test]}/{staff,customer}`."""
    if split_dir.exists():
        shutil.rmtree(split_dir)

    splits = ("train", "val", "test") if test_ratio > 0 else ("train", "val")
    rng = random.Random(seed)
    stats: dict[str, dict[str, int]] = {s: {} for s in splits}

    for class_name in ("customer", "staff"):
        class_dir = source_dir / class_name
        if not class_dir.is_dir():
            raise FileNotFoundError(f"Missing class folder: {class_dir}")

        groups: dict[str, list[Path]] = defaultdict(list)
        for img in sorted(class_dir.iterdir()):
            if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
                groups[track_group_key(img)].append(img)

        group_keys = list(groups.keys())
        rng.shuffle(group_keys)
        n_groups = len(group_keys)
        n_test = max(1, round(n_groups * test_ratio)) if (test_ratio > 0 and n_groups > 2) else 0
        n_val = max(1, round(n_groups * val_ratio)) if (n_groups - n_test) > 1 else 0

        test_keys = set(group_keys[:n_test])
        val_keys = set(group_keys[n_test : n_test + n_val])

        for split_name in splits:
            (split_dir / split_name / class_name).mkdir(parents=True, exist_ok=True)
            stats[split_name][class_name] = 0

        for key, files in groups.items():
            if key in test_keys:
                target_split = "test"
            elif key in val_keys:
                target_split = "val"
            else:
                target_split = "train"
            for src_file in files:
                shutil.copy2(src_file, split_dir / target_split / class_name / src_file.name)
                stats[target_split][class_name] += 1

    return stats


def _balance_train_split(train_dir: Path, seed: int = 42) -> dict[str, int]:
    """Oversample the minority class INSIDE `train_dir` only (never touches val or test)."""
    class_files: dict[str, list[Path]] = {}
    for class_name in ("customer", "staff"):
        class_dir = train_dir / class_name
        class_files[class_name] = sorted(
            p for p in class_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )

    target_count = max((len(files) for files in class_files.values()), default=0)
    rng = random.Random(seed)
    balanced_counts: dict[str, int] = {}

    for class_name, files in class_files.items():
        balanced_counts[class_name] = len(files)
        if not files or len(files) >= target_count:
            continue
        needed = target_count - len(files)
        dup_counter: dict[Path, int] = defaultdict(int)
        for _ in range(needed):
            source_file = rng.choice(files)
            dup_counter[source_file] += 1
            dest_name = f"{source_file.stem}_dup{dup_counter[source_file]}{source_file.suffix}"
            shutil.copy2(source_file, train_dir / class_name / dest_name)
            balanced_counts[class_name] += 1

    return balanced_counts


def evaluate_val_by_track(model, val_dir: Path, imgsz: int, device: str) -> tuple[float, float]:
    """Return `(image_accuracy_pct, track_vote_accuracy_pct)` on `val_dir`."""
    names = {int(k): str(v).lower() for k, v in model.names.items()}
    staff_idx = next(k for k, v in names.items() if v == "staff")

    img_correct = 0
    img_total = 0
    track_votes: dict[tuple[str, str], list[float]] = defaultdict(list)

    for true_label in ("customer", "staff"):
        for img_path in sorted((val_dir / true_label).glob("*")):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            res = model.predict(str(img_path), imgsz=imgsz, device=device, verbose=False)[0]
            p_staff = float(res.probs.data[staff_idx].item())
            pred_label = "staff" if p_staff >= 0.5 else "customer"
            img_total += 1
            if pred_label == true_label:
                img_correct += 1
            track_votes[(true_label, track_group_key(img_path))].append(p_staff)

    track_correct = 0
    for (true_label, _), probs in track_votes.items():
        avg_p_staff = sum(probs) / len(probs)
        pred_label = "staff" if avg_p_staff >= 0.5 else "customer"
        if pred_label == true_label:
            track_correct += 1

    img_acc = (img_correct / img_total * 100.0) if img_total else 0.0
    track_acc = (track_correct / len(track_votes) * 100.0) if track_votes else 0.0
    return round(img_acc, 1), round(track_acc, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Phase-3 staff/customer crop classifier")
    parser.add_argument("--data", type=Path, default=PROJECT_ROOT / "data" / "crops")
    parser.add_argument("--out", type=Path, default=PROJECT_ROOT / "models" / "staff_cls.pt")
    parser.add_argument(
        "--base",
        default=str(PROJECT_ROOT / "models" / "yolov8s-cls.pt"),
        help="base Ultralytics cls weights",
    )
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--device", default="auto", help="auto | cpu | 0")
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="held-out test split by track (never used for epoch selection; 0 disables)",
    )
    parser.add_argument(
        "--balance-train",
        action="store_true",
        help="oversample minority class inside train split only to fix class imbalance",
    )
    args = parser.parse_args()

    split_dir = args.data.parent / f"{args.data.name}_split"
    stats = split_dataset_by_track(
        args.data, split_dir, val_ratio=args.val_ratio, test_ratio=args.test_ratio
    )
    print(f"Split by track -> {stats}")
    if args.balance_train:
        balanced = _balance_train_split(split_dir / "train")
        print(f"Balanced train split -> {balanced}")

    from ultralytics import YOLO

    device = resolve_device(args.device)
    model = YOLO(args.base)
    results = model.train(
        data=str(split_dir),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=16,
        device=device,
        # Strong lighting/color augmentation so the model generalizes across
        # bright daylight, warm night indoor light, and different cameras.
        hsv_h=0.02,
        hsv_s=0.5,
        hsv_v=0.45,
        fliplr=0.5,
        erasing=0.25,
        project=str(PROJECT_ROOT / "data" / "output" / "cls_runs"),
        name="staff_cls",
        exist_ok=True,
    )

    best_weights = Path(results.save_dir) / "weights" / "best.pt"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, args.out)
    print(f"Saved best classifier weights to: {args.out}")

    best_model = YOLO(str(args.out))
    img_acc, track_acc = evaluate_val_by_track(best_model, split_dir / "val", args.imgsz, device)
    print(f"Validation accuracy -> per-image: {img_acc:.1f}% | per-track vote: {track_acc:.1f}%")
    test_dir = split_dir / "test"
    if test_dir.is_dir():
        test_img_acc, test_track_acc = evaluate_val_by_track(best_model, test_dir, args.imgsz, device)
        print(
            f"Held-out test accuracy -> per-image: {test_img_acc:.1f}% | per-track vote: {test_track_acc:.1f}%"
        )


if __name__ == "__main__":
    main()
