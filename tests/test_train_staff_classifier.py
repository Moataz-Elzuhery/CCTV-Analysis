from tools.train_staff_classifier import split_dataset_by_track, track_group_key


def test_track_group_key_strips_frame_suffix(tmp_path):
    assert track_group_key(tmp_path / "test_tid0012_f000045.jpg") == "test_tid0012"
    assert track_group_key(tmp_path / "custom_name.jpg") == "custom_name"


def test_split_dataset_by_track_keeps_same_person_together(tmp_path):
    src = tmp_path / "crops"
    for role in ("customer", "staff"):
        (src / role).mkdir(parents=True)
        for tid in range(1, 6):  # 5 people per class, 3 crops each
            for f in (10, 20, 30):
                (src / role / f"clip_tid{tid:04d}_f{f:06d}.jpg").write_bytes(b"img")

    split_dir = tmp_path / "crops_split"
    stats = split_dataset_by_track(src, split_dir, val_ratio=0.2, seed=42)

    assert stats["train"] == {"customer": 12, "staff": 12}
    assert stats["val"] == {"customer": 3, "staff": 3}

    # Verify zero track overlap between train and val
    for role in ("customer", "staff"):
        train_tracks = {track_group_key(p) for p in (split_dir / "train" / role).glob("*.jpg")}
        val_tracks = {track_group_key(p) for p in (split_dir / "val" / role).glob("*.jpg")}
        assert train_tracks.isdisjoint(val_tracks)


def test_split_dataset_by_track_supports_held_out_test_set(tmp_path):
    src = tmp_path / "crops"
    for role in ("customer", "staff"):
        (src / role).mkdir(parents=True)
        for tid in range(1, 11):  # 10 people per class, 2 crops each
            for f in (10, 20):
                (src / role / f"clip_tid{tid:04d}_f{f:06d}.jpg").write_bytes(b"img")

    split_dir = tmp_path / "crops_split"
    stats = split_dataset_by_track(src, split_dir, val_ratio=0.2, test_ratio=0.2, seed=42)

    assert stats["train"] == {"customer": 12, "staff": 12}
    assert stats["val"] == {"customer": 4, "staff": 4}
    assert stats["test"] == {"customer": 4, "staff": 4}

    for role in ("customer", "staff"):
        train_t = {track_group_key(p) for p in (split_dir / "train" / role).glob("*.jpg")}
        val_t = {track_group_key(p) for p in (split_dir / "val" / role).glob("*.jpg")}
        test_t = {track_group_key(p) for p in (split_dir / "test" / role).glob("*.jpg")}
        assert train_t.isdisjoint(val_t)
        assert train_t.isdisjoint(test_t)
        assert val_t.isdisjoint(test_t)
