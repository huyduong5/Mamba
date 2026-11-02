"""Held-out val split by whole bag."""

import importlib.util
from collections import Counter
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "make_bosch_val_split", ROOT / "scripts" / "make_bosch_val_split.py"
)
split_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(split_mod)


def _stats(images, off, green, tiny, small):
    return {
        "images": images,
        "classes": Counter({"off": off, "green": green}),
        "buckets": Counter({"tiny": tiny, "small": small}),
    }


def test_choose_respects_fraction_and_classes():
    bag_stats = {
        "a": _stats(500, 10, 400, 300, 110),
        "b": _stats(300, 0, 250, 200, 50),   # no "off": cannot be val alone
        "c": _stats(150, 3, 120, 90, 33),
        "d": _stats(50, 1, 40, 30, 11),
    }
    val = split_mod.choose_val_bags(bag_stats, 0.10, 0.25)
    images = sum(bag_stats[b]["images"] for b in val)
    assert 0.10 <= images / 1000 <= 0.25
    assert sum(bag_stats[b]["classes"]["off"] for b in val) > 0
    assert "b" not in val or len(val) > 1


def test_choose_fails_when_no_subset_fits():
    bag_stats = {"a": _stats(900, 1, 1, 1, 1), "b": _stats(100, 0, 1, 1, 1)}
    with pytest.raises(SystemExit):
        split_mod.choose_val_bags(bag_stats, 0.10, 0.15)


def _fake_dataset(root: Path, n_blocks=8, per_block=10):
    img_dir = root / "images" / "train"
    lbl_dir = root / "labels" / "train"
    img_dir.mkdir(parents=True)
    lbl_dir.mkdir(parents=True)
    for block in range(n_blocks):
        for i in range(per_block):
            stem = str(block * 200 + i)
            (img_dir / f"{stem}.png").write_bytes(f"img-{stem}".encode())
            cls = (block + i) % 4
            (lbl_dir / f"{stem}.txt").write_text(f"{cls} 0.5 0.5 0.006 0.02\n")


def test_build_split_keeps_blocks_whole(tmp_path):
    _fake_dataset(tmp_path)
    result = split_mod.build_split(tmp_path, None, 0.10, 0.30)
    report = result["report"]
    assert report["bag_overlap"] == []
    assert report["md5_overlap"] == []
    val_blocks = {int(p.stem) // 200 for p in result["val_list"]}
    train_blocks = {int(p.stem) // 200 for p in result["train_list"]}
    assert not val_blocks & train_blocks
    assert len(result["val_list"]) + len(result["train_list"]) == 80

    yaml_path = split_mod.write_split(tmp_path, result)
    text = yaml_path.read_text()
    assert "train: splits/train_tune.txt" in text
    assert "val: splits/val_seq.txt" in text
    assert "test: images/test" in text
    listed = (tmp_path / "splits" / "val_seq.txt").read_text().split()
    assert len(listed) == len(result["val_list"])
