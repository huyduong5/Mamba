"""Sequence-aware data splits with leakage detection (P0.5).

BSTLD images come from continuous driving sequences. Splitting by random
frame would leak nearly-identical frames between train/test. We must
split by sequence_id to prevent this.

Research Plan Mục 9.3: anti-leakage protocol.
"""

from pathlib import Path
from collections import defaultdict


def discover_sequences(data_root):
    data_root = Path(data_root)
    sequences = {"train": set(), "test": set()}
    for split_name in ("train", "test"):
        for subdir in (data_root / "rgb" / split_name, data_root / split_name):
            if subdir.exists():
                for img_file in sorted(subdir.glob("*.png")):
                    seq_id = _extract_sequence_id(img_file.stem)
                    if seq_id:
                        sequences[split_name].add(seq_id)
                break
    return sequences


def _extract_sequence_id(filename):
    parts = filename.split("_")
    date_prefix = ""
    for i, p in enumerate(parts):
        if "-" in p and len(p) >= 8:
            if not date_prefix:
                date_prefix = p
            elif i > 0 and parts[i-1] == date_prefix.split("-")[0]:
                return f"{date_prefix}_{p}"
            return date_prefix
    if date_prefix:
        return date_prefix
    return filename[:20] if len(filename) > 20 else filename


def check_leakage(data_root_or_sequences):
    if isinstance(data_root_or_sequences, (str, Path)):
        sequences = discover_sequences(data_root_or_sequences)
    else:
        sequences = data_root_or_sequences
    train_seqs = sequences.get("train", set())
    test_seqs = sequences.get("test", set())
    overlap = train_seqs & test_seqs
    return {
        "has_leakage": len(overlap) > 0,
        "overlap_sequences": sorted(overlap),
        "train_sequences": sorted(train_seqs),
        "test_sequences": sorted(test_seqs),
        "train_count": len(train_seqs),
        "test_count": len(test_seqs),
    }


def create_split_report(data_root, output_path=None):
    result = check_leakage(data_root)
    if output_path:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        import json
        output_path.write_text(json.dumps(result, indent=2, default=str))
    return result
