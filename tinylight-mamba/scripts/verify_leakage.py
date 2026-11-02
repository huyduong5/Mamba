#!/usr/bin/env python3
"""Verify train/test sequence leakage for Bosch.

Prefers data/bosch/sequence_splits.json (from prepare_bosch). Falls back to
filename-based discovery for legacy rgb/ layouts.

Exit codes:
  0 — no known-sequence overlap (PASS)
  1 — real sequence leakage
  2 — test sequences entirely unresolved (unknown) when --strict
"""

import json
import sys
from pathlib import Path


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/bosch")
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit 2 if test sequences are unresolved (all 'unknown')",
    )
    args = parser.parse_args()

    root = Path(args.data_root)
    seq_path = root / "sequence_splits.json"

    if seq_path.exists():
        info = json.loads(seq_path.read_text())
        train = set(info.get("train_sequences") or [])
        test = set(info.get("test_sequences") or [])
        overlap = {s for s in (train & test) if s != "unknown"}
        print(f"Source: {seq_path}")
        print(f"Train sequences: {len(train)} → {sorted(train)}")
        print(f"Test sequences:  {len(test)} → {sorted(test)}")
        if info.get("tag_coverage"):
            print(f"Tag coverage: {info['tag_coverage']}")
        if info.get("test_sequence_synthetic"):
            print(
                "INFO: test uses synthetic sequence id 'bstld_test' "
                "(official consecutive BSTLD test drive; DatasetNinja has no bag tags)."
            )
        if info.get("note"):
            print(f"Note: {info['note']}")
        if info.get("test_sequences_unresolved") or test <= {"unknown"}:
            print(
                "WARN: test sequence tags unresolved (all 'unknown'). "
                "Cannot prove train/test sequence disjointness."
            )
            if args.strict:
                sys.exit(2)
        if overlap:
            print(f"LEAKAGE DETECTED! Overlapping sequences: {sorted(overlap)}")
            sys.exit(1)
        if test <= {"unknown"}:
            print("NO KNOWN-SEQUENCE LEAKAGE (test unresolved)")
        else:
            print("NO LEAKAGE — train/test sequences are disjoint")
        sys.exit(0)

    # Fallback: discover from filenames (needs package on PYTHONPATH)
    sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
    try:
        from tinylight_mamba.data.splits import discover_sequences, check_leakage
    except ImportError as e:
        print(f"NO sequence_splits.json and cannot import splits helper: {e}")
        print(f"Check data-root: {args.data_root}")
        sys.exit(2)

    sequences = discover_sequences(args.data_root)

    if not sequences["train"] and not sequences["test"]:
        print("NO DATA FOUND - no train/test sequences detected")
        print(f"Check data-root: {args.data_root}")
        print("Expected: sequence_splits.json or data/bosch/rgb/train|test/")
        sys.exit(0)

    result = check_leakage(sequences)
    print(f"Train sequences: {result['train_count']}")
    print(f"Test sequences: {result['test_count']}")

    if result["has_leakage"]:
        print(f"LEAKAGE DETECTED! Overlapping sequences: {result['overlap_sequences']}")
        sys.exit(1)
    else:
        print("NO LEAKAGE DETECTED")
        sys.exit(0)


if __name__ == "__main__":
    main()
