#!/usr/bin/env python3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from tinylight_mamba.data.splits import discover_sequences, check_leakage


def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=str, default="data/bosch")
    args = parser.parse_args()

    sequences = discover_sequences(args.data_root)

    if not sequences["train"] and not sequences["test"]:
        print("NO DATA FOUND - no train/test sequences detected")
        print(f"Check data-root: {args.data_root}")
        print("Expected: data/bosch/rgb/train/ and data/bosch/rgb/test/")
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
