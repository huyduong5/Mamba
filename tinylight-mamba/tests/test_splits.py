import sys
sys.path.insert(0, "src")
from tinylight_mamba.data.splits import check_leakage


def test_no_leakage():
    sequences = {"train": {"seq1", "seq2"}, "test": {"seq3", "seq4"}}
    result = check_leakage(sequences)
    assert not result["has_leakage"]
    assert result["overlap_sequences"] == []


def test_has_leakage():
    sequences = {"train": {"seq1", "seq2"}, "test": {"seq2", "seq3"}}
    result = check_leakage(sequences)
    assert result["has_leakage"]
    assert "seq2" in result["overlap_sequences"]
