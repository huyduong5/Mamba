import sys
sys.path.insert(0, "src")
from tinylight_mamba.data.size_bucket import bucket_of


def test_tiny():
    assert bucket_of(10, 10) == "tiny"
    assert bucket_of(15, 15) == "tiny"
    assert bucket_of(16, 15) == "tiny"


def test_small():
    assert bucket_of(16, 16) == "small"
    assert bucket_of(20, 20) == "small"
    assert bucket_of(31, 31) == "small"


def test_medium():
    assert bucket_of(32, 32) == "medium"
    assert bucket_of(50, 50) == "medium"
    assert bucket_of(95, 95) == "medium"


def test_large():
    assert bucket_of(96, 96) == "large"
    assert bucket_of(200, 200) == "large"


def test_boundaries():
    assert bucket_of(0, 256) == "tiny"
    assert bucket_of(16, 16) == "small"
    assert bucket_of(32, 32) == "medium"
    assert bucket_of(96, 96) == "large"
