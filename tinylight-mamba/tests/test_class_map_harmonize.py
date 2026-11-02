from tinylight_mamba.data.class_map import (
    LISA_TO_BOSCH,
    LISA_YOLO_NAMES,
    S2TLD_YOLO_MAP,
    YOLO_NAMES,
    harmonize_to_bosch,
    normalize_s2tld,
)


def test_bosch_sot_order():
    assert YOLO_NAMES == ["off", "green", "red", "yellow"]


def test_lisa_names_nc3():
    assert LISA_YOLO_NAMES == ["go", "stop", "warning"]


def test_lisa_to_bosch():
    assert harmonize_to_bosch("lisa", 0) == 1  # go → green
    assert harmonize_to_bosch("lisa", 1) == 2  # stop → red
    assert harmonize_to_bosch("lisa", 2) == 3  # warning → yellow
    assert set(LISA_TO_BOSCH.values()) <= {1, 2, 3}


def test_s2tld_map():
    assert normalize_s2tld("red") == 2
    assert normalize_s2tld("wait_on") == 3
    assert normalize_s2tld("WAIT_ON") == 3
    assert normalize_s2tld("unknown_xyz") == -1
    assert S2TLD_YOLO_MAP["off"] == 0


def test_harmonize_s2tld_identity():
    for i in range(4):
        assert harmonize_to_bosch("s2tld", i) == i
