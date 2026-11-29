import json

import pytest

from mug_push.rig import RIG_JSON, load_rig


def test_rig_loads_with_units():
    rig = load_rig()
    assert 0.05 < rig.mug.outer_diameter < 0.12  # m
    assert 0.1 < rig.mug.mass < 0.6  # kg
    assert len(rig.home_deg) == 5
    assert rig.squares.blue_xy != rig.squares.pink_xy


def test_start_region_is_inside_workspace():
    rig = load_rig()
    (x0, x1), (y0, y1) = rig.start_x, rig.start_y
    (wx0, wx1), (wy0, wy1) = rig.workspace_x, rig.workspace_y
    assert wx0 < x0 < x1 < wx1 and wy0 < y0 < y1 < wy1


def test_missing_key_is_an_error(tmp_path):
    raw = json.loads(RIG_JSON.read_text())
    del raw["mug"]["mass_kg"]
    f = tmp_path / "rig.json"
    f.write_text(json.dumps(raw))
    with pytest.raises(KeyError):
        load_rig(f)
