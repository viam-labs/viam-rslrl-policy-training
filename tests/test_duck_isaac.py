# tests/test_duck_isaac.py
import json
import math
from pathlib import Path

import pytest

from duck_train.robot import DEFAULT_POSE, JOINTS

DUCK_SIM = Path("dist/duck-sim")
needs_duck = pytest.mark.skipif(not (DUCK_SIM / "duck.xml").exists(), reason="run scripts/export_duck_scene.py first")


@needs_duck
def test_physx_inputs_are_the_mjcf_values():
    from scripts.export_duck_usd import physx_inputs

    inp = physx_inputs(DUCK_SIM)
    assert [j["name"] for j in inp["joints"]] == JOINTS
    for j in inp["joints"]:
        assert (j["kp"], j["kv"], j["max_force"]) == pytest.approx((0.55, 0.0, 0.96))
        assert (j["damping"], j["armature"]) == pytest.approx((0.053, 0.0018))
        assert j["limits_rad"][0] < j["stand_rad"] < j["limits_rad"][1]
    assert [j["stand_rad"] for j in inp["joints"]] == pytest.approx(DEFAULT_POSE, abs=1e-4)
    assert len(inp["bodies"]) == 15 and inp["bodies"]["trunk_base"] == pytest.approx(0.199224)
    assert inp["imu"]["body"] == "trunk_base" and inp["imu"]["pos"] == pytest.approx([-0.021, 6.64098e-05, -0.0146984])


def fake_inputs():
    return {"source_commit": "x", "joints": [
        {"name": n, "kp": 0.55, "kv": 0.0, "damping": 0.053, "armature": 0.0018, "max_force": 0.96,
         "limits_rad": [-1.5, 1.5], "stand_rad": 0.1 * i} for i, n in enumerate(JOINTS)],
        "bodies": {"trunk_base": 0.2, "leg": 0.05}, "imu": {"body": "trunk_base", "pos": [0, 0, 0], "quat": [1, 0, 0, 0]}}


def manifest_for(inp):
    """The manifest a correct pass writes, with float32 rounding like the real USD."""
    import numpy as np

    f32 = lambda v: float(np.float32(v))  # noqa: E731
    deg = math.pi / 180
    return {
        "joints": [{"name": j["name"], "path": "/x", "axis": "Z",
                    "limits_rad": [f32(v / deg) * deg for v in j["limits_rad"]], "drive_type": "force",
                    "stiffness": f32(j["kp"] * deg), "damping": f32((j["kv"] + j["damping"]) * deg),
                    "max_force": f32(j["max_force"]), "armature": f32(j["armature"]), "joint_friction": 0.0,
                    "stand_rad": f32(j["stand_rad"] / deg) * deg, "state_rad": f32(j["stand_rad"] / deg) * deg}
                   for j in inp["joints"]],
        "bodies": {b: {"mass": f32(m), "com": [0, 0, 0], "diagonal_inertia": [1, 1, 1]} for b, m in inp["bodies"].items()},
        "articulation_root": "/microduck", "nested_bodies": [], "dangling_targets": [], "joint_anchor_mismatch_m": 0.0,
        "trunk_translate": [0.0, 0.0, 0.0], "imu": {"pos": [0, 0, 0], "quat": [1, 0, 0, 0]},
        "articulation": {"self_collisions": False, "position_iterations": 32, "velocity_iterations": 4},
        "friction_combine_mode": "max"}


def test_check_manifest_passes_a_correct_float32_manifest():
    from scripts.export_duck_usd import check_manifest

    assert check_manifest(manifest_for(fake_inputs()), fake_inputs()) == []


@pytest.mark.parametrize("break_it, expect", [
    (lambda m: m["joints"][3].update(stiffness=0.55), "left_knee.stiffness"),   # per radian, not per degree
    (lambda m: m["joints"][0].update(stand_rad=0.01), "left_hip_yaw.stand_rad"),
    (lambda m: m["joints"].reverse(), "joints"),
    (lambda m: m["bodies"]["leg"].update(mass=0.06), "leg.mass"),
    (lambda m: m.update(trunk_translate=[0, 0, 0.12]), "trunk_translate"),
    (lambda m: m["articulation"].update(self_collisions=True), "articulation"),
    (lambda m: m.update(friction_combine_mode="average"), "friction_combine_mode"),
    (lambda m: m["joints"][0].update(damping=0.053), "left_hip_yaw.damping"),   # per radian, not per degree
    (lambda m: m["joints"][1].update(state_rad=0.5), "left_hip_roll.state_rad"),
    (lambda m: m["joints"][2].update(limits_rad=[]), "left_hip_pitch.limits_rad"),
    (lambda m: m["joints"][4].update(max_force=0.5), "left_ankle.max_force"),
    (lambda m: m["imu"].update(pos=[0.01, 0, 0]), "imu"),
    (lambda m: m["imu"].update(quat=[0, 1, 0, 0]), "imu"),
    (lambda m: m.update(nested_bodies=["/microduck/Geometry/trunk_base/yaw2roll"]), "nested_bodies"),
    (lambda m: m.update(articulation_root="/microduck/Geometry/trunk_base"), "articulation_root"),
    (lambda m: m.update(dangling_targets=["/a.mjc:target -> /gone"]), "dangling_targets"),
    (lambda m: m.update(joint_anchor_mismatch_m=0.01), "joint_anchor_mismatch"),
])
def test_check_manifest_names_what_is_wrong(break_it, expect):
    from scripts.export_duck_usd import check_manifest

    man = manifest_for(fake_inputs())
    break_it(man)
    errs = check_manifest(man, fake_inputs())
    assert errs and any(e.startswith(expect) for e in errs), errs


MANIFEST = Path("tests/data/duck_isaac_manifest.json")


@needs_duck
def test_committed_manifest_matches_mujoco():
    from scripts.export_duck_usd import check_manifest, physx_inputs

    man = json.loads(MANIFEST.read_text())
    assert man["converter"] == "0.10.0"
    assert check_manifest(man, physx_inputs(DUCK_SIM)) == []
    assert man["imu"]["pos"] == pytest.approx(physx_inputs(DUCK_SIM)["imu"]["pos"], abs=1e-6)


STAND = [0.1] * 14


def pinned_result(**over):
    r = {"stand": STAND, "spawn": STAND, "q": [0.09] * 14, "head_target": 0.3, "head_after": 0.21, "move_error": None}
    r.update(over)
    return r


def free_result(**over):
    samples = [[t, 0.120 - 0.045 * t, 20 * t, -0.3 * t] for t in (0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35)]
    r = {"stand": STAND, "spawn": STAND, "samples": samples, "image": "overview.jpg"}
    r.update(over)
    return r


def ref():
    return {"pinned": pinned_result(), "free": free_result(image=None)}


def test_report_passes_matching_runs():
    from scripts.duck_isaac_check import report

    rows, passed = report(ref(), pinned_result(), free_result())
    assert passed and [r[0] for r in rows] == ["spawn", "sag", "drive", "fall", "look"]


@pytest.mark.parametrize("pinned, free, failing", [
    ({"spawn": [0.14] + STAND[1:]}, {}, "spawn"),
    ({}, {"spawn": [0.14] + STAND[1:]}, "spawn"),
    ({"q": [0.075] + [0.09] * 13}, {}, "sag"),
    ({"head_after": 0.24}, {}, "drive"),
    ({}, {"samples": [[t, z - 0.004, a, l] for t, z, a, l in free_result()["samples"]]}, "fall"),
    ({}, {"samples": [[t, z, a + 3, l] for t, z, a, l in free_result()["samples"]]}, "fall"),
    ({}, {"samples": [[t, z, a, -l] for t, z, a, l in free_result()["samples"]]}, "fall"),
    ({}, {"samples": free_result()["samples"][:3]}, "fall"),  # doesn't reach 0.3 s
    ({}, {"samples": free_result()["samples"][3:]}, "fall"),  # starts after 0.1 s
    ({}, {"image": None}, "look"),
])
def test_report_fails_the_right_row(pinned, free, failing):
    from scripts.duck_isaac_check import report

    rows, passed = report(ref(), pinned_result(**pinned), free_result(**free))
    assert not passed and [r[0] for r in rows if not r[2]] == [failing]


@needs_duck
def test_mujoco_reference_matches_the_measured_behaviour():
    import numpy as np

    from scripts.duck_isaac_check import run_mujoco

    r = run_mujoco(DUCK_SIM)
    p, f = r["pinned"], r["free"]
    assert p["spawn"] == pytest.approx(DEFAULT_POSE, abs=1e-4) and f["spawn"] == pytest.approx(DEFAULT_POSE, abs=1e-4)
    sag = np.abs(np.array(p["q"]) - p["stand"])
    assert 0.03 < sag.max() < 0.07  # 0.048 measured (hip rolls, head pitch)
    assert 0.05 < p["head_after"] - p["head_target"] < 0.13  # 0.088 past it: gravity pulls the head forward
    t, z, tilt, lean = np.array(f["samples"]).T
    assert 0.112 < np.interp(0.1, t, z) < 0.118 and 0.5 < np.interp(0.1, t, tilt) < 2.5
    assert 4 < np.interp(0.3, t, tilt) < 9 and t[-1] >= 0.5
    assert np.interp(0.3, t, lean) != 0


def test_report_sorts_samples():
    from scripts.duck_isaac_check import report

    s = free_result()["samples"]
    r = ref()
    r["free"]["samples"] = s[::-1]
    assert report(r, pinned_result(), free_result(samples=s[::-1]))[1]


def test_report_fails_a_big_gap_in_the_samples():
    from scripts.duck_isaac_check import report

    s = [[t, 0.120 - 0.045 * t, 20 * t, -0.3 * t] for t in (0.0, 0.5)]
    rows, passed = report(ref(), pinned_result(), free_result(samples=s))
    assert not passed and [r[0] for r in rows if not r[2]] == ["fall"] and "largest gap" in rows[3][1]


def test_report_fails_a_sideways_lean():
    from scripts.duck_isaac_check import report

    s = [[t, z, a, -0.01 if t >= 0.3 else l] for t, z, a, l in free_result()["samples"]]
    rows, passed = report(ref(), pinned_result(), free_result(samples=s))
    assert [r[0] for r in rows if not r[2]] == ["fall"]


def test_tilt_lean_formula():
    from scripts.duck_isaac_check import tilt_lean

    th = 0.3  # rotation about +y tips the body z axis toward +x
    assert tilt_lean(math.cos(th / 2), 0, math.sin(th / 2), 0) == pytest.approx((math.degrees(th), math.sin(th)))
