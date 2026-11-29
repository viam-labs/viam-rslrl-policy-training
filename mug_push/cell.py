"""The mug-push cell for viam-labs:mujoco-sim: a scene file (mug + squares) and the machine config.

The arm loads from the private `so101-sim` archive package (the `so101` preset's files from
viam-mujoco-sim-so101 branch so101-asset), configured as "your own arm" with that preset's values; its joint
convention is the Viam so101-arm driver's (the identity joint map, see the phase 2 plan). The mug is a free body in the
scene, so the world's prop commands address it as `<SCENE>/mug`. Positions are the rig's, in the follower's
base frame; the arm sits at the world origin.
"""

from __future__ import annotations

import math

import mujoco

from .mug import add_mug
from .rig import Rig
from .scene import SQUARE_RGBA

SCENE = "mugscene"
MUG_PROP = f"{SCENE}/mug"
PAN_AXIS_X_MM = 38.8353  # so101_new_calib.xml: shoulder body at x 0.0388353 from the arm origin
DEVREL_ORG = "16518049-9dd3-479f-9644-c5d112aa42d8"
SO101_SIM_VERSION = "0.1.1"  # the private archive package (Task 3b)
# so101-asset's preset: Viam's end effector is the wrist_roll axis, ~98 mm short of the jaw tip (gripperframe)
SO101_FLANGE_OFFSET = {"translation": {"x": -98.1, "y": 0.2, "z": 7.9},
                       "orientation": {"o_x": 1, "o_y": 0, "o_z": 0, "theta": -2.8}}
# Cameras matched by eye to the course's reference views (mug_push/assets/rig/sim-frames/ against the real ones).
# Overhead: lens 44.5 cm above the table, aimed past the arm's base so the squares sit at the bottom of the frame.
OVERHEAD_XYZ_MM = (750.0, 0.0, 445.0)
OVERHEAD_TARGET_M = (0.05, 0.0, 0.0)
OVERHEAD_FOV_DEG = 36.0
# Wrist: in the arm's end-effector frame (+Z along the jaws), 65 mm off the tool axis, rolled 180 degrees (pink on the
# left from home) and tilted 15 degrees down so the jaw tips frame the mug at the bottom.
WRIST_XYZ_MM = (0.0, 65.0, 10.0)
WRIST_QUAT_WXYZ = (0.0, 0.0, -0.1305, 0.9914)
WRIST_FOV_DEG = 60.0
WRIST_NEAR_M = 0.005
MUG_RGBA = (0.05, 0.05, 0.05, 1)  # the course mug is glossy black; scene only, training keeps its default
# so101 jaw (MJCF radians), the so101 preset's gripper open/closed and the training MJCF's jaw ctrlrange
JAW_OPEN, JAW_CLOSED = 1.74533, -0.17453
CAPTURE = "capture-control"  # the sensor sim_runner.py starts and stops capture with
CAPTURE_CONTROL_VERSION = "0.1.1"
# DAgger labels: a fake arm with the SO-101's kinematics holds the teacher's target joints; captured next to the
# follower, the converter reads it as the leader arm (action_source=teacher-arm). Parked 1 m off to the side.
LABEL_ARM = "teacher-arm"
LABEL_ARM_XYZ_MM = (0.0, -1000.0, 0.0)
# viam-labs:vla (vla:policy + vla:controller), the registry's latest when the student config was added
VLA_VERSION = "0.5.0"
POLICY, CONTROLLER = "vla-policy", "vla-controller"
# so101_kinematics.json joint limits (degrees), rounded inward: the controller's clamp, in action order
SO101_JOINT_LIMITS_DEGS = [[-109.9, 109.9], [-100.0, 100.0], [-96.8, 96.8], [-94.9, 94.9], [-157.2, 162.7]]


def mug_scene_xml(rig: Rig) -> str:
    spec = mujoco.MjSpec()
    half = rig.squares.size / 2
    for color, xy in (("blue", rig.squares.blue_xy), ("pink", rig.squares.pink_xy)):
        spec.worldbody.add_geom(name=f"square_{color}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[half, half, 0.0005],
                                pos=[xy[0], xy[1], 0.0005], rgba=SQUARE_RGBA[color], contype=0, conaffinity=0)
    start = (sum(rig.start_x) / 2, sum(rig.start_y) / 2, 0.001)
    add_mug(spec, spec.worldbody, rig.mug, pos=start, free=True, rgba=MUG_RGBA)
    return spec.to_xml()


def _capture(method: str, docommand_input: dict | None = None) -> list[dict]:
    """A component's data capture config at 0 Hz; capture-control turns it on per episode."""
    m = {"method": method, "capture_frequency_hz": 0}
    if docommand_input is not None:
        m["additional_params"] = {"docommand_input": docommand_input}
    return [{"type": "data_manager", "attributes": {"capture_methods": [m]}}]


def student(student_package: str, gripper: bool = True) -> dict:
    """The SmolVLA student's package, the vla module and its policy + controller services ("<model>@<version>").

    gripper=False: an arm-only student (5 actions), the controller drives no gripper."""
    name, _, version = student_package.partition("@")
    if not (name and version):
        raise ValueError(f"student_package must be <model-name>@<version>, got {student_package!r}")
    return {
        "modules": [{"type": "registry", "name": "viam-labs_vla", "module_id": "viam-labs:vla", "version": VLA_VERSION}],
        "packages": [{"name": name, "package": f"{DEVREL_ORG}/{name}", "type": "ml_model", "version": version}],
        "services": [
            {"name": POLICY, "api": "rdk:service:generic", "model": "viam-labs:vla:policy",
             "attributes": {"model_path": f"${{packages.ml_model.{name}}}"}},
            {"name": CONTROLLER, "api": "rdk:service:generic", "model": "viam-labs:vla:controller",
             "attributes": {
                 "policy_service": POLICY, "arm": "follower-arm",
                 "cameras": {"observation.images.overhead_camera": "overhead-camera",
                             "observation.images.wrist_camera": "wrist-camera"},
                 "state_joint_indices": [0, 1, 2, 3, 4],
                 **({"gripper": {"type": "do_command", "name": "follower-gripper", "open_value": 100,
                                 "closed_value": 0}} if gripper else {}),
                 "state_units": "degrees", "action_units": "degrees", "fps": 20, "arm_write": "stream",
                 "safety": {"joint_limits_degs": SO101_JOINT_LIMITS_DEGS}}},
        ],
    }


def machine_config(rig: Rig, module_run_sh: str, scene_path: str, student_package: str | None = None,
                   student_gripper: bool = True) -> dict:
    home = [math.radians(v) for v in rig.home_deg]
    world = {"world": "world"}
    pkg = "${packages.archive.so101-sim}"
    cfg = {
        "modules": [{"type": "local", "name": "mujoco-sim", "executable_path": module_run_sh},
                    {"type": "registry", "name": "viam_capture-control", "module_id": "viam:capture-control",
                     "version": CAPTURE_CONTROL_VERSION}],
        "packages": [{"name": "so101-sim", "package": f"{DEVREL_ORG}/so101-sim", "type": "archive",
                      "version": SO101_SIM_VERSION}],
        "components": [
            {"name": "world", "api": "rdk:component:generic", "model": "viam-labs:mujoco-sim:world",
             "attributes": {"physics_dt": 0.002},
             # the mug pose per frame, for replaying episodes elsewhere
             "service_configs": _capture("DoCommand", {"command": "get_prop_pose", "prop": MUG_PROP})},
            {"name": SCENE, "api": "rdk:component:generic", "model": "viam-labs:mujoco-sim:scene",
             "attributes": {**world, "mjcf": scene_path}, "frame": {"parent": "world"}},
            {"name": "follower-arm", "api": "rdk:component:arm", "model": "viam-labs:mujoco-sim:arm",
             "attributes": {**world, "mjcf": f"{pkg}/so101.xml", "kinematics_url": f"{pkg}/so101_kinematics.json",
                            "flange_site": "gripperframe", "flange_offset": SO101_FLANGE_OFFSET, "home_joints": home},
             "service_configs": _capture("JointPositions"),
             # pan axis at the world origin, the frame the teacher, the rig and get_prop_pose share
             "frame": {"parent": "world", "translation": {"x": -PAN_AXIS_X_MM, "y": 0, "z": 0}}},
            {"name": "follower-gripper", "api": "rdk:component:gripper", "model": "viam-labs:mujoco-sim:gripper",
             # the arm's in-file jaw; open/closed swapped vs the default (so101 preset on so101-asset)
             "attributes": {**world, "mount": "follower-arm", "open": JAW_OPEN, "closed": JAW_CLOSED},
             "frame": {"parent": "follower-arm"}, "service_configs": _capture("DoCommand", {"get": True})},
            {"name": "overhead-camera", "api": "rdk:component:camera", "model": "viam-labs:mujoco-sim:camera",
             "attributes": {**world, "target": list(OVERHEAD_TARGET_M), "fov_deg": OVERHEAD_FOV_DEG, "width": 640, "height": 480},
             "frame": {"parent": "world", "translation": dict(zip("xyz", OVERHEAD_XYZ_MM))},
             "service_configs": _capture("GetImages")},
            {"name": "wrist-camera", "api": "rdk:component:camera", "model": "viam-labs:mujoco-sim:camera",
             "attributes": {**world, "fov_deg": WRIST_FOV_DEG, "near_m": WRIST_NEAR_M, "width": 640, "height": 480},
             "frame": {"parent": "follower-arm", "translation": dict(zip("xyz", WRIST_XYZ_MM)),
                       "orientation": {"type": "quaternion", "value": dict(zip("wxyz", WRIST_QUAT_WXYZ))}},
             "service_configs": _capture("GetImages")},
            {"name": LABEL_ARM, "api": "rdk:component:arm", "model": "rdk:builtin:fake",
             "attributes": {"model-path": f"{pkg}/so101_kinematics.json"},
             "frame": {"parent": "world", "translation": dict(zip("xyz", LABEL_ARM_XYZ_MM))},
             "service_configs": _capture("JointPositions")},
            {"name": CAPTURE, "api": "rdk:component:sensor", "model": "viam:capture-control:capture-control-sensor",
             "attributes": {"default_capture_frequency_hz": 0, "resources": [
                 {"resource_name": "follower-arm", "method": "JointPositions"},
                 {"resource_name": "follower-gripper", "method": "DoCommand"},
                 {"resource_name": "overhead-camera", "method": "GetImages"},
                 {"resource_name": "wrist-camera", "method": "GetImages"},
                 {"resource_name": "world", "method": "DoCommand"},
                 {"resource_name": LABEL_ARM, "method": "JointPositions"}]}},
        ],
        "services": [
            {"name": "data-manager", "api": "rdk:service:data_manager", "model": "rdk:builtin:builtin",
             "attributes": {"sync_interval_mins": 0.1, "capture_control_sensor": {"name": CAPTURE, "key": "overrides"}},
             "depends_on": [CAPTURE]},
        ],
    }
    if student_package:
        for key, items in student(student_package, student_gripper).items():
            cfg[key] += items
    return cfg
