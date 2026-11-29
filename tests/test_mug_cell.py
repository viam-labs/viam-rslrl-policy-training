# tests/test_mug_cell.py
import json

import mujoco

from mug_push.cell import CAPTURE, SCENE, mug_scene_xml, machine_config
from mug_push.rig import load_rig


def test_scene_has_a_free_mug_and_visual_squares(tmp_path):
    f = tmp_path / "mug_scene.xml"
    f.write_text(mug_scene_xml(load_rig()))
    m = mujoco.MjModel.from_xml_path(str(f))
    assert m.body("mug").jntnum == 1 and m.jnt_type[m.body("mug").jntadr] == mujoco.mjtJoint.mjJNT_FREE
    for sq in ("square_blue", "square_pink"):
        assert m.geom(sq).contype == 0 and m.geom(sq).conaffinity == 0
    assert m.nu == 0 and m.neq == 0  # scene files can't have actuators or equalities


def test_machine_config_wires_the_cell(tmp_path):
    cfg = machine_config(load_rig(), module_run_sh="/x/run.sh", scene_path=str(tmp_path / "mug_scene.xml"))
    names = {c["name"]: c for c in cfg["components"]}
    assert {"world", "follower-arm", "follower-gripper", SCENE, "overhead-camera", "wrist-camera"} <= set(names)
    arm = names["follower-arm"]["attributes"]
    assert arm["mjcf"] == "${packages.archive.so101-sim}/so101.xml" and "asset" not in arm
    assert arm["flange_site"] == "gripperframe" and len(arm["home_joints"]) == 5
    assert {"name": "so101-sim", "package": "16518049-9dd3-479f-9644-c5d112aa42d8/so101-sim",
            "type": "archive", "version": "0.1.1"} in cfg["packages"]
    assert names["follower-gripper"]["attributes"]["open"] == 1.74533 and "asset" not in names["follower-gripper"]["attributes"]
    # the world origin is the shoulder-pan axis, as in training (the asset puts it at +38.8 mm x)
    assert names["follower-arm"]["frame"]["translation"]["x"] == -38.8353
    assert names["wrist-camera"]["frame"]["parent"] == "follower-arm"
    json.dumps(cfg)  # serializable


def test_machine_config_captures_through_capture_control(tmp_path):
    cfg = machine_config(load_rig(), module_run_sh="/x/run.sh", scene_path=str(tmp_path / "mug_scene.xml"))
    names = {c["name"]: c for c in cfg["components"]}
    controlled = {(r["resource_name"], r["method"]) for r in names[CAPTURE]["attributes"]["resources"]}
    assert controlled == {("follower-arm", "JointPositions"), ("follower-gripper", "DoCommand"),
                          ("overhead-camera", "GetImages"), ("wrist-camera", "GetImages"), ("world", "DoCommand"),
                          ("teacher-arm", "JointPositions")}
    captured = {(n, m["method"]): m for n, c in names.items() for sc in c.get("service_configs", [])
                for m in sc["attributes"]["capture_methods"]}
    assert set(captured) == controlled and all(m["capture_frequency_hz"] == 0 for m in captured.values())
    assert captured[("follower-gripper", "DoCommand")]["additional_params"]["docommand_input"] == {"get": True}
    assert captured[("world", "DoCommand")]["additional_params"]["docommand_input"] == {
        "command": "get_prop_pose", "prop": "mugscene/mug"}
    dm = next(s for s in cfg["services"] if s["api"] == "rdk:service:data_manager")
    assert dm["attributes"]["capture_control_sensor"] == {"name": CAPTURE, "key": "overrides"}
    assert dm["depends_on"] == [CAPTURE]


def test_machine_config_adds_the_student_only_when_asked(tmp_path):
    from mug_push.cell import VLA_VERSION
    base = machine_config(load_rig(), module_run_sh="/x/run.sh", scene_path="s.xml")
    cfg = machine_config(load_rig(), module_run_sh="/x/run.sh", scene_path="s.xml", student_package="smolvla-mug@0.2.0")
    assert not any("vla" in json.dumps(base[k]) for k in ("modules", "services")) and len(base["packages"]) == 1
    assert {"name": "smolvla-mug", "package": "16518049-9dd3-479f-9644-c5d112aa42d8/smolvla-mug",
            "type": "ml_model", "version": "0.2.0"} in cfg["packages"]
    assert {"type": "registry", "name": "viam-labs_vla", "module_id": "viam-labs:vla", "version": VLA_VERSION} in cfg["modules"]
    svc = {s["name"]: s for s in cfg["services"]}
    assert svc["vla-policy"]["model"] == "viam-labs:vla:policy"
    assert svc["vla-policy"]["attributes"]["model_path"] == "${packages.ml_model.smolvla-mug}"
    ctl = svc["vla-controller"]
    assert (ctl["api"], ctl["model"]) == ("rdk:service:generic", "viam-labs:vla:controller")
    a = ctl["attributes"]
    assert a["policy_service"] == "vla-policy" and a["arm"] == "follower-arm" and a["arm_write"] == "stream"
    assert set(a["cameras"].values()) <= {c["name"] for c in cfg["components"]}
    assert a["gripper"] == {"type": "do_command", "name": "follower-gripper", "open_value": 100, "closed_value": 0}
    assert len(a["safety"]["joint_limits_degs"]) == len(a["state_joint_indices"]) == 5
    assert all(lo < hi for lo, hi in a["safety"]["joint_limits_degs"])
    assert len(cfg["services"]) == len(base["services"]) + 2
    json.dumps(cfg)


def test_machine_config_captures_teacher_labels(tmp_path):
    cfg = machine_config(load_rig(), module_run_sh="/x/run.sh", scene_path="s.xml")
    names = {c["name"]: c for c in cfg["components"]}
    arm = names["teacher-arm"]
    assert (arm["api"], arm["model"]) == ("rdk:component:arm", "rdk:builtin:fake")
    # the follower's kinematics, so 5 joints in and out
    assert arm["attributes"] == {"model-path": names["follower-arm"]["attributes"]["kinematics_url"]}
    assert arm["frame"]["parent"] == "world"
    assert arm["service_configs"][0]["attributes"]["capture_methods"] == [
        {"method": "JointPositions", "capture_frequency_hz": 0}]
    assert {"resource_name": "teacher-arm", "method": "JointPositions"} in names[CAPTURE]["attributes"]["resources"]


def test_machine_config_arm_only_student_has_no_gripper():
    def ctl(**kw):
        cfg = machine_config(load_rig(), module_run_sh="/x/run.sh", scene_path="s.xml", student_package="s@0.1.0", **kw)
        return next(s for s in cfg["services"] if s["name"] == "vla-controller")["attributes"]
    assert "gripper" not in ctl(student_gripper=False) and "gripper" in ctl()
    assert {k: v for k, v in ctl().items() if k != "gripper"} == ctl(student_gripper=False)
