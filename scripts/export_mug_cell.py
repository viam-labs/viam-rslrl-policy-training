"""Write the mug-push cell files: mug_scene.xml and machine.json."""

import argparse
import json
from pathlib import Path

from mug_push.cell import machine_config, mug_scene_xml
from mug_push.rig import load_rig


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="dist/mug-cell")
    p.add_argument("--module-run-sh", default="~/src/viam-mujoco-sim-gripper/run.sh")
    p.add_argument("--student", help="<model-name>@<version>: add vla:policy and vla:controller for the G2 gate")
    p.add_argument("--student_arm_only", action="store_true", help="the student drives no gripper (5 actions)")
    a = p.parse_args()
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    rig = load_rig()
    scene = out / "mug_scene.xml"
    scene.write_text(mug_scene_xml(rig))
    cfg = out / "machine.json"
    cfg.write_text(json.dumps(machine_config(rig, str(Path(a.module_run_sh).expanduser()), str(scene), student_package=a.student,
                                              student_gripper=not a.student_arm_only), indent=2) + "\n")
    print(scene)
    print(cfg)


if __name__ == "__main__":
    main()
