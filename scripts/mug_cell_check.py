"""Smoke-check the running mug-push cell and save one frame from each camera.

    VIAM_API_KEY=... VIAM_API_KEY_ID=... uv run python scripts/mug_cell_check.py <machine address> [--out DIR] [--grip PCT]

Prints the arm's joints, the gripper's state and the mug's pose, then writes <out>/{overhead,wrist}.jpg.
`--grip` sets the gripper first (the reference wrist view has the jaws part-open, ~30).
"""

import argparse
import asyncio
import os
from pathlib import Path

from viam.components.arm import Arm
from viam.components.camera import Camera
from viam.components.generic import Generic
from viam.components.gripper import Gripper
from viam.robot.client import RobotClient

from mug_push.cell import MUG_PROP


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("address")
    p.add_argument("--out", default="mug_push/assets/rig/sim-frames")
    p.add_argument("--grip", type=float)
    a = p.parse_args()
    r = await RobotClient.at_address(a.address, RobotClient.Options.with_api_key(
        api_key=os.environ["VIAM_API_KEY"], api_key_id=os.environ["VIAM_API_KEY_ID"]))
    try:
        print("resources:", sorted(n.name for n in r.resource_names))
        print("joints_deg:", [round(v, 2) for v in (await Arm.from_robot(r, "follower-arm").get_joint_positions()).values])
        g = Gripper.from_robot(r, "follower-gripper")
        if a.grip is not None:
            await g.do_command({"set": a.grip})
            await asyncio.sleep(2)
        print("gripper:", await g.do_command({"get": True}))
        print("mug:", await Generic.from_robot(r, "world").do_command({"command": "get_prop_pose", "prop": MUG_PROP}))
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        for name in ("overhead", "wrist"):
            imgs, _ = await Camera.from_robot(r, f"{name}-camera").get_images()
            (out / f"{name}.jpg").write_bytes(imgs[0].data)
            print("saved", out / f"{name}.jpg")
    finally:
        await r.close()


if __name__ == "__main__":
    asyncio.run(main())
