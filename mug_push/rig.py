"""The real station's measurements (assets/rig.json): mug, squares, start region, workspace, home.

Positions are in the follower's base frame (m): x forward, y left, origin under the shoulder-pan axis,
z = 0 at the table top. `home_deg` is the follower's JointPositions at the course home, in the real
convention (the scene's joint map makes sim radians equal real degrees, converted).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

RIG_JSON = Path(__file__).resolve().parent / "assets" / "rig.json"


@dataclass(frozen=True)
class Mug:
    outer_diameter: float
    height: float
    wall: float
    base: float
    mass: float
    handle_width: float
    handle_height: float
    handle_thickness: float


@dataclass(frozen=True)
class Squares:
    size: float
    blue_xy: tuple[float, float]
    pink_xy: tuple[float, float]


@dataclass(frozen=True)
class Rig:
    measured: bool
    mug: Mug
    squares: Squares
    start_x: tuple[float, float]
    start_y: tuple[float, float]
    workspace_x: tuple[float, float]
    workspace_y: tuple[float, float]
    home_deg: tuple[float, ...]


def load_rig(path: Path = RIG_JSON) -> Rig:
    r = json.loads(Path(path).read_text())
    m, s = r["mug"], r["squares"]
    return Rig(
        measured=bool(r["measured"]),
        mug=Mug(m["outer_diameter_m"], m["height_m"], m["wall_m"], m["base_m"], m["mass_kg"],
                m["handle_width_m"], m["handle_height_m"], m["handle_thickness_m"]),
        squares=Squares(s["size_m"], tuple(s["blue_xy"]), tuple(s["pink_xy"])),
        start_x=tuple(r["start_region"]["x"]),
        start_y=tuple(r["start_region"]["y"]),
        workspace_x=tuple(r["workspace"]["x"]),
        workspace_y=tuple(r["workspace"]["y"]),
        home_deg=tuple(r["home_deg"]),
    )
