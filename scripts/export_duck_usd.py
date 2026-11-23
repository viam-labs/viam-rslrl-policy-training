# scripts/export_duck_usd.py
"""Export the MicroDuck to a PhysX-ready USD for viam-labs:isaac-sim (spec:
docs/superpowers/specs/2026-11-23-microduck-isaac-asset-design.md).

    uv run python -m scripts.export_duck_usd <duck-sim dir> [out_dir]   (default dist/duck-isaac)

Tested on macOS with Docker Desktop (on a Linux host the container writes root-owned files into the work dir and
the cleanup would fail). Needs Docker: NVIDIA's mujoco-usd-converter has no macOS wheels, so the conversion and the PhysX pass
(scripts/duck_usd_physx.py) run in a Linux container. MuJoCo compiles the MJCF here first, into
physx_inputs.json, so the pass needs only pxr. Writes out_dir/{duck.usdc, duck-isaac.json,
LICENSE-MODELS.md} and out_dir.tar.gz, a private `archive` package: the meshes are CC BY-NC-SA 4.0.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

from duck_train.robot import JOINTS
from scripts.export_duck_scene import MICRODUCK_RL_COMMIT


def physx_inputs(duck_sim: Path) -> dict:
    """What the PhysX pass authors, from MuJoCo's compiled model of duck.xml (SI units, radians)."""
    import mujoco

    m = mujoco.MjModel.from_xml_path(str(Path(duck_sim) / "duck.xml"))
    key = m.key("STAND")
    joints = []
    for name in JOINTS:
        j, a = m.joint(name), m.actuator(name)
        if a.trnid[0] != j.id or not m.actuator_forcelimited[a.id]:
            raise SystemExit(f"actuator {name}: must drive joint {name} with a forcerange")
        dof = j.dofadr[0]
        joints.append({
            "name": name,
            "kp": float(a.gainprm[0]),
            "kv": float(-a.biasprm[2]),
            "damping": float(m.dof_damping[dof]),
            "armature": float(m.dof_armature[dof]),
            "max_force": float(a.forcerange[1]),
            "limits_rad": [float(v) for v in j.range],
            "stand_rad": float(key.qpos[j.qposadr[0]]),
        })
    site = m.site("imu")
    return {
        "source_commit": MICRODUCK_RL_COMMIT,
        "joints": joints,
        "bodies": {m.body(i).name: float(m.body_mass[i]) for i in range(1, m.nbody)},
        "imu": {"body": m.body(m.site_bodyid[site.id]).name, "pos": site.pos.tolist(), "quat": site.quat.tolist()},
    }


DEG = math.pi / 180  # USD angular drives and joint state are per degree
REL = 1e-6  # USD stores these as float32 (about 6e-8 relative); exact equality would fail
ARTICULATION = {"self_collisions": False, "position_iterations": 32, "velocity_iterations": 4}


DEFAULT_PRIM = "/microduck"  # the converter's default prim; the articulation root must sit here


def check_manifest(man: dict, inp: dict) -> list[str]:
    """Differences between the manifest read back from duck.usdc and the MJCF's values (spec Part 3)."""
    names, want = [j["name"] for j in man["joints"]], [j["name"] for j in inp["joints"]]
    if names != want:
        return [f"joints {names} != policy order {want}"]
    errs = []
    for mj, ij in zip(man["joints"], inp["joints"]):
        n = ij["name"]
        for key, exp in (("stiffness", ij["kp"] * DEG), ("damping", (ij["kv"] + ij["damping"]) * DEG),
                         ("max_force", ij["max_force"]), ("armature", ij["armature"])):
            if not math.isclose(mj[key], exp, rel_tol=REL, abs_tol=1e-12):
                errs.append(f"{n}.{key} {mj[key]} != {exp}")
        for key, got, exp in (("stand_rad", [mj["stand_rad"]], [ij["stand_rad"]]),
                              ("state_rad", [mj["state_rad"]], [ij["stand_rad"]]),
                              ("limits_rad", mj["limits_rad"], ij["limits_rad"])):
            if len(got) != len(exp) or any(abs(g - e) > 1e-6 for g, e in zip(got, exp)):
                errs.append(f"{n}.{key} {got} != {exp}")
        if mj["drive_type"] != "force" or mj["joint_friction"] != 0.0:
            errs.append(f"{n}.drive drive_type {mj['drive_type']!r}, joint_friction {mj['joint_friction']}")
    if set(man["bodies"]) != set(inp["bodies"]):
        errs.append(f"bodies {sorted(man['bodies'])} != {sorted(inp['bodies'])}")
    else:
        for b, mass in inp["bodies"].items():
            if abs(man["bodies"][b]["mass"] - mass) > 1e-6:
                errs.append(f"{b}.mass {man['bodies'][b]['mass']} != {mass}")
        total = sum(v["mass"] for v in man["bodies"].values())
        if abs(total - sum(inp["bodies"].values())) > 1e-6:
            errs.append(f"total mass {total} != {sum(inp['bodies'].values())}")
    if any(abs(v) > 1e-9 for v in man["trunk_translate"]):
        errs.append(f"trunk_translate {man['trunk_translate']} must be zero: Viam's position places the trunk")
    if inp["imu"]["body"] != "trunk_base":
        errs.append(f"imu body {inp['imu']['body']!r} != 'trunk_base'")
    for key in ("pos", "quat"):
        if len(man["imu"][key]) != len(inp["imu"][key]) or any(
                abs(g - e) > 1e-6 for g, e in zip(man["imu"][key], inp["imu"][key])):
            errs.append(f"imu {key} {man['imu'][key]} != {inp['imu'][key]}")
    if man.get("nested_bodies") != []:
        errs.append(f"nested_bodies {man.get('nested_bodies')} must be empty: PhysX rejects rigid bodies under rigid bodies")
    if man.get("articulation_root") != DEFAULT_PRIM:
        errs.append(f"articulation_root {man.get('articulation_root')!r} != {DEFAULT_PRIM!r}")
    if man.get("dangling_targets") != []:
        errs.append(f"dangling_targets {man.get('dangling_targets')}")
    if not man.get("joint_anchor_mismatch_m", 1.0) <= 1e-6:
        errs.append(f"joint_anchor_mismatch_m {man.get('joint_anchor_mismatch_m')} > 1e-6: joint frames don't meet")
    if man["articulation"] != ARTICULATION:
        errs.append(f"articulation {man['articulation']} != {ARTICULATION}")
    if man["friction_combine_mode"] != "max":
        errs.append(f"friction_combine_mode {man['friction_combine_mode']!r} != 'max'")
    return errs


IMAGE = "ghcr.io/astral-sh/uv:python3.12-bookworm-slim"
CONVERTER = "mujoco-usd-converter==0.10.0"  # prerelease deps (tinyobjloader rc); never add usd-core beside it


def main(duck_sim: Path, out: Path) -> None:
    duck_sim, out = duck_sim.resolve(), out.resolve()
    inputs = physx_inputs(duck_sim)
    if not (duck_sim / "LICENSE-MODELS.md").exists():
        raise SystemExit(f"{duck_sim / 'LICENSE-MODELS.md'} is missing; the package needs it")
    if out.exists() and not (out / "duck-isaac.json").exists():
        raise SystemExit(f"{out} isn't a previous duck-isaac export; not deleting it")
    archive = out.with_name(out.name + ".tar.gz")
    archive.unlink(missing_ok=True)
    work = out.with_name(out.name + "-work")
    for d in (out, work):
        if d.exists():
            shutil.rmtree(d)
    work.mkdir(parents=True)
    (work / "physx_inputs.json").write_text(json.dumps(inputs, indent=1))
    physx = Path(__file__).with_name("duck_usd_physx.py").resolve()
    sh = (f"uvx -q --prerelease=allow --from {CONVERTER} mujoco_usd_converter /in/duck.xml /work/converted"
          " --no-layer-structure --no-physics-scene"
          f" && uv run -q --no-project --prerelease=allow --with {CONVERTER} python /physx.py"
          " /work/converted/microduck.usdc /work/physx_inputs.json /work/duck.usdc /work/duck-isaac.json")
    subprocess.run(["docker", "run", "--rm", "-v", f"{duck_sim}:/in:ro", "-v", f"{physx}:/physx.py:ro",
                    "-v", f"{work}:/work", "-v", "duck-usd-uv-cache:/root/.cache/uv", IMAGE, "sh", "-c", sh], check=True)
    man = json.loads((work / "duck-isaac.json").read_text())
    errs = check_manifest(man, inputs)
    if errs:
        raise SystemExit("manifest check failed (nothing packaged):\n  " + "\n  ".join(errs))
    out.mkdir(parents=True)
    for name in ("duck.usdc", "duck-isaac.json"):
        shutil.copy(work / name, out / name)
    shutil.copy(duck_sim / "LICENSE-MODELS.md", out / "LICENSE-MODELS.md")
    shutil.rmtree(work)
    with tarfile.open(archive, "w:gz") as tar:
        for path in sorted(out.rglob("*")):
            tar.add(path, arcname=path.relative_to(out))
    print(f"wrote {out} and {archive}; converter {man['converter']}, {len(man['joints'])} joints, "
          f"{sum(b['mass'] for b in man['bodies'].values()):.4f} kg")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    main(Path(sys.argv[1]), Path(sys.argv[2]) if len(sys.argv) > 2 else Path("dist/duck-isaac"))
