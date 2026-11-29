"""One Viam job, two runs side by side: PPO on GPU 0 and SAC on GPU 1, same seed and settings.

mug_push.train --algo=pair runs this. A Viam job has 2 A100s and 21 vCPUs: each run gets one GPU
and 10 threads, the launcher the last vCPU. Each child writes its own package to <out>/ppo and
<out>/sac; <out>/pair.json records both exit codes and wall times. Training videos are off: there's
no hardware encoder, and encoding would compete with training for the CPUs.
The job's package has no top-level policy.onnx: the policies are at ppo/policy.onnx and
sac/policy.onnx, so a machine config points at ${packages.ml_model.<name>}/ppo or /sac. One failed
run fails the whole job, and Viam then uploads no package, including the finished run's.
ponytail: both children print to the job log interleaved; prefix lines if the logs get unreadable.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ALGOS = ("ppo", "sac")  # index = GPU
CPUS_PER_RUN = 10
KILL_AFTER_S = 60  # a terminated run that ignores SIGTERM this long gets SIGKILL
DROP = ("--algo", "--model_output_directory", "--run_name", "--video_every_iters", "--gpus")


def child_cmd(argv: list[str], algo: str, out: Path, run_name: str) -> list[str]:
    # Viam passes every argument as --key=value; a bare "--key value" would leave a stray value here.
    if not all(x.startswith("--") and "=" in x for x in argv):
        raise ValueError(f"expected --key=value args: {argv}")
    keep = [x for x in argv if x.split("=", 1)[0] not in DROP]
    return [sys.executable, "-m", "mug_push.train", *keep, f"--algo={algo}",
            f"--model_output_directory={out / algo}", f"--run_name={run_name}-{algo}", "--video_every_iters=0"]


def child_env(gpu: int) -> dict[str, str]:
    # Videos are off in the children; if they're turned on, set MUJOCO_EGL_DEVICE_ID per child:
    # NVIDIA EGL device numbering doesn't follow CUDA_VISIBLE_DEVICES.
    n = str(CPUS_PER_RUN)
    parent = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible = parent.split(",")[gpu].strip() if parent else str(gpu)
    return {**os.environ, "CUDA_VISIBLE_DEVICES": visible, "OMP_NUM_THREADS": n, "MKL_NUM_THREADS": n}


def run_pair(a, argv: list[str], popen=subprocess.Popen, poll_s: float = 10.0, gpus: int | None = None,
             kill_after_s: float = KILL_AFTER_S) -> int:
    """A failed run stops the other: a SAC fail-fast also ends that job's PPO baseline, and the
    pair is retried or reported as one failed job."""
    if gpus is None:
        import torch

        gpus = torch.cuda.device_count()
    if gpus < len(ALGOS):
        raise SystemExit(f"--algo=pair needs {len(ALGOS)} GPUs, this host has {gpus}")
    out = a.model_output_directory
    t0 = time.monotonic()
    cmds = {algo: child_cmd(argv, algo, out, a.run_name) for algo in ALGOS}
    procs = {algo: popen(cmds[algo], env=child_env(gpu)) for gpu, algo in enumerate(ALGOS)}
    result: dict[str, dict] = {}
    deadlines: dict[str, float] = {}  # terminated runs still running: when to kill them
    while len(result) < len(procs):
        for algo, p in procs.items():
            if algo in deadlines and algo not in result and p.poll() is None and time.monotonic() >= deadlines[algo]:
                p.kill()
            if algo not in result and (rc := p.poll()) is not None:
                result[algo] = {"returncode": rc, "wall_s": round(time.monotonic() - t0, 1), "args": cmds[algo][3:]}
                if rc != 0:  # a failed pair is a failed job: don't keep billing the other GPU
                    for other, q in procs.items():
                        if other not in result:
                            q.terminate()
                            deadlines[other] = time.monotonic() + kill_after_s
        if len(result) < len(procs):
            time.sleep(poll_s)
    (out / "pair.json").write_text(json.dumps(result, indent=2) + "\n")
    return 0 if all(r["returncode"] == 0 for r in result.values()) else 1
