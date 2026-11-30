"""Fake executables and the `viam train list` line builder for the pilot tests."""
import json
import stat
from pathlib import Path

SCRIPT = "16518049-9dd3-479f-9644-c5d112aa42d8:mug-push-train"


def job_line(id, model_version, status="COMPLETED", *, model_name="mug-push-sac-pilot",
             script=SCRIPT, created=1000, started=1100, ended=None, last_modified=None,
             error=None) -> str:
    parts = [f'Training job: id:"{id}"', 'dataset_id:"6581c38d39e1f5ebd5bc0e0f"',
             'organization_id:"16518049-9dd3-479f-9644-c5d112aa42d8"',
             f'model_name:"{model_name}"', f'model_version:"{model_version}"',
             "model_type:MODEL_TYPE_ROBOT_POLICY", "model_framework:MODEL_FRAMEWORK_ONNX",
             "is_custom_job:true", f'registry_item_id:"{script}"', 'registry_item_version:"14"',
             f"status:TRAINING_STATUS_{status}"]
    if error is not None:
        parts.append(f'error_status:{{code:3  message:"{error}"}}')
    parts.append(f"created_on:{{seconds:{created}  nanos:926000000}}")
    if last_modified is not None:
        parts.append(f"last_modified:{{seconds:{last_modified}  nanos:264000000}}")
    if started is not None:
        parts.append(f"training_started:{{seconds:{started}}}")
    if ended is not None:
        parts.append(f"training_ended:{{seconds:{ended}}}")
    parts.append('arguments:{key:"algo"  value:"pair"}')
    return "  ".join(parts)


def fake_bin(dir: Path, name: str, script: str) -> Path:
    dir.mkdir(parents=True, exist_ok=True)
    p = dir / name
    p.write_text(script)
    p.chmod(p.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return p


_VIAM = '''#!/usr/bin/env python3
import io, json, sys, tarfile
from pathlib import Path
d = Path(__file__).parent
argv = sys.argv[1:]
with open(d / "viam_calls.jsonl", "a") as f:
    f.write(json.dumps(argv) + "\\n")
if argv[:1] != ["--profile"] or len(argv) < 2:
    print("missing --profile", file=sys.stderr)
    sys.exit(2)
rest = argv[2:]
fail, submit_id = %r, %r
cmd = rest[1] if rest[:1] in (["train"], ["packages"]) and len(rest) > 1 else None
word = {"list": "list", "submit": "submit", "cancel": "cancel", "export": "export"}.get(cmd)
msg = fail if isinstance(fail, str) else (fail or {}).get(word)
if msg:
    print(msg, file=sys.stderr)
    sys.exit(1)
if word == "list":
    sys.stdout.write((d / "list.txt").read_text())
elif word == "submit":
    if submit_id is None:
        c = d / "counter"
        n = int(c.read_text()) + 1 if c.exists() else 1
        c.write_text(str(n))
        submit_id = "job%%d" %% n
    print("Submitted training job with ID " + submit_id)
elif word == "cancel":
    print("ok")
elif word == "export":
    dest = Path(argv[argv.index("--destination") + 1]) / "ml_model"
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(dest / "export.tar.gz", "w:gz") as t:
        for name, body in [("config.json", {"run": {"seed": 0}}), ("eval.json", {})]:
            data = json.dumps(body).encode()
            ti = tarfile.TarInfo(name)
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
else:
    print("unknown command", file=sys.stderr)
    sys.exit(2)
'''


def fake_viam(dir: Path, *, list_text: str = "", submit_id: str | None = None,
              fail: str | dict | None = None) -> Path:
    """fail: a str fails every command; a dict maps "list"/"submit"/"cancel"/"export" to a message.
    submit_id None gives job1, job2, ... from a counter file."""
    dir.mkdir(parents=True, exist_ok=True)
    (dir / "list.txt").write_text(list_text)
    return fake_bin(dir, "viam", _VIAM % (fail, submit_id))
