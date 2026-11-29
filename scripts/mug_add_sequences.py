"""List the mug-sim-cell part's sequences whose episode: tag is in runner/DAgger JSONLs with given outcomes; optionally add them to a dataset.

uv run python seqs.py <episodes.jsonl>... [--outcomes success ...] [--add <dataset_id>] [--limit N]
Auth: the viam CLI's login (viam print-access-token).
"""
import argparse
import asyncio
import collections
import json
import subprocess

from viam.app.viam_client import ViamClient
from viam.rpc.dial import Credentials, DialOptions

ORG = "16518049-9dd3-479f-9644-c5d112aa42d8"
PART = "a2b6c4f3-2005-4583-b78f-3573a59703ad"


async def main():
    a = argparse.ArgumentParser()
    a.add_argument("jsonl", nargs="+")
    a.add_argument("--outcomes", "--outcome", nargs="+", default=["success"])
    a.add_argument("--add")
    a.add_argument("--limit", type=int, default=0)
    args = a.parse_args()
    want, faulted = {}, []
    for path in args.jsonl:
        for line in open(path):
            r = json.loads(line)
            if r["outcome"] in args.outcomes:
                want[r["episode"]] = r["instruction"]
                if r.get("t_fault_wall"):
                    faulted.append(r["episode"])
    if faulted:  # a sequence spans capture start..stop, so the frames after a tip stay in
        print(f"note: {len(faulted)} episodes have t_fault_wall; trimming isn't supported by sequences yet, "
              f"added whole: {faulted[:5]}{' ...' if len(faulted) > 5 else ''}")
    token = subprocess.run(["viam", "login", "print-access-token"], capture_output=True, text=True, check=True).stdout.strip()
    from viam.app.viam_client import _dial_app
    vc = ViamClient()  # the CLI's user token as a bearer token (create_from_dial_options wants an auth entity)
    vc._channel = await _dial_app("app.viam.com", DialOptions())
    vc._metadata = {"authorization": f"Bearer {token}"}
    try:
        dc = vc.data_client
        seqs, tok = [], None
        while True:
            page, tok = await dc.list_sequences(ORG, page_token=tok, page_size=500)
            seqs += page
            if not tok:
                break
        found = {}
        for s in seqs:
            if s.part_id != PART:
                continue
            ep = next((t.split(":", 1)[1] for t in s.sequence_tags if t.startswith("episode:")), None)
            if ep in want:
                found[ep] = s.id
        print(f"{len(seqs)} sequences in org, {len(found)}/{len(want)} wanted episodes found")
        if args.limit:  # balance instructions: up to limit/2 each
            per, keep = collections.Counter(), {}
            for ep in sorted(found):
                if per[want[ep]] < args.limit // 2:
                    per[want[ep]] += 1
                    keep[ep] = found[ep]
            found = keep
            print("kept per instruction:", dict(per))
        if args.add and found:
            ids = list(found.values())
            for i in range(0, len(ids), 100):
                await dc.add_sequences_to_dataset(args.add, ids[i:i + 100])
            print(f"added {len(ids)} to {args.add}")
        else:
            print("sample:", list(found.items())[:2])
    finally:
        vc.close()


asyncio.run(main())
