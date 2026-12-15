"""仅在已使用的真实开发记录上分析复抽头边界条件。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from eme_soft.compare import results
from eme_tail.replay import development, hashes
from measured_eme.observations import ROOT
from .receiver import build


def manifest(protocol, *extra):
    base = hashes(protocol)
    for name in ("eme_soft", "eme_bridge", *extra):
        for p in sorted((ROOT/name).glob("*.py")):
            base[p.relative_to(ROOT).as_posix()] = sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return base


def decode(bank, samples, known):
    return {arm: m.step(samples, known) for arm, m in bank.items()}


def score(dec, truth, first, ref="online"):
    ref_err = (dec[ref][0]>0) != truth
    for arm, (z, diag) in dec.items():
        miss = (z>0) != truth
        yield dict(arm=arm, bits=len(z), errors=int(miss.sum()), first=int(miss[first].sum()),
                   online_only=int((ref_err & ~miss).sum()), arm_only=int((miss & ~ref_err).sum()), **diag)


def run(plan, rate, session):
    split = dict(plan, rates=[rate], sessions=[session] if session else [])
    (name, rate, noise, stream), = development(split)
    bank = {k: build(rate, noise, kw) for k, kw in plan["arms"].items()}
    layout = bank["online"].layout
    first = np.flatnonzero(layout.data)<256
    out = []
    for frame, (x, y) in enumerate(stream):
        dec = decode(bank, y, x[layout.pilots])
        rows = score(dec, x[layout.data]>0, first)
        out.extend(dict(session=name, rate=rate, frame=frame, **row) for row in rows)
    return out


def git_head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT).decode().strip()


def write_json(path, obj):
    with path.open("x", encoding="utf8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = ROOT/"docs/protocols/eme_bridge_dev01.json"
    plan = json.loads(protocol.read_text(encoding="utf8"))
    jobs = [(r, None) for r in plan["rates"] if r!=50] + [(50, s) for s in plan["sessions"]]
    output = args.output
    output.mkdir(parents=True)
    codes = manifest(protocol)
    write_json(output/"run.json", dict(commit=git_head(), protocol=plan, hashes=codes))
    rows = []
    with ProcessPoolExecutor(3) as pool, (output/"frames.jsonl").open("x", encoding="utf8", newline="\n") as f:
        tasks = [pool.submit(run, plan, r, s) for r, s in jobs]
        for job in tasks:
            part = job.result()
            rows.extend(part)
            for row in part:
                f.write(json.dumps(row, allow_nan=False)+"\n")
            f.flush()
            print(part[0]["session"], len(rows), flush=True)
    if manifest(protocol) != codes:
        raise RuntimeError("归档期间输入发生变化")
    write_json(output/"summary.json", dict(status="completed", purpose="development", row_count=len(rows),
                                           results=results(rows)))


if __name__ == "__main__":
    main()
