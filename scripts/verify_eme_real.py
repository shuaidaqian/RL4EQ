"""在原六段 BPSK 录音上核对参考臂逐帧错误，复用与预留回放相同的接收配置。"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_geometry.law import width
from eme_stockert.acquire import FRAME, HEADER, source
from eme_stockert.archive import load
from eme_stockert.front import Front
from eme_stream.replay import capture
from eme_validation.run import (PLAN, RULE, LAYOUT, check, digest, git_head, labels, read, resolve,
                                score, start, verify_git, write_json)

BASE = ROOT / "docs/results/eme_tracks_dev01"


def main(dest, workers):
    inputs = check()
    verify_git(["scripts/verify_eme_real.py"])
    plan, rule = read(PLAN), read(RULE)
    lookup = {r["id"]: r for r in load()}
    original = read(BASE / "summary.json")["real"]
    old_arms = read(BASE / "run.json")["plan"]["arms"]
    span = width("stockert_bpsk")
    dest.mkdir(parents=True)
    write_json(dest / "run.json", dict(inputs=inputs, script=digest(Path(__file__)), plan=plan,
               rule=rule, commit=git_head(), span=span, arms=labels(plan), purpose="retrospective"))
    rows = {}
    with ProcessPoolExecutor(workers) as pool:
        for session, past in original.items():
            front = Front(lookup[session])
            rx, pilots, hashes = capture(front)
            if any(past[k] != v for k, v in hashes.items()):
                raise ValueError("接收、导频或估噪不同")
            jobs = start(pool, plan, rule, span, hashes["noise"], rx, pilots)
            decisions, stats, extra = resolve(jobs, plan)
            truth = np.empty((len(rx), 768), bool)
            for i in range(len(rx)):
                t = HEADER+i*FRAME
                truth[i] = source(front.tx, t, t+FRAME)[LAYOUT.data] > 0
            predictions = [(np.unpackbits(decisions[k], axis=-1).astype(bool), stats[k]) for k in labels(plan)]
            logs = score(predictions, truth)
            file = BASE / (session+".npz")
            if digest(file) != past["sha256"]:
                raise ValueError("旧开发归档摘要不符")
            with np.load(file, allow_pickle=False) as a:
                for name, ref in [("original", "track"), ("maps", "combine"), ("old_hand", "hand")]:
                    v = logs[labels(plan).index(name)]["errors"]
                    if not np.array_equal(v, a["data"][old_arms.index(ref)]["errors"]):
                        raise ArithmeticError("旧方法的逐帧错误未复现")
            out = dest / (session+".npz")
            with out.open("xb") as f:
                np.savez_compressed(f, data=logs, extra=extra)
            rows[session] = dict(hashes, frames=len(rx), sha256=digest(out), alpha=float(extra[0, 0, 0]),
                                 errors=logs["errors"].sum(-1).tolist())
            print(session, rows[session]["errors"], flush=True)
    check()
    write_json(dest / "summary.json", rows)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/results/eme_calibrated_real01")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(args.output, args.workers)
