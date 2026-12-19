"""确定性回放开发短发射。原波形和相位连续的受控扰动按帧配对。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from eme_bridge.replay import git_head, manifest, write_json
from eme_stockert.archive import load
from eme_stockert.front import Front
from measured_eme.blocks import Layout
from measured_eme.observations import ROOT
from measured_eme.receiver import N
from .grid import GridReceiver

PLAN = ROOT/"docs/protocols/eme_grid_dev01.json"


def turns(frames, rate, switch, offset):
    """在采样间隔上积分，切换瞬间保留已有相位。"""
    n = np.arange(frames*N)
    k = switch*N
    samples = np.where(n<k, n, 2*k-n)
    return np.exp((2j*np.pi*offset/(rate*1000))*samples).reshape(frames, N)


def decode(receiver, y, pilot):
    stats = []
    decisions = np.zeros((len(y), 768), bool)
    for i, (yi, pi) in enumerate(zip(y, pilot, strict=True)):
        z, info = receiver.step(yi, pi)
        if not np.isfinite(z).all() or z.shape!=(768,):
            raise ArithmeticError("均衡输出无效")
        decisions[i] = z>0
        stats.append(info)
    return decisions, stats


def dataset(name):
    split = json.loads((ROOT/"docs/protocols/eme_stockert_split01.json").read_text(encoding="utf8"))
    if name not in split["development"]:
        raise ValueError("仅可使用已开发的短发射")
    source = next(s for s in load() if s["id"]==name)
    front = Front(source)
    frames = list(front.stream())
    x = np.stack([tx for tx, _ in frames])
    y = np.stack([rx["both"] for _, rx in frames])
    return x, y, front.noise["both"]


def run(plan, name):
    x, y, noise = dataset(name)
    if y.shape!=(plan["frames"], N):
        raise ValueError("发射长度与登记不符")
    layout = Layout.clusters(4)
    known = x[:, layout.pilots].copy()
    rows = []
    for delta in plan["offsets"]:
        rotated = y*turns(len(y), plan["rate"], plan["switch"], delta)
        dec = {}
        for arm, factor in plan["arms"].items():
            m = GridReceiver(plan["rate"], noise, factor=factor, strength=plan["strength"])
            dec[arm] = decode(m, rotated, known)
        truth = x[:, layout.data]>0
        base = dec["coarse"][0]!=truth
        for arm, (data, stats) in dec.items():
            err = data!=truth
            only = err & ~base
            removed = base & ~err
            for i, stat in enumerate(stats):
                rows.append(dict(session=name, offset=delta, arm=arm, frame=i, bits=768,
                                 errors=int(err[i].sum()), arm_only=int(only[i].sum()),
                                 coarse_only=int(removed[i].sum()), **stat))
    return rows


def metrics(plan, rows):
    by = {}
    for row in rows:
        key = row["session"], row["arm"], row["offset"]
        by.setdefault(key, []).append(row)
    k = plan["switch"]
    out = []
    for (session, arm, delta), part in by.items():
        if [r["frame"] for r in part]!=list(range(plan["frames"])):
            raise ValueError("缺帧或顺序异常")
        err = np.array([r["errors"] for r in part])
        hz = np.array([r["hz"] for r in part])
        ref = np.array([r["hz"] for r in by[session, arm, 0.]])
        target = np.where(np.arange(len(part))<k, delta, -delta)
        residual = abs(hz-ref-target)
        windows = residual[k:].reshape(-1, 5).mean(1)
        good = np.flatnonzero(np.lib.stride_tricks.sliding_window_view(
            windows<=plan["threshold"], 3).all(-1))
        ms = np.array([r["ms"] for r in part])
        out.append(dict(session=session, arm=arm, offset=delta, bits=len(part)*768,
                        errors=int(err.sum()), ber=float(err.mean()/768),
                        after_errors=int(err[k:].sum()), first15=int(err[k:k+15].sum()),
                        median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)),
                        hz_shift=dict(before=float(residual[k-25:k].mean()), after=float(residual[k:].mean()),
                                      late=float(residual[-25:].mean()), windows=windows.tolist(),
                                      lock=int(good[0]) if good.size else None) if delta else None))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    codes = manifest(PLAN, "eme_frequency")
    output.mkdir(parents=True)
    write_json(output/"run.json", dict(commit=git_head(), plan=plan, hashes=codes))
    rows = []
    with ProcessPoolExecutor(3) as pool, (output/"frames.jsonl").open("x", encoding="utf8", newline="\n") as f:
        jobs = [pool.submit(run, plan, name) for name in plan["sessions"]]
        for job in jobs:
            part = job.result()
            rows.extend(part)
            for row in part:
                f.write(json.dumps(row, allow_nan=False)+"\n")
            f.flush()
            print(part[0]["session"], len(rows), flush=True)
    if manifest(PLAN, "eme_frequency")!=codes:
        raise RuntimeError("回放中程序或输入发生了变化")
    write_json(output/"summary.json", dict(status="completed", results=metrics(plan, rows)))


if __name__=="__main__":
    main()
