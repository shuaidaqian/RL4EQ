"""从已冻结的开发实验逐帧数据重算配对、分层与切换窗口。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_feedback.experiment import PLAN, LOCK, assignments, digest, seal, summarize, write_json


OUT = ROOT/"docs/results/eme_feedback_dev02/sim"


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def check(rate, plan):
    folder = OUT/f"r{rate}"
    audit = read(folder/"audit.json")
    jobs = [item for item in assignments(plan) if item[1][0] == rate]
    runs = audit["sessions"]
    assert audit["sha256"] == digest(folder/"frames.npz")
    with np.load(folder/"frames.npz", allow_pickle=False) as fp:
        data, hz = fp["data"], fp["offsets"]
    scale = rate//10
    assert data.shape == (len(jobs),4,len(plan["arms"]),128*scale)
    assert hz.shape == (len(jobs),128*scale) and np.isfinite(hz).all()
    hashes = set()
    for (seed, scene), run in zip(jobs,runs,strict=True):
        assert seed == run["seed"] and scene == tuple(run["scene"])
        for cal, db in zip(run["calibration"],plan["snrs"],strict=True):
            assert cal["snr"] == db and 0 < cal["estimate"] < np.inf
            assert cal["rx_hash"] not in hashes
            hashes.add(cal["rx_hash"])
    summary = read(folder/"summary.json")
    assert summarize(data,plan["arms"],scale) == summary["all"]
    for j, db in enumerate(plan["snrs"]):
        assert summarize(data[:,j],plan["arms"],scale) == summary["snr"][str(db)]
    for j, opt in enumerate(plan["arms"].values()):
        if opt.get("prior","joint") == "joint":
            np.testing.assert_array_equal(data["errors"][:,:,0,0], data["errors"][:,:,j,0])
            if opt.get("hazard",.02)==.02:
                np.testing.assert_array_equal(data["hz"][:,:,0], data["hz"][:,:,j])
                np.testing.assert_array_equal(data["q2"][:,:,0], data["q2"][:,:,j])
    return data,hz,runs


def describe(rate, plan):
    data,hz,runs = check(rate,plan)
    names = list(plan["arms"])
    scale = rate//10
    # 先在各场内部取窗口均值。多次变化不增加独立会话数。
    errors = data["errors"]/768.
    intervals = []
    for i, run in enumerate(runs):
        events = run["path"]["events"]
        assert len(events) == {"fixed":0,"ramp":0,"step":1,"repeat":3}[run["scene"][-1]]
        if not events:
            continue
        results = []
        for at in events:
            a = at//1024+1
            b, c = a+3*scale, a+11*scale
            assert c <= errors.shape[-1]
            results.append(np.stack((errors[i,...,a:b].mean(-1), errors[i,...,b:c].mean(-1)),axis=-1))
        intervals.append(np.mean(results,axis=0))
    events = np.stack(intervals)
    assert len(events) == 16
    paired = []
    for k,n in enumerate(names):
        t = errors[:,:,k]
        gain = errors[:,:,names.index("half")].mean((1,2))-t.mean((1,2))
        grouped = {}
        for dim, key in enumerate(("station","q","motion"),1):
            values = [r["scene"][dim] for r in runs]
            grouped[key] = {str(s):float(t[np.array(values)==s].mean()) for s in sorted(set(values))}
        paired.append(dict(arm=n,delta_vs_half=float(gain.mean()),wins_vs_half=int((gain>0).sum()),
                           loss_vs_half=int((gain<0).sum()),min_delta=float(gain.min()),max_delta=float(gain.max()),
                           early=float(events[:,:,k,0].mean()),next8=float(events[:,:,k,1].mean()),
                           mae=float(np.mean(abs(data["hz"][:,:,k]-hz[:,None]))),
                           beta_snr=data["strength"][:,:,k,2:].mean((0,2),dtype=np.float64).tolist(),
                           grouped=grouped,
                           trajectory=t.reshape(len(t),4,16,-1).mean((0,3)).tolist()))
    return paired


def report():
    plan = read(PLAN)
    run = read(OUT/"run.json")
    assert plan == run["plan"] and seal() == run["inputs"] == read(LOCK)
    registry = read(PLAN.parent/"continual_v2_seed_registry.json")
    record, = [r for r in registry["experiments"] if r["experiment"] == plan["experiment"]]
    assert record["status"] == "completed" and record["seeds"] == plan["seeds"]
    assert record["details"]["commit"] == run["commit"]
    return {str(rate):describe(rate,plan) for rate in plan["rates"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    write_json(parser.parse_args().output, report())
