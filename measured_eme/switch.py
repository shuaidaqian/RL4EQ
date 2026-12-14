"""实测统计约束的复散射场切换实验。突变仅存在于模拟器内部。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re

import numpy as np

from evaluation.seed_registry import reserve_seeds
from .block_eval import score, finish
from .blocks import BlockReceiver, Layout
from .observations import DATA, ROOT, digest
from .rates import acquisition_noise
from .receiver import GRID, HZ, L, N, RATE, design, interpolate


def field(rng, profile):
    # 两个独立随机场使用同样的格内均匀频移假设。
    f = HZ + rng.uniform(-.25, .25, profile.shape)
    a = (rng.standard_normal(profile.shape)+1j*rng.standard_normal(profile.shape))*np.sqrt(profile/2)
    phase = np.exp((2j*np.pi/RATE)*GRID[:,None,None]*f)
    while True:
        yield interpolate(np.einsum("tij,ij->ti",phase,a))
        a *= phase[-1]


def wave(seed, db, frames, change, first, second):
    rng = np.random.default_rng(seed)
    scenes = [field(rng, first),field(rng, second)]
    tail = np.zeros(L-1)
    for frame in range(-1,frames):
        x = rng.choice([-1., 1.], N)
        taps = next(scenes[int(frame >= change)])
        y = np.sum(design(np.r_[tail,x])*taps,axis=1)
        y += (rng.standard_normal(N)+1j*rng.standard_normal(N))*np.sqrt(10**(-db/10)/2)
        yield x,y
        tail = x[-(L-1):]


def run(plan, seed, db, q, start):
    layout = Layout.clusters(4)
    with np.load(DATA/"maps.npz") as maps:
        samples = wave(seed,db,plan["frames"],plan["change"],maps[f"obs{start}_q{q}"],
                       maps[f"obs{7-start}_q{q}"])
        prior = maps[f"train_q{q}"]
    x,y = next(samples)
    noise = acquisition_noise(x[:512],y[:512],L)
    methods = {(4,m,h):(layout,BlockReceiver(layout,prior,m,h,noise)) for m,h in plan["arms"]}
    rows = score(methods,samples,q,f"{seed}_{db}")
    for row in rows:
        row.update(seed=seed,snr=db,noise=noise,first_profile=start)
    return rows


def report(plan, rows):
    result = []
    for q in plan["weights"]:
        for db in plan["snrs"]:
            batch = [r for r in rows if r["snr"] == db and r["q"] == q]
            for m,h in plan["arms"]:
                part = [r for r in batch if r["mode"] == m and r["history"] == h]
                assert len(part) == len(plan["seeds"])*plan["frames"]
                def metric(sub):
                    return sum(r["errors"] for r in sub)/sum(r["bits"] for r in sub)
                per_seed = [metric([r for r in part if r["seed"]==s]) for s in plan["seeds"]]
                windows = {}
                for name,(a,b) in plan["windows"].items():
                    inside = [r for r in part if a<=r["frame"]<b]
                    weights = [r["weight"] for r in inside if r["weight"] is not None]
                    windows[name] = dict(ber=metric(inside), weight=np.mean(weights) if weights else None)
                result.append(dict(snr=db,q=q,mode=m,history=h,ber=metric(part),windows=windows,
                                   per_seed=per_seed,max_residual=max(r["residual"] for r in part)))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    protocol = parser.parse_args().protocol.resolve()
    plan = json.loads(protocol.read_text(encoding="utf8"))
    name = plan["experiment"]
    if not re.fullmatch(r"eme_switch_dev[0-9]+",name) or plan["purpose"] != "development":
        raise ValueError("仅用于开发")
    output = ROOT/"docs/results"/name
    if output.exists():
        raise FileExistsError(output)
    sources = [protocol, DATA/"maps.npz", *sorted(Path(__file__).parent.glob("*.py"))]
    hashes = {p.relative_to(ROOT).as_posix():digest(p) for p in sources}
    registry = reserve_seeds(ROOT,experiment=name,seeds=plan["seeds"],purpose="development",
                             details=dict(protocol=protocol.name,hashes=hashes))
    rows = []
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(run,plan,seed,db,q,3+i%2)
                for q in plan["weights"] for i,seed in enumerate(plan["seeds"])
                for db in plan["snrs"]]
        for i,job in enumerate(jobs,1):
            rows.extend(job.result())
            if i%4 == 0:
                print(i, len(jobs),len(rows),flush=True)
    if any(digest(p) != hashes[p.relative_to(ROOT).as_posix()] for p in sources):
        raise RuntimeError("运行中源码或协议已改变")
    finish(plan,rows,protocol,output,paired=report(plan,rows))
    record = json.loads(registry.read_text(encoding="utf8"))
    run_record = next(item for item in record["experiments"] if item["experiment"] == name)
    run_record.update(status="completed",completion_note=f"完成开发筛查，共{len(rows)}行。")
    temp = registry.with_suffix(".tmp")
    temp.write_text(json.dumps(record,indent=2,ensure_ascii=False)+"\n",encoding="utf8")
    temp.replace(registry)


if __name__ == "__main__":
    main()
