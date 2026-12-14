"""连续衰落中仅改变公共频偏，分离慢变参数的累积收益和变化响应。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import re
import time

import numpy as np

from evaluation.seed_registry import reserve_seeds
from .blocks import Layout
from .block_eval import finish
from .calibrate import CalibratedReceiver
from .observations import ROOT, DATA, digest, files
from .onset import aligned
from .rates import acquisition_noise
from .receiver import L, N, RATE
from .screen import replay


def impaired(samples, initial, event):
    phase = 0.
    for i, (x,y) in enumerate(samples, start=-1):
        hz = initial if i < event else -initial
        yield x, y*np.exp(2j*np.pi*(phase+np.arange(N)*hz/RATE)), hz
        phase += N*hz/RATE


def evaluate(plan, stream, priors, rate, noise, name, **meta):
    layout = Layout.clusters(4)
    # 各方法独立维护状态。相同先验的前向证据相同，每帧仅为其计算一次。
    detectors = {(m,h):CalibratedReceiver(layout,priors,m,noise,rate,seconds=0 if h=="current" else .5)
                 for m,choices in plan["arms"].items() for h in choices}
    rows = []
    for i,(x,y,hz) in enumerate(stream):
        outputs, cache = [], {}
        for (m,h),r in detectors.items():
            t = time.perf_counter()
            if m not in cache:
                cache[m] = r.evidence(y,x[layout.pilots])
            shared = time.perf_counter()
            z,res = r.decode(y,cache[m],hazard=plan["hazard"] if h=="reset" else None)
            end = time.perf_counter()
            outputs.append((m,h,z,res,r.diagnostic(),(end-t)*1000,(end-shared)*1000))
        for m,h,z,res,d,ms,decode_ms in outputs:
            err = int(np.count_nonzero((z[layout.data]>0) != (x[layout.data]>0)))
            bits = int(layout.data.sum())
            rows.append(dict(session=name,frame=i,mode=m,history=h,q="fixed" if m=="exp" else "mix",
                             clusters=4,bits=bits,errors=err,matched_bits=bits,matched_errors=err,
                             residual=res,ms=ms,decode_ms=decode_ms,injected=hz,**d,**meta))
    return rows


def simulate(plan, seed, scene, db):
    profile,q,offset = scene
    with np.load(DATA/"maps.npz") as maps:
        priors = [maps[f"train_q{k}"] for k in (1,2)]
        source = maps[f"obs{profile}_q{q}"]
    samples = impaired(replay(source,seed,db,plan["frames"]), offset, plan["event"])
    x,y,_ = next(samples)
    noise = acquisition_noise(x[:512],y[:512],L)
    return evaluate(plan,samples,priors,10,noise,f"sim_{seed}_{db}",
                    seed=seed,snr=db,source_q=q,profile=profile,estimated_noise=noise)


def recovery(group,event):
    diff = [abs(r["hz"]-r["injected"]) for r in group[event:]]
    return next((i for i in range(len(diff)-2) if max(diff[i:i+3])<=1.5),None)


def aggregate(plan,rows):
    out = []
    for db in plan["snrs"]:
        for m,arms in plan["arms"].items():
            for h in arms:
                part = [r for r in rows if (r["snr"],r["mode"],r["history"])==(db,m,h)]
                groups = [[r for r in part if r["seed"]==seed] for seed in plan["seeds"]]
                assert all([r["frame"] for r in g] == list(range(plan["frames"])) for g in groups)
                def ber(values):
                    return sum(r["errors"] for r in values)/sum(r["bits"] for r in values)
                windows = {}
                for label,(a,b) in plan["windows"].items():
                    sub = [r for r in part if a<=r["frame"]<b]
                    windows[label] = dict(ber=ber(sub),mae_hz=np.mean(
                        [abs(r["hz"]-r["injected"]) for r in sub]))
                out.append(dict(snr=db,mode=m,history=h,ber=ber(part),per_seed=[ber(g) for g in groups],
                                recovery=[recovery(g,plan["event"]) for g in groups],windows=windows))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol",type=Path)
    args = parser.parse_args()
    protocol = args.protocol.resolve()
    plan = json.loads(protocol.read_text(encoding="utf8"))
    name = plan["experiment"]
    if not re.fullmatch(r"eme_drift_dev[0-9]+",name) or plan["purpose"]!="development":
        raise ValueError("仅允许开发")
    output = ROOT/"docs/results"/name
    if output.exists():
        raise FileExistsError(output)
    paths = {e["name"]:p for e,p in files("zenodo")}
    sources = [protocol,DATA/"maps.npz",DATA/"fast.npz",*sorted(Path(__file__).parent.glob("*.py"))]
    hashes = {p.relative_to(ROOT).as_posix():digest(p) for p in sources}
    registry = reserve_seeds(ROOT,experiment=name,seeds=plan["seeds"],purpose="development",
                             details=dict(protocol=protocol.name,hashes=hashes))
    rows = []
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(simulate,plan,seed,scene,db)
                for seed,scene in zip(plan["seeds"],plan["scenes"],strict=True) for db in plan["snrs"]]
        for i,job in enumerate(jobs,1):
            rows.extend(job.result())
            if i%4==0:
                print(i,len(jobs),len(rows),flush=True)
    summary = aggregate(plan,rows)
    sync = {}
    for rate in [10,20,40]:
        hit,x,y = aligned(paths,rate)
        sync[str(rate)] = hit
        with np.load(DATA/("maps.npz" if rate==10 else "fast.npz")) as maps:
            priors = [maps[f"train_q{k}" if rate==10 else f"train_{rate}_q{k}"] for k in (1,2)]
        frames = ((a,b,None) for a,b in zip(x,y["early"],strict=True))
        rows.extend(evaluate(plan,frames,priors,rate,hit["noise"],f"real_{rate}k"))
        print(rate,len(rows),flush=True)
    if any(digest(p) != hashes[p.relative_to(ROOT).as_posix()] for p in sources):
        raise RuntimeError("归档前检测到输入变更")
    finish(plan,rows,protocol,output,paired=summary,sync=sync,fast_sha256=digest(DATA/"fast.npz"))
    record = json.loads(registry.read_text(encoding="utf8"))
    entry = next(r for r in record["experiments"] if r["experiment"]==name)
    entry.update(status="completed",completion_note=f"开发模拟和实测共{len(rows)}行。")
    temp = registry.with_suffix(".tmp")
    temp.write_text(json.dumps(record,ensure_ascii=False,indent=2)+"\n",encoding="utf8")
    temp.replace(registry)


if __name__ == "__main__":
    main()
