"""在已有开发条件上评估预先指定的频率坐标变换。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from eme_bridge.replay import git_head, write_json
from eme_moments.experiment import decode, inputs, read
from eme_sep16.experiment import PROFILES
from eme_tail.replay import development
from measured_eme.observations import DATA, ROOT
from measured_eme.receiver import HZ, GRID
from .law import GEO, Law, learn, rank_for, width
from .receiver import build


PLAN = ROOT/"docs/protocols/eme_geometry_dev01.json"


def codes(plan=PLAN):
    x = inputs(plan,("eme_geometry",))
    for p in (GEO/"ephemerides.json",GEO/"summary.json",GEO/"separate.npz",
              ROOT/"docs/protocols/eme_geometry01.json"):
        raw = p.read_bytes()
        x[p.relative_to(ROOT).as_posix()] = sha256(raw if p.suffix==".npz" else raw.replace(b"\r\n",b"\n")).hexdigest()
    return x


def auxiliary():
    out = {}
    with np.load(DATA/"maps.npz") as maps, np.load(PROFILES) as ext:
        test = {k:np.stack([maps[f"{k}_q{q}"] for q in (1,2)]) for k in ("obs3","obs4")}
        for k in ("stockert","ata0","ata1"):
            test[k] = np.stack([ext[f"{k}_10_q{q}"] for q in (1,2)])
    lag = GRID[:,None]-GRID
    for k,mass in test.items():
        key = {"ata0":"sep16_ata","ata1":"sep16_ata","stockert":"sep16_stockert"}.get(k,k)
        target = Law(10,HZ,mass)
        cov = target.correlation(lag)
        row = {}
        for label,source in (("target",target),("raw",learn(10)),("scaled",learn(10,width(key)))):
            diff = source.correlation(lag)-cov
            rel = [np.linalg.norm(d)/np.linalg.norm(c) for d,c in zip(diff,cov,strict=True)]
            rms = np.sqrt(source.mass.sum(1) @ (source.freq**2))
            row[label] = dict(relative=rel,rms=rms.tolist())
        out[k] = row
    return out


def variant(rate,noise,target,rank,options):
    opt = dict(options)
    rich = opt.pop("rank",None)=="auto"
    scale = opt.pop("scale",True)
    return build(rate,noise,target_hz=target if scale else None,
                 rank=rank if rich else (4 if rate==10 else 2),**opt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    folder = parser.parse_args().output
    plan = read(PLAN)
    frozen = codes()
    folder.mkdir(parents=True)
    write_json(folder/"run.json",dict(plan=plan,inputs=frozen,commit=git_head()))
    write_json(folder/"covariance.json",auxiliary())
    sessions = []
    for name,rate,noise,stream in development(plan):
        x,y = (np.stack(a) for a in zip(*list(stream),strict=True))
        target = width("zenodo" if rate!=50 else "stockert_bpsk")
        r = rank_for(learn(rate,target))
        results = []
        for kw in plan["arms"].values():
            m = variant(rate,noise,target,r,kw)
            dec, diag = decode(m,y,x[:,m.layout.pilots])
            # 固定权重由接收机配置给出，通用解码接口的缺省占位不能代表实际权重。
            diag["beta"] = m.refiner.strength
            results.append((dec,diag))
        truth = x[:,m.layout.data]>0
        baseline = results[0][0]!=truth
        for dec,diag in results:
            wrong = dec!=truth
            diag["errors"] = wrong.sum(1)
            diag["first"] = wrong[:, :192].sum(1)
            diag["ref_only"] = (baseline & ~wrong).sum(1)
            diag["arm_only"] = (wrong & ~baseline).sum(1)
        data = np.stack([d for _,d in results])
        path = folder/f"{name}.npz"
        np.savez_compressed(path,data=data)
        errors = data["errors"].sum(1).tolist()
        sessions.append(dict(session=name,rate=rate,width=target,rank=r,bits=len(y)*768,
                             errors=errors,sha256=sha256(path.read_bytes()).hexdigest()))
        print(name,r,errors,flush=True)
    if codes()!=frozen:
        raise ValueError("运行中输入改变")
    write_json(folder/"summary.json",sessions)


if __name__=="__main__":
    main()
