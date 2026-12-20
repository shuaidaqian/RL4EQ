"""仅在原开发波形上逐帧核对导出的参数、Python 参考和原生接收机。"""
from hashlib import sha256
from pathlib import Path
import argparse
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from eme_bridge.replay import git_head,write_json
from eme_geometry.development import PLAN, codes
from eme_geometry.law import width
from eme_geometry.receiver import build
from eme_moments.experiment import read
from eme_tail.replay import development
from lunar_eq import Fitted,fit,Receiver
from lunar_eq.build import LIBRARY,SIX


def inputs():
    hashes = codes()
    for f in [Path(__file__),*sorted((ROOT/"lunar_eq").glob("*.py")),ROOT/"lunar_eq/six.cpp"]:
        hashes[f.relative_to(ROOT).as_posix()] = sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    dest = parser.parse_args().output
    dest.mkdir(parents=True)
    paths = inputs()
    write_json(dest/"run.json",dict(inputs=paths,commit=git_head(),
                                     binaries={p.name:sha256(p.read_bytes()).hexdigest() for p in (LIBRARY,SIX)}))
    plan = read(PLAN)
    sessions = []
    for name,rate,noise,stream in development(plan):
        span = width("stockert_bpsk" if rate==50 else "zenodo")
        path = dest/f"r{rate}.npz"
        if not path.exists():
            fit(rate,span).save(path)
        params = Fitted.load(path)
        a = build(rate,noise,target_hz=span)
        b = Receiver(params,noise)
        c = Receiver(params,noise,native=True)
        old = ROOT/"docs/results/eme_geometry_dev01"/(name+".npz")
        with np.load(old,allow_pickle=False) as f:
            expected = f["data"][list(plan["arms"]).index("full")]["errors"]
        rows = []
        for i,(x,y) in enumerate(stream):
            known = x[a.layout.pilots]
            z,d = a.step(y,known)
            u,s = b.step(y,known)
            v,h = c.step(y,known)
            err = int(np.count_nonzero((z>0)!=(x[a.layout.data]>0)))
            if expected[i]!=err:
                raise ValueError("原路径与开发归档不同")
            rows.append(dict(frame=i,errors=err,py_flips=int(np.count_nonzero((z>0)!=(u>0))),
                             native_flips=int(np.count_nonzero((z>0)!=(v>0))),
                             py_diff=float(abs(z-u).max()),native_diff=float(abs(z-v).max()),
                             edge_diff=float(abs(b.refiner.edge.mean-c.refiner.edge.mean).max()),
                             hz_diff=max(abs(s["hz"]-d["hz"]),abs(h["hz"]-d["hz"])),
                             residual=max(d["residual"],s["residual"],h["residual"])))
        if len(rows)!=len(expected):
            raise ValueError("原始帧数有误")
        write_json(dest/f"{name}.json",rows)
        sessions.append(dict(session=name,rate=rate,rank=params.rank,bits=768*len(rows),
                             model=sha256(path.read_bytes()).hexdigest(),errors=sum(r["errors"] for r in rows),
                             py_flips=sum(r["py_flips"] for r in rows),
                             native_flips=sum(r["native_flips"] for r in rows),
                             max_diff=max(max(r["py_diff"],r["native_diff"]) for r in rows)))
        print(name,len(rows),flush=True)
    if inputs()!=paths:
        raise ValueError("运行期间实现变化")
    write_json(dest/"summary.json",sessions)


if __name__=="__main__":
    main()
