"""不同迟径处理策略的确定性开发回放。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np

from measured_eme.observations import ROOT, DATA, files, digest
from measured_eme.onset import aligned
from eme_stockert.archive import load
from eme_stockert.front import Front
from .model import PilotModel, prior_bank
from .detect import Detector


def development(plan):
    paths = {entry["name"]:p for entry,p in files("zenodo")}
    sessions = {s["id"]:s for s in load()}
    split = json.loads((ROOT/"docs/protocols/eme_stockert_split01.json").read_text(encoding="utf8"))
    if not set(plan["sessions"]) <= set(split["development"]):
        raise ValueError("开发入口禁止使用预留记录")
    for rate in plan["rates"]:
        if rate!=50:
            hit,x,y = aligned(paths,rate,remove_sidelobe=True)
            yield f"zenodo_{rate}",rate,hit["noise"],zip(x,y["early"],strict=True)
        else:
            for session in plan["sessions"]:
                front = Front(sessions[session])
                yield session,rate,front.noise["both"],((x,y["both"]) for x,y in front.stream())


def devices(plan,rate,noise):
    for mode in plan["modes"]:
        m = PilotModel(rate,noise,prior_bank(rate,mode))
        yield mode,(m,Detector(m))


def evaluate(rx, pilot, model, detector, nodes):
    start = time.perf_counter()
    post = model.update(rx,pilot)
    system = detector.form(rx,post)
    prepare = time.perf_counter()-start
    for k in nodes:
        t = time.perf_counter()
        z,residual,it = detector.solve(system,post,k)
        ms = 1000*(prepare+time.perf_counter()-t)
        yield k,z,dict(hz=post.hz,q2=float(post.weight[1].sum()),ms=ms,
                       iterations=it,residual=residual)


def replay(plan, session, rate, noise, stream):
    models = dict(devices(plan,rate,noise))
    rows = []
    for frame,(tx,rx) in enumerate(stream):
        output = []
        for mode,(model,detector) in models.items():
            pilot = tx[model.positions]
            for k,z,stats in evaluate(rx,pilot,model,detector,plan["nodes"]):
                output.append((mode,k,z[model.layout.data]>0,stats))
        labels = tx[model.layout.data]>0
        for mode,k,z,stats in output:
            rows.append(dict(session=session,frame=frame,rate=rate,mode=mode,nodes=k,
                             errors=int(np.count_nonzero(z!=labels)),bits=len(z),**stats))
    return rows


def summarize(rows):
    groups = {}
    for row in rows:
        key = tuple(row[x] for x in ("session","rate","mode","nodes"))
        groups.setdefault(key,[]).append(row)
    out = []
    for (s,r,m,k),g in groups.items():
        base = groups[s,r,m,0]
        if [row["frame"] for row in g]!=list(range(len(base))):
            raise ValueError("帧序不符")
        errors = sum(row["errors"] for row in g)
        bits = sum(row["bits"] for row in g)
        delta = np.array([x["errors"]-y["errors"] for x,y in zip(base,g)])
        out.append(dict(session=s,rate=r,mode=m,nodes=k,errors=errors,bits=bits,ber=errors/bits,
                        wins=int((delta>0).sum()),losses=int((delta<0).sum()),
                        saved=int(delta.sum()),max_residual=max(x["residual"] for x in g),
                        p95_ms=float(np.percentile([x["ms"] for x in g],95))))
    return out


def hashes(protocol):
    source = [protocol, DATA/"sources.json",DATA/"stockert.json",
              ROOT/"docs/protocols/eme_fair_dev01.json",ROOT/"docs/protocols/eme_stockert_split01.json"]
    for name in ("eme_tail","eme_fair","measured_eme","eme_stockert"):
        source += sorted((ROOT/name).glob("*.py"))
    return {**{p.relative_to(ROOT).as_posix():sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
               for p in source}, **{f"data/eme/camras/{n}":digest(DATA/n)
               for n in ["maps.npz","fast.npz","september50.npz"]}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    output = parser.parse_args().output
    output.mkdir(parents=True)
    protocol = ROOT/"docs/protocols/eme_tail_dev01.json"
    plan = json.loads(protocol.read_text(encoding="utf8"))
    provenance = hashes(protocol)
    rows = []
    with (output/"frames.jsonl").open("x",encoding="utf8",newline="\n") as f:
        for session,rate,noise,stream in development(plan):
            part = replay(plan,session,rate,noise,stream)
            for row in part:
                f.write(json.dumps(row,allow_nan=False)+"\n")
            f.flush()
            rows.extend(part)
            print(session,len(rows),flush=True)
    out = dict(status="completed",purpose="development",protocol=plan,row_count=len(rows),
               hashes=provenance,results=summarize(rows))
    (output/"summary.json").write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False)+"\n",
                                       encoding="utf8")


if __name__=="__main__":
    main()
