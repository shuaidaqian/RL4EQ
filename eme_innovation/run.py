"""先封存输入，再登记新种子进行干预，另以六段未加变化的原始 BPSK 回溯。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_age import run as first
from eme_transfer.run import BUNDLE
from eme_transition import real,benchmark as dev
from eme_transition.train import ROOT,LAYOUT,bank,digest,git_head,read,verify_git,write_json
from .challenge import delayed,replay
from .analysis import check,validate,summarize
from .receiver import receive

PLAN = ROOT/"docs/protocols/eme_innovation01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
STORE = ROOT/"artifacts"/PLAN.stem
REAL = ROOT/"docs/results/eme_innovation_real01"
OTHER = ROOT/"docs/results/eme_switch_real01"


def manifest():
    if first.manifest()!=read(first.LOCK):
        raise ValueError("主方法登记不一致")
    files = [PLAN,first.LOCK,ROOT/"eme_change/receiver.py",ROOT/"eme_chirp/replay.py",
             ROOT/"eme_transition/real.py",ROOT/"eme_stream/replay.py",ROOT/"eme_stockert/front.py",
             ROOT/"eme_stockert/acquire.py",OTHER/"summary.json",real.OUT/"summary.json",
             real.OUT/"run.json",*sorted((ROOT/"eme_innovation").glob("*.py"))]
    return {f.relative_to(ROOT).as_posix():sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for f in files}


def save(path,data):
    temp = path.with_suffix(".pending")
    with temp.open("wb") as stream:
        np.savez_compressed(stream,**data)
    temp.rename(path)


def observed(p,mode,inputs,workers):
    versions = read(OTHER/"summary.json")["rows"]
    old = read(real.OUT/"summary.json")
    if mode=="real":
        REAL.mkdir(exist_ok=True)
        if not (REAL/"run.json").exists():
            write_json(REAL/"run.json",dict(inputs=inputs,commit=git_head()))
        if read(REAL/"run.json")["inputs"]!=inputs:
            raise ValueError("实录版本错误")
        items = {s["id"]:s for s in real.load()}
        span = read(real.OUT/"run.json")["span"]
        with ProcessPoolExecutor(workers) as pool:
            for name,row in old.items():
                path = REAL/(name+".npz")
                if path.exists():
                    continue
                front = real.Front(items[name])
                wave,pilots,meta = real.capture(front)
                if any(row[k]!=v for k,v in meta.items()) or len(wave)!=row["frames"]:
                    raise ValueError("同步录波已改变")
                jobs = [pool.submit(receive,BUNDLE,span,meta["noise"],arm,wave,pilots)
                        for arm in p["arms"]]
                bits,d = (np.stack(a) for a in zip(*(j.result() for j in jobs),strict=True))
                tx = np.stack([real.source(front.tx,i,i+1024)[LAYOUT.data]
                               for i in range(real.HEADER,real.HEADER+1024*len(wave),1024)])
                wrong = bits^np.packbits(tx>0,axis=-1)
                validate(d,wrong)
                checks = [sha256(a.tobytes()).hexdigest() for a in bits]
                save(path,dict(wrong=wrong,diag=d,decisions=np.array(checks)))
                print(name,"完成",flush=True)
    if read(REAL/"run.json")["inputs"]!=inputs:
        raise ValueError("实录协议不一致")
    records = {}
    for name,row in old.items():
        path,base = (d/(name+".npz") for d in (REAL,OTHER))
        if digest(base)!=versions[name]["sha256"]:
            raise ValueError("实录参照不符")
        with np.load(path,allow_pickle=False) as f,np.load(base,allow_pickle=False) as g:
            log = f["diag"]
            e = validate(log,f["wrong"])
            if e.shape!=(6,row["frames"]):
                raise ValueError("实录帧长有误")
            for i,j in [(0,0),(3,1)]:
                if (f["decisions"][i]!=g["decisions"][0,j]
                        or not np.array_equal(e[i],g["data"][0,j]["errors"])):
                    raise ValueError("实录判决未复现")
            records[name] = dict(sha256=digest(path),frames=row["frames"],errors=e.sum(1).tolist(),
                                 renewals=log["renewed"].sum(1).tolist())
    return records


def synthetic(p,mode,inputs,workers):
    samples = dev.sources(p)
    if mode=="bank":
        bank(p,inputs,OUT,STORE,samples)
        return
    src = read(OUT/"bank.json")
    rows = src["rows"]
    if src["inputs"]!=inputs or list(rows)!=[row[0] for row in samples]:
        raise ValueError("登记版本或轨迹不对应")
    for (name,_,h,span),seed in zip(samples,p["seeds"],strict=True):
        row = rows[name]
        if (row["source"],row["span"],row["seed"])!=(h,span,seed):
            raise ValueError("输入摘要或轨迹参数错误")
    if mode=="score":
        with ProcessPoolExecutor(workers) as pool:
            for name,track,h,span in samples:
                path = OUT/(name+".npz")
                stim = STORE/path.name
                if digest(stim)!=rows[name]["sha256"] or digest(track)!=h:
                    raise ValueError("刺激或探测来源错误")
                if path.exists():
                    with np.load(path,allow_pickle=False) as f:
                        check({k:f[k] for k in f.files})
                    continue
                with np.load(stim,allow_pickle=False) as f:
                    x,y,z = (f[k] for k in ("tx","signal","noise"))
                aux = delayed(p,np.load(track,allow_pickle=False),x)
                out = replay(pool,p,span,x,y,aux,z)
                check(out)
                save(path,out)
                print(name,"完成",flush=True)
    return summarize(OUT,p,rows)


def run(mode,workers):
    p,inputs = read(PLAN),manifest()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if inputs!=read(LOCK):
        raise ValueError("封存版本错误")
    verify_git([*inputs,*read(first.LOCK),LOCK.relative_to(ROOT).as_posix()])
    if mode in ("real","check-real"):
        dest = REAL
        s = observed(p,mode,inputs,workers)
    else:
        dest = OUT
        s = synthetic(p,mode,inputs,workers)
    if mode=="bank":
        return
    path = dest/"summary.json"
    if inputs!=manifest():
        raise ValueError("运行时发生版本变化")
    if mode in ("score","real"):
        write_json(path,s)
    elif s!=read(path):
        raise ValueError("结果无法复现")
    print(mode,"已验证",flush=True)


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("seal","bank","real","check-real","score","audit"))
    cli.add_argument("--workers",type=int,default=8)
    args = cli.parse_args()
    run(args.mode,args.workers)
