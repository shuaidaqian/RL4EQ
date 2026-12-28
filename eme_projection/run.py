"""受约束的 100 单元接收先验，在实录与公开探测的两批固定轨迹上检验。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_age import replicate as tracks
from eme_age.receiver import receive
from eme_modelcase.channel import ORIGINAL
from eme_transition import real,benchmark as dev
from eme_transition.train import (ROOT,LAYOUT,bank,digest,git_head,read,verify_git,
                                  write_json,acquisition_noise)
from lunar_transition import Offline
from .analysis import validate,summarize
from .prior import fit

PLAN = ROOT/"docs/protocols/eme_projection01.json"
LOCK = PLAN.with_suffix(".lock.json")
FIT = ROOT/"docs/results/eme_projection_fit01"
REAL = ROOT/"docs/results/eme_projection_real01"
OUT = ROOT/"docs/results"/PLAN.stem
STORE = ROOT/"artifacts"/PLAN.stem
SWITCH = ROOT/"docs/results/eme_switch_real01"


def manifest(p,seal=False):
    if tracks.manifest(read(tracks.PLAN))!=read(tracks.LOCK):
        raise ValueError("原模型或来源有变")
    models,stats = fit()
    if list(models)!=p["arms"]:
        raise ValueError("先验顺序错误")
    files = [PLAN,ORIGINAL,tracks.LOCK,ROOT/"eme_modelcase/channel.py",
             ROOT/"eme_holdout/controls.py",ROOT/"eme_transition/real.py",ROOT/"eme_stream/replay.py",
             ROOT/"eme_stockert/front.py",ROOT/"eme_stockert/acquire.py",real.OUT/"summary.json",
             real.OUT/"run.json",SWITCH/"summary.json",*sorted((ROOT/"eme_projection").glob("*.py"))]
    if seal:
        FIT.mkdir(exist_ok=True)
        write_json(FIT/"summary.json",stats)
    if read(FIT/"summary.json")!=stats:
        raise ValueError("训练日矩发生变化")
    files.append(FIT/"summary.json")
    names = {}
    for key,v in models.items():
        path = FIT/(key+".npz")
        if seal and not path.exists():
            v.save(path)
        loaded = Offline.load(path)
        if (not np.array_equal(loaded.mass,v.mass)
                or any(getattr(loaded,t)!=getattr(v,t) for t in ("centers","alpha","discount"))):
            raise ValueError("封存接收参数与推导不符")
        names[path.relative_to(ROOT).as_posix()] = digest(path)
    for f in files:
        names[f.relative_to(ROOT).as_posix()] = sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    return names


def save(path,**d):
    tmp = path.with_suffix(".pending")
    with tmp.open("wb") as f:
        np.savez_compressed(f,**d)
    tmp.rename(path)


def submit(pool,p,span,noise,y,known):
    return [pool.submit(receive,FIT/(k+".npz"),span,noise,"joint",y,known) for k in p["arms"]]


def measured(p,inputs,mode,workers):
    original = read(real.OUT/"summary.json")
    prior = read(SWITCH/"summary.json")["rows"]
    if mode=="real":
        REAL.mkdir(exist_ok=True)
        if not (REAL/"run.json").exists():
            write_json(REAL/"run.json",dict(inputs=inputs,commit=git_head()))
        if read(REAL/"run.json")["inputs"]!=inputs:
            raise ValueError("实录版本改变")
        records = {r["id"]:r for r in real.load()}
        span = read(real.OUT/"run.json")["span"]
        with ProcessPoolExecutor(workers) as pool:
            for name,row in original.items():
                path = REAL/(name+".npz")
                if path.exists():
                    continue
                front = real.Front(records[name])
                y,known,meta = real.capture(front)
                if len(y)!=row["frames"] or any(row[k]!=v for k,v in meta.items()):
                    raise ValueError("原始波形捕获不一致")
                jobs = submit(pool,p,span,meta["noise"],y,known)
                bits,hz,r = (np.stack(g) for g in zip(*(job.result() for job in jobs),strict=True))
                x = np.stack([real.source(front.tx,i,i+1024)[LAYOUT.data] for i in
                              range(real.HEADER,real.HEADER+len(y)*1024,1024)])
                save(path,wrong=bits^np.packbits(x>0,axis=-1),hz=hz,residual=r,
                     decisions=np.array([sha256(v.tobytes()).hexdigest() for v in bits]))
                print(name,"完成",flush=True)
    if read(REAL/"run.json")["inputs"]!=inputs:
        raise ValueError("录波版本有变")
    rows = {}
    for name,row in original.items():
        path,ref = (folder/(name+".npz") for folder in (REAL,SWITCH))
        if digest(ref)!=prior[name]["sha256"]:
            raise ValueError("参照文件有变")
        with np.load(path,allow_pickle=False) as f,np.load(ref,allow_pickle=False) as g:
            e = np.unpackbits(f["wrong"],axis=-1).sum(-1,dtype=np.int64)
            if (e.shape!=(8,row["frames"]) or f["decisions"][0]!=g["decisions"][0,0]
                    or not np.array_equal(e[0],g["data"][0,0]["errors"])
                    or not np.isfinite(f["hz"]).all() or not np.all((f["residual"]>=0)&(f["residual"]<=1.05e-5))):
                raise ValueError("原始接收结果有误")
            rows[name] = dict(sha256=digest(path),frames=row["frames"],errors=e.sum(-1).tolist())
    return rows


def score(pool,p,span,tx,clean,unit):
    m = p["acquisition"]
    x = tx.reshape(-1,1024)[m:]
    if len(x)!=p["frames"] or tx.shape!=clean.shape or tx.shape!=unit.shape:
        raise ValueError("输入不匹配")
    known = x[:,LAYOUT.pilots].copy()
    parts,noise = [],[]
    for db in p["snrs"]:
        y = clean+10**(-db/20.)*unit
        n = acquisition_noise(tx[:2560],y[:2560],581)
        noise.append(n)
        wave = y.reshape(-1,1024)[m:]
        jobs = []
        for i,j in p["windows"]:
            jobs.extend(submit(pool,p,span,n,wave[i:j].copy(),known[i:j].copy()))
        parts.extend(job.result() for job in jobs)
    bits,hz,r = (np.stack(g) for g in zip(*parts,strict=True))
    truth = np.stack([x[i:j,LAYOUT.data] for i,j in p["windows"]])
    ref = np.packbits(truth>0,axis=-1)
    dims = (4,2,len(p["arms"]))
    d = dict(noise=np.array(noise),wrong=bits.reshape(*dims,96,96)^ref[None,:,None],
             hz=hz.reshape(*dims,96),residual=r.reshape(dims))
    validate(d)
    return d


def synthetic(p,inputs,mode,workers):
    samples = dev.sources(p)+tracks.sources()
    if len(samples)!=76 or len({r[2] for r in samples})!=76 or len({r[0] for r in samples})!=76:
        raise ValueError("复轨迹重复或缺失")
    if mode=="bank":
        bank(p,inputs,OUT,STORE,samples)
        return
    data = read(OUT/"bank.json")
    rows = data["rows"]
    if data["inputs"]!=inputs or list(rows)!=[s[0] for s in samples]:
        raise ValueError("生成顺序不同")
    for (name,_,src,span),seed in zip(samples,p["seeds"],strict=True):
        if (rows[name]["seed"],rows[name]["source"],rows[name]["span"])!=(seed,src,span):
            raise ValueError("载荷、来源或展宽有变")
    if mode=="score":
        with ProcessPoolExecutor(workers) as pool:
            for name,row in rows.items():
                dest = OUT/(name+".npz")
                stim = STORE/dest.name
                if digest(stim)!=row["sha256"]:
                    raise ValueError("刺激不符")
                if dest.exists():
                    with np.load(dest,allow_pickle=False) as f:
                        validate(f)
                    continue
                with np.load(stim,allow_pickle=False) as f:
                    d = score(pool,p,row["span"],f["tx"],f["signal"],f["noise"])
                save(dest,**d)
                print(name,"完成",flush=True)
    return summarize(OUT,p,rows)


def run(mode,workers):
    p = read(PLAN)
    inputs = manifest(p,mode=="seal")
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if read(LOCK)!=inputs:
        raise ValueError("版本变化")
    verify_git([*inputs,LOCK.relative_to(ROOT).as_posix()])
    if mode in ("real","check-real"):
        path,s = REAL/"summary.json",measured(p,inputs,mode,workers)
    else:
        path,s = OUT/"summary.json",synthetic(p,inputs,mode,workers)
    if mode=="bank":
        return
    if inputs!=manifest(p):
        raise ValueError("运行期间版本变化")
    if mode in ("real","score"):
        write_json(path,s)
    elif s!=read(path):
        raise ValueError("统计无法复现")
    print(mode,"已核验")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("seal","real","check-real","bank","score","audit"))
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    run(args.mode,args.workers)
