"""配对连续回放。每条流只启动一次，未干预参照共用既有万帧实验的前缀。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from eme_age.receiver import receive as history
from eme_chirp.replay import propagate
from eme_integrated import long_run as original
from eme_transition.train import ROOT,LAYOUT,read,write_json,digest,git_head,verify_git,acquisition_noise
from . import guard_input as prep
from .events import schedule,apply
from .guard import threshold,choose
from .receiver import receive

PLAN = ROOT/"docs/protocols/eme_gain_stream01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
CACHE = ROOT/"artifacts"/PLAN.stem
SAVE = prep.old.main.trained.save
PR = prep.old.main.PR
N = 2048
ARMS = ["joint","anchor","sp","power","pilot","guard_power","guard_pilot"]


def manifest():
    if prep.manifest()!=read(prep.LOCK) or original.manifest()!=read(original.LOCK):
        raise ValueError("持续接收或基础输入的版本已变")
    p = read(PLAN)
    if p["arms"]!=ARMS or p["frames"]!=N or p["source"]!=original.OUT.name:
        raise ValueError("接收条件不符")
    files = [PLAN,prep.LOCK,prep.PARAM,prep.FIT,original.PLAN,original.LOCK,original.OUT/"bank.json",
             original.OUT/"summary.json",ROOT/"eme_gain/events.py",ROOT/"eme_gain/stream_run.py"]
    return {q.relative_to(ROOT).as_posix():sha256(q.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for q in files}


def inputs(name,row,plan,idx):
    path = original.STORE/(name+".npz")
    track = original.original.TRACKS/(name+".npy")
    target = original.OUT/path.name
    if (digest(path)!=row["sha256"] or digest(track)!=row["source"]
            or digest(target)!=read(original.OUT/"summary.json")["rows"][name]["sha256"]):
        raise ValueError("轨迹、载荷或未干预判决变化")
    first = plan["acquisition"]*1024
    stop = first+N*1024
    with np.load(path,allow_pickle=False) as f:
        x,y,z = (f[k][:stop].copy() for k in ("tx","signal","noise"))
    h = np.load(track,mmap_mode="r",allow_pickle=False)
    start = read(original.PLAN)["first"]+plan["lag_symbols"]
    # 缺失的 580 个更早符号只影响捕获区，任何切换都发生在其后。
    alt = propagate(h/np.sqrt((abs(h)**2).sum(1).mean()),start,np.pad(x,(580,0)))
    base = y[first:].reshape(N,1024)
    changed = apply(base,alt[first:].reshape(N,1024),plan,idx)
    with np.load(target,allow_pickle=False) as f:
        estimates = f["noise"]
    for i,db in enumerate(plan["snrs"]):
        v = acquisition_noise(x[:2560],y[:2560]+10**(-db/20.)*z[:2560],581)
        if not np.isclose(v,estimates[i],rtol=1.e-12,atol=1.e-14):
            raise ValueError("估噪未复现")
    return x[first:].reshape(N,1024),base,changed,z[first:].reshape(N,1024),estimates


def worker(wave,pilots,arm,span,noise,scale,dest,sig):
    y,p = (np.load(v,allow_pickle=False,mmap_mode="r") for v in (wave,pilots))
    if arm in ("joint","anchor"):
        b,hz,r = history(PR,span,noise,arm,y,p)
    else:
        b,d = receive(PR,span,noise,(scale,arm),y,p)
        hz,r = d["hz"],d["residual"].max()
    if b.shape!=(N,96) or not np.isfinite(hz).all() or not 0<=r<=1.05e-5:
        raise ValueError("连续接收输出无效")
    SAVE(dest,bits=b,signature=sig,residual=r)


def collect(plan,pool,name,row,idx,files):
    cache = CACHE/name
    cache.mkdir(parents=True,exist_ok=True)
    fit,scale = read(prep.FIT),read(prep.PARAM)["log_rms"]
    x,a,b,z,noise = inputs(name,row,plan,idx)
    flags = np.empty((2,4,N),bool)
    power = np.empty(flags.shape)
    hashes = np.empty((2,4),dtype="U64")
    tasks,results = [],[]
    # 工作进程只接收单个条件的接收波形和已知导频。干预时刻由上层生成器掌握。
    with TemporaryDirectory(dir=CACHE) as temp:
        known = Path(temp)/"known.npy"
        np.save(known,x[:,LAYOUT.pilots],allow_pickle=False)
        pilots = digest(known)
        for j,signal in enumerate((a,b)):
            for i,db in enumerate(plan["snrs"]):
                wave = Path(temp)/f"y{j}_{i}.npy"
                y = signal+10**(-db/20.)*z
                np.save(wave,y,allow_pickle=False)
                hashes[j,i] = digest(wave)
                limit = threshold(noise[i],fit["centers"],fit["limits"])
                power[j,i],flags[j,i] = choose(y,limit)
                for k in range(2 if j==0 else 0,5):
                    arm = ARMS[k]
                    key = f"{j}_{i}_{arm}"
                    dest = cache/(key+".npz")
                    params = (key,files,hashes[j,i],pilots,float(noise[i]),row["span"])
                    sig = sha256(str(params).encode()).hexdigest()
                    results.append(((j,i,k),dest,sig))
                    if not dest.exists():
                        tasks.append(pool.submit(worker,wave,known,arm,row["span"],noise[i],scale,dest,sig))
        for task in tasks:
            task.result()
    # 两类输入的所有任务完成后才读取评分位和已有的误码记录。
    ref = np.packbits(x[:,LAYOUT.data]>0,axis=-1)
    wrong = np.empty((2,4,7,N,96),np.uint8)
    residuals = np.zeros((2,4,5))
    with np.load(original.OUT/(name+".npz"),allow_pickle=False) as f:
        wrong[0,:,:2] = f["wrong"][:,:,:N]
        residuals[0,:,:2] = f["residual"]
    for key,path,sig in results:
        with np.load(path,allow_pickle=False) as f:
            if f["signature"].item()!=sig or f["bits"].shape!=(N,96) or f["bits"].dtype!=np.uint8:
                raise ValueError("缓存签名或判决异常")
            wrong[key] = f["bits"]^ref
            residuals[key] = f["residual"]
    wrong[:,:,5:] = np.where(flags[:,:,None,:,None],wrong[:,:,3:5],wrong[:,:,2:3])
    SAVE(OUT/(name+".npz"),wrong=wrong,logp=power,active=flags,noise=noise,hashes=hashes,
         residual=residuals,pilots=pilots)


def validate(f):
    w,g,v,n,r = (f[k] for k in ("wrong","active","logp","noise","residual"))
    if (w.dtype!=np.uint8 or w.shape!=(2,4,7,N,96) or g.shape!=(2,4,N) or g.dtype!=bool
            or v.shape!=g.shape or n.shape!=(4,) or n.min()<=0 or r.shape!=(2,4,5)
            or not all(np.isfinite(a).all() for a in (v,n,r)) or not 0<=r.min()<=r.max()<=1.05e-5
            or not np.array_equal(w[0,:,:,:32],w[1,:,:,:32])
            or not np.array_equal(w[:,:,0,:2],w[:,:,1,:2])
            or not np.array_equal(g[0,:,:32],g[1,:,:32]) or g[...,0].any()
            or not np.array_equal(w[:,:,5:],np.where(g[:,:,None,:,None],w[:,:,3:5],w[:,:,2:3]))):
        raise ValueError("误码、接收条件或初始一致性不符")
    e = np.unpackbits(w,axis=-1).sum(-1,dtype=np.int32)
    flips = np.unpackbits(w[0]^w[1],axis=-1).sum(-1,dtype=np.int32)
    return e,flips,g


def window(e,f,g,ix):
    err = e[...,ix].sum(-1,dtype=np.int64)
    return dict(errors=err.sum(1).tolist(),bits=len(ix)*4*768,
                by_snr=err.tolist(),flips=f[...,ix].sum((0,2),dtype=np.int64).tolist(),
                active=g[...,ix].sum((1,2)).tolist())


def summary(p,rows):
    data,groups = {},{}
    for j,name in enumerate(rows):
        path = OUT/(name+".npz")
        with np.load(path,allow_pickle=False) as f:
            e,flips,g = validate(f)
        windows = dict(all=window(e,flips,g,np.arange(N)))
        for kind in p["types"]:
            t = [r["frame"] for r in schedule(p,j) if r["kind"]==kind]
            for tag,i,h in [("early",0,16),("return",9,16),("late",16,32)]:
                ix = np.concatenate([a+np.arange(i,h) for a in t])
                windows[kind+"_"+tag] = window(e,flips,g,ix)
        data[name] = dict(sha256=digest(path),events=schedule(p,j),windows=windows)
    for tag in next(iter(data.values()))["windows"]:
        bunch = [d["windows"][tag] for d in data.values()]
        groups[tag] = {k:np.sum([v[k] for v in bunch],axis=0).tolist() for k in bunch[0]}
    return dict(rows=data,groups=groups,arms=p["arms"])


def run(mode,workers):
    files = manifest()
    if mode=="seal":
        write_json(LOCK,files)
        return
    if files!=read(LOCK):
        raise ValueError("封存版本不同")
    verify_git([*files,LOCK.relative_to(ROOT).as_posix()])
    p = read(PLAN)
    src = read(original.OUT/"bank.json")
    if src["inputs"]!=read(original.LOCK) or len(src["rows"])!=7:
        raise ValueError("七条来源不符")
    rows = src["rows"]
    if mode=="score":
        OUT.mkdir(exist_ok=True)
        if not (OUT/"run.json").exists():
            write_json(OUT/"run.json",dict(commit=git_head(),inputs=files))
        if read(OUT/"run.json")["inputs"]!=files:
            raise ValueError("已有输出版本不同")
        with ProcessPoolExecutor(workers) as pool:
            for j,(name,row) in enumerate(rows.items()):
                if not (OUT/(name+".npz")).exists():
                    collect(p,pool,name,row,j,files)
                    print(name,"完成",flush=True)
    if read(OUT/"run.json")["inputs"]!=files or manifest()!=files:
        raise ValueError("运行前后版本不符")
    report = summary(p,rows)
    if mode=="score":
        write_json(OUT/"summary.json",report)
    elif read(OUT/"summary.json")!=report:
        raise ValueError("归档结果不一致")
    print(mode,"完成")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("seal","score","audit"))
    cli.add_argument("--workers",type=int,default=8)
    args = cli.parse_args()
    run(args.mode,args.workers)
