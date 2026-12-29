"""复用原来的两条归档输入，在交卷后独立定位自然衰落段的误码。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np
from scipy.special import ndtr

from eme_chirp.replay import HOP,OFFSETS,WEIGHTS
from eme_innovation import run as variants
from eme_innovation.receiver import receive
from eme_transition.train import ROOT,LAYOUT,read,write_json,verify_git,git_head,digest
from . import run as core

PLAN = ROOT/"docs/protocols/eme_event_replay01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem


def manifest():
    if core.manifest()!=read(core.LOCK) or variants.manifest()!=read(variants.LOCK):
        raise ValueError("主方法或判别版本变化")
    paths = [PLAN,core.LOCK,variants.LOCK,core.OUT/"bank.json",core.OUT/"summary.json",
             ROOT/"eme_chirp/replay.py",ROOT/"eme_integrated/event.py"]
    return {f.relative_to(ROOT).as_posix():sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for f in paths}


def columns(h):
    """每个发射位到当帧尾为止的列能量。h[n,l] 是样本 n 对延时 l 的系数。"""
    size,taps = h.shape
    out = np.zeros(size)
    for j in range(min(taps,size)):
        out[:size-j] += abs(h[j:,j])**2
    return out


def bound(energy,noises):
    """圆复高斯的总方差为 noises，实部单维方差为它的一半。"""
    if (not np.isfinite(energy).all() or not np.isfinite(noises).all()
            or energy.min()<0 or noises.min()<=0):
        raise ValueError("能量、方差非法")
    return ndtr(-np.sqrt(2.*energy[None,:]/noises[:,None])).mean(1)


def instant(h,t,n):
    block,skip = divmod(t,HOP)
    num = (skip+n+HOP-1)//HOP
    idx = block+np.arange(num)[:,None]+OFFSETS
    if idx.min()<0 or idx.max()>=len(h):
        raise ValueError("缺失插值边界")
    return (WEIGHTS.T@h[idx]).reshape(-1,h.shape[1])[skip:skip+n]


def reference(h,tx,y,p):
    # 评分专用。单独逐符号重建干净输出，检查时变卷积行列、符号偏移和归一化。
    h = h/np.sqrt((abs(h)**2).sum(1).mean())
    sigma2 = 10.**(-np.array(p["levels"])/10.)
    src = read(core.PLAN)
    records = np.empty((len(sigma2),p["blocks"]*p["length"]))
    power = np.empty(records.shape[1])
    error = 0.
    for k in range(len(power)):
        t = (src["acquisition"]+k)*1024
        a = instant(h,src["first"]+t,1024)
        x = np.lib.stride_tricks.sliding_window_view(tx[t-580:t+1024],581)[:,::-1]
        u = np.einsum("nt,nt->n",a,x)
        error = max(error,float(abs(u-y[t:t+1024]).max()))
        energy = columns(a)[LAYOUT.data]
        power[k] = energy.mean()
        records[:,k] = bound(energy,sigma2)
    if error>1e-9:
        raise ValueError("独立逐符号卷积未复现输入")
    return records,power,error


def replay(pool,p,row,tx,signal,unit,noise):
    # 不传轨迹、辅助能量、标签或真实噪声方差到工作进程。
    size = (p["blocks"],p["length"],1024)
    start = read(core.PLAN)["acquisition"]*1024
    x = tx[start:].reshape(size)
    pilots = x[:,:,LAYOUT.pilots].copy()
    outputs = []
    for db,n in zip(p["levels"],noise,strict=True):
        wave = (signal[start:]+unit[start:]*10**(-db/20.)).reshape(size)
        jobs = [pool.submit(receive,core.PR,row["span"],n,arm,frames,known)
                for frames,known in zip(wave,pilots,strict=True) for arm in p["arms"]]
        outputs.extend(job.result() for job in jobs)
    bits,diag = (np.stack(z) for z in zip(*outputs,strict=True))
    ref = np.packbits(x[:,:,LAYOUT.data]>0,axis=-1)
    shape = (len(noise),size[0],len(p["arms"]),size[1])
    return bits.reshape(*shape,96)^ref[None,:,None],diag.reshape(shape)


def collect(pool,p,src):
    original = read(core.OUT/"summary.json")["rows"]
    bank = read(core.OUT/"bank.json")["rows"]
    for k,path in src.items():
        dest = OUT/(k+".npz")
        if dest.exists():
            continue
        stim,old = core.STORE/dest.name,core.OUT/dest.name
        row = bank[k]
        if (digest(path)!=row["source"] or digest(stim)!=row["sha256"]
                or digest(old)!=original[k]["sha256"]):
            raise ValueError("原刺激、判决或轨迹发生变化")
        with np.load(stim,allow_pickle=False) as f:
            tx,y,n = (f[t] for t in ("tx","signal","noise"))
        wrong,diag = replay(pool,p,row,tx,y,n,original[k]["noise"])
        with np.load(old,allow_pickle=False) as f:
            if not np.array_equal(wrong[:,:,0],f["wrong"][:,:,0,:64]):
                raise ValueError("未逐位复现校准百径主方法")
        oracle,power,err = reference(np.load(path,allow_pickle=False),tx,y,p)
        core.trained.save(dest,wrong=wrong,diag=diag,oracle=oracle,power=power,error=err)
        print(k,"完成",flush=True)


def summary(p):
    out = {}
    for k in p["stamps"]:
        path = OUT/(k+".npz")
        with np.load(path,allow_pickle=False) as f,np.load(core.OUT/path.name,allow_pickle=False) as old:
            w,d = f["wrong"],f["diag"]
            o = f["oracle"].reshape(4,15,64)
            if (w.shape!=(4,15,6,64,96) or not np.array_equal(w[:,:,0],old["wrong"][:,:,0,:64])
                    or not np.all((o>=0)&(o<=.5)) or not np.all(np.diff(o,axis=0)<=1e-15)
                    or f["error"]>1e-9 or not np.isfinite(f["power"]).all()
                    or not np.all((d["residual"]>=0)&(d["residual"]<=1.05e-5))):
                raise ValueError("诊断回放无效")
            e = np.unpackbits(w,axis=-1).sum(-1,dtype=np.int64)
            rec = dict(sha256=digest(path),convolution_error=float(f["error"]),
                       triggers=d["renewed"].sum((1,3)).tolist())
            for name,slice_ in (("all",slice(None)),("early",slice(5)),("late",slice(-5,None))):
                rec[name] = dict(errors=e[...,slice_].sum((1,3)).tolist(),
                                 bound=o[...,slice_].mean((1,2)).tolist())
            rec["last_block"] = e[:,-1].sum(-1).tolist()
            out[k] = rec
    return out


def run(mode,workers):
    p,inputs = read(PLAN),manifest()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if inputs!=read(LOCK):
        raise ValueError("版本变化")
    verify_git([*inputs,LOCK.relative_to(ROOT).as_posix()])
    src = {k:path for k,path,_,_ in core.dev.sources(read(core.PLAN)) if k.startswith(p["date"])}
    if list(src)!=p["stamps"] or p["arms"]!=read(variants.PLAN)["arms"]:
        raise ValueError("来源或候选不符")
    if mode=="score":
        OUT.mkdir(exist_ok=True)
        if not (OUT/"run.json").exists():
            write_json(OUT/"run.json",dict(inputs=inputs,commit=git_head()))
        if read(OUT/"run.json")["inputs"]!=inputs:
            raise ValueError("先前回放版本不同")
        with ProcessPoolExecutor(workers) as pool:
            collect(pool,p,src)
    if read(OUT/"run.json")["inputs"]!=inputs or manifest()!=inputs:
        raise ValueError("版本不同")
    s = summary(p)
    if mode=="score":
        write_json(OUT/"summary.json",s)
    elif read(OUT/"summary.json")!=s:
        raise ValueError("回放统计不一致")
    print(mode,"已验证")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("seal","score","audit"))
    cli.add_argument("--workers",type=int,default=2)
    args = cli.parse_args()
    run(args.mode,args.workers)
