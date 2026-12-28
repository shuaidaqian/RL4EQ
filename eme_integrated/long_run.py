"""在既有七段长轨迹上以 PR 先验连续接收一万帧，按完整接收流保存断点。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np

from eme_chirp.replay import propagate
from eme_long import run as original
from eme_age.receiver import receive
from eme_recovery.analysis import sign_tests
from eme_transition.train import (ROOT,LAYOUT,read,digest,git_head,write_json,
                                  verify_git,acquisition_noise,reserve_seeds,finish)
from . import run as core

PLAN = ROOT/"docs/protocols/eme_integrated_long01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
STORE = ROOT/"artifacts"/PLAN.stem


def manifest():
    if core.manifest()!=read(core.LOCK) or original.manifest()!=read(original.LOCK):
        raise ValueError("来源或接收机有变")
    config,old = read(PLAN),read(original.PLAN)
    for k in ("start","stop","first","frames","snrs","acquisition"):
        if config[k]!=old[k]:
            raise ValueError("观测时间规则改变")
    files = [PLAN,core.LOCK,original.LOCK,original.OUT/"bank.json",ROOT/"eme_integrated/long_run.py",
             ROOT/"eme_chirp/replay.py",ROOT/"eme_recovery/analysis.py"]
    return {f.relative_to(ROOT).as_posix():sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for f in files}


def create(p,name,row,seed):
    src = original.TRACKS/(name+".npy")
    if digest(src)!=row["source"]:
        raise ValueError("复轨迹摘要不符")
    h = np.load(src,mmap_mode="r",allow_pickle=False)
    if h.shape!=(20600,581) or not np.isfinite(h).all():
        raise ValueError("长轨迹维数不符")
    size = (p["acquisition"]+p["frames"])*1024
    rng = np.random.default_rng(seed)
    tx = rng.choice([-1.,1.],size+580)
    sigma = np.sqrt((abs(h)**2).sum(1).mean())
    signal = propagate(h/sigma,p["first"],tx)
    noise = (rng.standard_normal(size)+1j*rng.standard_normal(size))/np.sqrt(2.)
    path = STORE/(name+".npz")
    with path.open("xb") as f:
        np.savez(f,tx=tx[580:],signal=signal,noise=noise)
    return dict(row,seed=seed,sha256=digest(path))


def bank(p,inputs,src):
    if STORE.exists() or OUT.exists() or len(src)!=len(p["seeds"]):
        raise ValueError("重复登记或数量不一致")
    name = p["experiment"]
    registry = reserve_seeds(ROOT,experiment=name,seeds=p["seeds"],purpose=p["purpose"],
                             details=dict(commit=git_head(),inputs=inputs))
    try:
        STORE.mkdir()
        OUT.mkdir()
        rows = {}
        for (k,row),seed in zip(src.items(),p["seeds"],strict=True):
            rows[k] = create(p,k,row,seed)
            print(k,"输入就绪",flush=True)
        write_json(OUT/"bank.json",dict(commit=git_head(),inputs=inputs,rows=rows))
    except BaseException as ex:
        finish(registry,name,"failed",repr(ex))
        raise
    finish(registry,name,"completed","七段连续接收的输入摘要已固定")


def stream(dest,sig,span,noise,arm,source,known):
    y,p = (np.load(f,mmap_mode="r",allow_pickle=False) for f in (source,known))
    bits,hz,r = receive(core.PR,span,noise,arm,y,p)
    core.trained.save(dest,bits=bits,hz=hz,residual=r,signature=sig)


def validate(d):
    w,h,r,n = (d[k] for k in ("wrong","hz","residual","noise"))
    if (w.shape!=(4,2,10000,96) or w.dtype!=np.uint8 or h.shape!=w.shape[:-1]
            or r.shape!=(4,2) or n.shape!=(4,) or not (r.min()>=0 and r.max()<=1.05e-5)
            or n.min()<=0 or not all(np.isfinite(a).all() for a in (n,h,r))
            or not np.array_equal(w[:,0,:2],w[:,1,:2])
            or not np.array_equal(h[:,0,:2],h[:,1,:2])):
        raise ValueError("连续判决不合格")
    return np.unpackbits(w,axis=-1).sum(-1,dtype=np.int32)


def collect(p,pool,inputs,name,row):
    path = STORE/(name+".npz")
    target = OUT/path.name
    if digest(path)!=row["sha256"]:
        raise ValueError("长流输入已变")
    if target.exists():
        with np.load(target,allow_pickle=False) as f:
            validate(f)
        return
    with np.load(path,allow_pickle=False) as f:
        x,y,z = (f[k] for k in ("tx","signal","noise"))
    offset = p["acquisition"]*1024
    tx = x[offset:].reshape(-1,1024)
    cache = STORE/"outputs"/name
    cache.mkdir(parents=True,exist_ok=True)
    signature = json.dumps([inputs,row],sort_keys=True)
    jobs,results,est = [],[],[]
    with TemporaryDirectory(dir=STORE) as root:
        pilots = Path(root)/"pilots.npy"
        np.save(pilots,tx[:,LAYOUT.pilots],allow_pickle=False)
        for i,db in enumerate(p["snrs"]):
            u = y+10**(-db/20.)*z
            n = acquisition_noise(x[:2560],u[:2560],581)
            est.append(n)
            wave = Path(root)/f"y{i}.npy"
            np.save(wave,u[offset:].reshape(-1,1024),allow_pickle=False)
            del u
            for arm in p["arms"]:
                dest = cache/f"{db}_{arm}.npz"
                sig = sha256(f"{signature}/{db}/{arm}".encode()).hexdigest()
                results.append((dest,sig))
                if not dest.exists():
                    jobs.append(pool.submit(stream,dest,sig,row["span"],n,arm,wave,pilots))
        for job in jobs:
            job.result()
    bits,hz,res = [],[],[]
    for dest,sig in results:
        with np.load(dest,allow_pickle=False) as f:
            if f["signature"].item()!=sig:
                raise ValueError("长流缓存来自其他版本")
            bits.append(f["bits"])
            hz.append(f["hz"])
            res.append(f["residual"])
    truth = np.packbits(tx[:,LAYOUT.data]>0,axis=-1)
    d = dict(wrong=np.stack(bits).reshape(4,2,10000,96)^truth,noise=np.array(est),
             hz=np.stack(hz).reshape(4,2,10000),residual=np.array(res).reshape(4,2))
    validate(d)
    core.trained.save(target,**d)
    print(name,"已完成",flush=True)


def metrics(e):
    if e.ndim!=4 or e.shape[1:]!=(4,2,10000):
        raise ValueError("需要逐条四档一万帧")
    gap = e[:,:,1]-e[:,:,0]
    late = gap[...,5000:].mean((1,2))
    return dict(late=late/768,growth=(late-gap[...,2:5].mean((1,2)))/768,
                own=(e[:,:,0,:5].mean((1,2))-e[:,:,0,5000:].mean((1,2)))/768,
                sustained=gap.reshape(len(e),4,10,1000).mean((1,3)).min(1)/768)


def summary(rows):
    archive,data = {},[]
    for k in rows:
        path = OUT/(k+".npz")
        with np.load(path,allow_pickle=False) as f:
            e = validate(f)
            archive[k] = dict(sha256=digest(path),noise=f["noise"].tolist(),
                              errors=e.sum(-1).tolist(),max_residual=float(f["residual"].max()))
        data.append(e)
    e = np.stack(data)
    tests = sign_tests(metrics(e),np.array([k[:8] for k in rows]))
    return dict(rows=archive,tests=tests,bits_per_arm=int(e.size*768//2),
                ber=(e.mean((0,1,3))/768).tolist(),
                by_snr=(e.mean((0,3))/768).tolist(),
                late=(e[...,5000:].mean((0,3))/768).tolist(),
                by_thousand=(e.reshape(len(e),4,2,10,1000).mean((0,4))/768).tolist())


def run(mode,workers):
    p,inputs = read(PLAN),manifest()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if read(LOCK)!=inputs:
        raise ValueError("版本变化")
    verify_git([*inputs,*read(core.LOCK),LOCK.relative_to(ROOT).as_posix()])
    src = original.sources()
    old = read(original.OUT/"bank.json")["rows"]
    if (len(src)!=7 or list(src)!=list(old)
            or any(v["source"]!=old[k]["source"] for k,v in src.items())):
        raise ValueError("七段长时来源变动")
    if mode=="bank":
        bank(p,inputs,src)
        return
    saved = read(OUT/"bank.json")
    rows = saved["rows"]
    if saved["inputs"]!=inputs or list(rows)!=list(src):
        raise ValueError("长流输入版本变化")
    for k,seed in zip(src,p["seeds"],strict=True):
        if rows[k]["seed"]!=seed or any(rows[k][t]!=v for t,v in src[k].items()):
            raise ValueError("输入和已登记信息不一致")
    if mode=="score":
        with ProcessPoolExecutor(workers) as pool:
            for k,row in rows.items():
                collect(p,pool,inputs,k,row)
    result = summary(rows)
    if manifest()!=inputs:
        raise ValueError("运行期间版本改变")
    if mode=="score":
        write_json(OUT/"summary.json",result)
    elif result!=read(OUT/"summary.json"):
        raise ValueError("无法复算连续接收指标")
    print(mode,"已验证")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("seal","bank","score","audit"))
    cli.add_argument("--workers",type=int,default=4)
    args = cli.parse_args()
    run(args.mode,args.workers)
