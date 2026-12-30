"""生成 D 与 M 两套配对仿真监督样本。只向前端交付合法接收信息。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import numpy as np

from eme_neural.teacher import teacher
from eme_neural.data import truth
from .common import (CACHE, FIRST, LAYOUT, MODULE, OUT, ORIGINAL_PLAN, PLAN, PR, PROJECTED,
                     REGISTRY, ROOT, SECOND, TRAIN_DAY, check,digest,finish,hashes,read,
                     reserve,save,write)
from .channel import HOP,channels,constants,payload,statistics,transmit


def manifest():
    inputs=hashes([PLAN,ORIGINAL_PLAN,FIRST,PROJECTED,TRAIN_DAY,SECOND/"training.json",
                   MODULE/"common.py",MODULE/"channel.py",MODULE/"teacher.py",
                   ROOT/"eme_modelcase/channel.py",ROOT/"eme_projection/prior.py",
                   ROOT/"eme_neural/data.py",ROOT/"eme_neural/teacher.py",ROOT/"eme_chirp/replay.py",
                   ROOT/"eme_holdout/controls.py"])
    inputs["PR"]=digest(PR)
    return inputs


def pair(job):
    p,i=job
    base=read(ORIGINAL_PLAN)
    frames,acq,first=base["train_frames"],p["acquisition"],p["train_first"]
    seed=p["sim_seed"]+i
    n=(frames+acq)*1024
    span=p["spans"][i%len(p["spans"])]
    a,tx,unit=payload(seed,n)
    nknots=(n+first)//HOP+12
    out={}
    for kind,h in zip(("D","M"),channels(span,nknots,p["rays"],a),strict=True):
        title=kind+f"{i:02}"
        path=CACHE/"training"/(title+".npz")
        desc=statistics(h)
        if not path.exists():
            hn,x,y,noise=transmit(h,first,tx,unit,acq,p["train_snr"])
            known=x[:,LAYOUT.pilots].copy()
            samples=[]
            for v,w in zip(noise,y,strict=True):
                mu,var,prior,hz=teacher(span,float(v),w,known)
                target=np.stack([truth(hn,first+(acq+t)*1024,q) for t,q in enumerate(hz)])
                samples.append((mu,var,prior,hz,target))
            m,v,b,f,g=map(np.stack,zip(*samples,strict=True))
            save(path,mean=m.astype(np.complex64),var=v.astype(np.float32),
                 prior=b.astype(np.float32),target=g.astype(np.complex64),hz=f,noise=noise,seed=seed)
        with np.load(path,allow_pickle=False) as z:
            m,g=z["mean"],z["target"]
            check(m.shape==g.shape==(4,frames,581) and z["seed"]==seed and
                  np.isfinite(m).all() and np.isfinite(g).all() and
                  np.min(z["var"])>=0 and np.min(z["prior"])>0, "训练记录无效")
            mse=np.mean(np.sum(abs(m-g)**2,axis=-1),axis=-1)
        out[title]=dict(sha=digest(path),span=span,sim=seed,channel=desc,mse=mse.tolist())
    return out


def generate(workers):
    p=read(PLAN)
    files=manifest()
    seeds=list(range(p["sim_seed"],p["sim_seed"]+p["n_sim"]))
    name=reserve("training",seeds,files)
    rows={}
    t=monotonic()
    with ProcessPoolExecutor(workers) as pool:
        for i,row in enumerate(pool.map(pair,[(p,i) for i in range(len(seeds))]),1):
            rows.update(row)
            if i%4==0:
                print("完成仿真对",i,round(monotonic()-t,1),flush=True)
    check(len(rows)==2*len(seeds),"配对训练不全")
    write(OUT/"training.json",dict(manifest=files,calibration=constants()[-1],rows=rows))
    finish(REGISTRY,name,"completed","相同散射与激励的两种接收投影训练，按配对复用第二轮初始化。")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--workers",type=int,default=6)
    generate(cli.parse_args().workers)
