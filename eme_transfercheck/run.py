"""读入已冻结的第二轮和连续万帧刺激。拒绝在逐位或逐帧基线不一致时比较。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
import numpy as np

from eme_neural.data import LAYOUT, acquisition_noise, waveform
from eme_neural.run import binary_hash, fingerprint, LOCK as PRIOR_LOCK, archive, real
from .common import (ARCHIVE, CACHE, OUT, PLAN, PREV, LONG, ROOT, SECOND, STUDY, write,
                     read, check, digest, save, hashes, head)
from .receive import process, parameters

LOCK=OUT/"receive.lock.json"
ADD=("A","BR","CR","F")


def manifest():
    p=read(PLAN)
    check(fingerprint()==read(PRIOR_LOCK)["files"],"二轮程序或权重改变")
    check(p["short_arms"]==read(STUDY)["arms"]+list(ADD[1:]),"短流顺序错误")
    check(read(LONG)["arms"]==["joint","anchor"],"万帧基线顺序错误")
    parameters(ADD)
    parameters(tuple(p["long_arms"]))
    src=[PLAN,STUDY,LONG,PRIOR_LOCK,PREV/"bank.json",PREV/"summary.json",
         SECOND/"summary.json",SECOND/"fit.json",OUT/"fit.json",OUT/"fit.lock.json",
         *sorted((ROOT/"eme_transfercheck").glob("*.py"))]
    return hashes(src)


def incorrect(bits,x):
    return bits^np.packbits(x[:,LAYOUT.data]>0,axis=-1)


def verify_short(results,x,group,k):
    b,h,r=zip(*results,strict=True)
    wrong=incorrect(np.stack(b),x)
    path=SECOND/group/(k+".npz")
    ref=read(SECOND/"summary.json")["rows"][group][k]
    check(digest(path)==ref["sha256"],"二轮逐位来源变更")
    with np.load(path,allow_pickle=False) as z:
        check(np.array_equal(wrong[:,0],z["wrong"][:,0]) and
              np.array_equal(np.stack(h),z["hz"]), "短流 A 判决或频率改变")
        signature=binary_hash(z["wrong"][:,0])
    save(OUT/group/path.name,wrong=wrong[:,1:],residual=np.array(r),
         baseline=signature,hz=binary_hash(np.stack(h)))


def schedule_short(pool,item):
    k=item["id"]
    if (OUT/"trace"/(k+".npz")).exists():
        return None
    _,x,y,n=waveform(item,read(STUDY))
    pilots=x[:,LAYOUT.pilots].copy()
    with np.load(SECOND/"trace"/(k+".npz"),allow_pickle=False) as f:
        check(f["wave"]==binary_hash(y) and f["pilot"]==binary_hash(pilots)
              and f["tx"]==binary_hash(x) and np.array_equal(n,f["noise"]),
              "配对刺激未复现")
    return x,[pool.submit(process,item["span"],float(v),ADD,u.copy(),pilots.copy())
              for v,u in zip(n,y,strict=True)]


def short_run(pool,t):
    items=read(PRIOR_LOCK)["items"]
    for i in range(0,len(items),2):
        jobs=[(r["id"],schedule_short(pool,r)) for r in items[i:i+2]]
        for k,task in jobs:
            if task is not None:
                x,results=task
                verify_short([j.result() for j in results],x,"trace",k)
        print("short",i+len(jobs),round(monotonic()-t,1),flush=True)
    archive.ARCHIVE=ARCHIVE/"stockert"
    catalog={r["id"]:r for r in real.load()}
    span=read(real.OUT/"run.json")["span"]
    tasks=[]
    for k,past in read(real.OUT/"summary.json").items():
        if (OUT/"real"/(k+".npz")).exists():
            continue
        front=real.Front(catalog[k])
        y,pilots,meta=real.capture(front)
        check(len(y)==past["frames"] and all(past[j]==v for j,v in meta.items()),"实发有变")
        tasks.append((k,front,pool.submit(process,span,meta["noise"],ADD,y,pilots)))
    for k,front,job in tasks:
        result=job.result()
        x=np.stack([real.source(front.tx,i,i+1024) for i in
                    range(real.HEADER,real.HEADER+len(result[1])*1024,1024)])
        verify_short([result],x,"real",k)
        print("real",k,flush=True)


def stream(dest,signature,arms,span,n,wave,pilots):
    y=np.load(wave,mmap_mode="r",allow_pickle=False)
    p=np.load(pilots,mmap_mode="r",allow_pickle=False)
    bits,hz,res=process(span,n,arms,y,p)
    save(dest,bits=bits,hz=hz,residual=res,signature=signature)


def prepare_long(k,row,pool,temp,arms):
    path=ARCHIVE/LONG.stem/(k+".npz")
    check(digest(path)==row["sha256"],"长流原始缓存已变")
    p=read(LONG)
    offset=p["acquisition"]*1024
    with np.load(path,allow_pickle=False) as z:
        x,y,unit=(z[a] for a in ("tx","signal","noise"))
    ref=PREV/path.name
    check(digest(ref)==read(PREV/"summary.json")["rows"][k]["sha256"],"长流基线归档改变")
    with np.load(ref,allow_pickle=False) as f:
        old=f["noise"]
    pilots=temp/(k+"_known.npy")
    np.save(pilots,x[offset:].reshape(-1,1024)[:,LAYOUT.pilots],allow_pickle=False)
    tasks=[]
    for i,db in enumerate(p["snrs"]):
        dest=CACHE/"stream"/k/f"{db}.npz"
        tag=sha256(f"{digest(LOCK)}/{row['sha256']}/{db}/{k}".encode()).hexdigest()
        job=None
        if not dest.exists():
            u=y+10**(-db/20.)*unit
            n=acquisition_noise(x[:2560],u[:2560],581)
            check(n==old[i],"长流估噪未复现")
            wave=temp/f"{k}_{db}.npy"
            np.save(wave,u[offset:].reshape(-1,1024),allow_pickle=False)
            del u
            job=pool.submit(stream,dest,tag,arms,row["span"],n,wave,pilots)
        tasks.append((job,dest,tag))
    return tasks


def finish_long(k,tasks):
    path=ARCHIVE/LONG.stem/(k+".npz")
    offset=read(LONG)["acquisition"]*1024
    out=[]
    for job,dest,tag in tasks:
        if job is not None:
            job.result()
        with np.load(dest,allow_pickle=False) as z:
            check(z["signature"]==tag,"万帧缓存签名变化")
            out.append((z["bits"],z["hz"],z["residual"]))
    b,h,r=map(np.stack,zip(*out,strict=True))
    with np.load(path,allow_pickle=False) as f:
        x=f["tx"][offset:].reshape(-1,1024)
    wrong=incorrect(b,x)
    with np.load(PREV/path.name,allow_pickle=False) as z:
        check(np.array_equal(wrong[:,0],z["wrong"][:,0]) and np.array_equal(h,z["hz"][:,0]),
              "长流 A 判决或频率未复现")
    save(OUT/"long"/path.name,wrong=wrong,hz=h,residual=r)


def long_run(workers,t):
    arms=read(PLAN)["long_arms"]
    rows=read(PREV/"bank.json")["rows"]
    CACHE.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=CACHE) as temp, ProcessPoolExecutor(workers) as pool:
        tasks=[]
        for k,row in rows.items():
            if not (OUT/"long"/(k+".npz")).exists():
                tasks.append((k,prepare_long(k,row,pool,Path(temp),arms)))
        for k,jobs in tasks:
            finish_long(k,jobs)
            print("long",k,round(monotonic()-t,1),flush=True)


def audit(groups):
    src=read(SECOND/"summary.json")["rows"]
    src["long"]=read(PREV/"summary.json")["rows"]
    summary={}
    for group in groups:
        rows=src[group]
        check(len(rows)==dict(trace=76,real=6,long=7)[group],"流数不全")
        summary[group]={}
        for k,row in rows.items():
            fpath=OUT/group/(k+".npz")
            long=group=="long"
            prior=(PREV if long else SECOND/group)/fpath.name
            check(digest(prior)==row["sha256"],"旧逐帧文件变更")
            with np.load(fpath,allow_pickle=False) as z,np.load(prior,allow_pickle=False) as old:
                a,b=z["wrong"],old["wrong"]
                h,r=z["hz"],z["residual"]
                if long:
                    check(a.shape==(4,6,10000,96) and np.array_equal(h,old["hz"][:,0])
                          and np.array_equal(a[:,0],b[:,0]),"长流未对齐")
                else:
                    check(a.shape==(len(b),3,b.shape[2],96) and z["baseline"]==binary_hash(b[:,0])
                          and h==binary_hash(old["hz"]),"短流未对齐")
                    a=np.concatenate([b,a],axis=1)
                check(a.dtype==np.uint8 and r.shape==(len(a),)
                      and np.all((r>=0)&(r<=1.05e-5)),"各流结果无效")
                errors=np.unpackbits(a,axis=-1).sum((2,3),dtype=np.int64)
                summary[group][k]=dict(sha256=digest(fpath),errors=errors.tolist())
    return dict(lock=digest(LOCK),rows=summary)


def run(mode,workers):
    hs=manifest()
    if mode=="seal":
        write(LOCK,dict(commit=head(),files=hs))
        return
    check(hs==read(LOCK)["files"],"连续比较输入改变")
    t=monotonic()
    for part,groups in (("short",("trace","real")),("long",("long",))):
        if mode not in ("audit","both",part):
            continue
        out=OUT/f"{part}.json"
        if mode!="audit":
            if part=="short":
                with ProcessPoolExecutor(workers) as pool:
                    short_run(pool,t)
            else:
                long_run(workers,t)
            write(out,audit(groups))
        check(read(out)==audit(groups),"归档汇总不一致")
        print(part,"审核完成",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("seal","short","long","both","audit"))
    cli.add_argument("--workers",type=int,default=7)
    args=cli.parse_args()
    run(args.mode,args.workers)
