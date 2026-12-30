"""固定新刺激、七档估噪与受保护决策，逐日核对 A 和原始实发的既有八组。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import numpy as np

from eme_age.receiver import receive as baseline
from eme_neural.data import truth
from eme_neural.run import LOCK as PRIOR, binary_hash, real, archive
from eme_transfercheck.run import manifest as previous_files, LOCK as PREVIOUS
from .channel import payload,transmit
from .common import (ARCHIVE,LAYOUT,MODULE,OUT,PLAN,PR,REGISTRY,SECOND,THIRD,check,digest,
                     finish,hashes,head,read,reserve,save,write)
from .receiver import param,receive,selection
from .teacher import manifest as training_files

LOCK=OUT/"receive.lock.json"


def manifest():
    p=read(PLAN)
    check(previous_files()==read(PREVIOUS)["files"],"既有比较输入改变")
    check(training_files()==read(OUT/"training.json")["manifest"],"仿真训练清单改变")
    check(p["arms"][:8]==["A","B","C","B0","C0","BR","CR","F"],"八组复核顺序错误")
    for name in p["arms"][1:]:
        param(name)
    files=[PLAN,PRIOR,PREVIOUS,SECOND/"summary.json",THIRD/"short.json",OUT/"training.json",
           OUT/"fit.json",OUT/"fit.lock.json",*sorted(MODULE.glob("*.py"))]
    return hashes(files)


def plan(p):
    items=read(PRIOR)["items"]
    seen=set()
    for j,k in enumerate(items):
        day=k["id"][:8]
        path=ARCHIVE/k["src"]/(k["id"]+".npy")
        check(digest(path)==k["sha"] and np.load(path,mmap_mode="r").shape==(2400,581),
              "复轨迹来源变化")
        check(k["first"]+(k["frames"]+p["acquisition"])*1024+5000<p["eval_first"],
              "二轮短流和新窗口有重叠")
        yield dict(id=k["id"],span=k["span"],src=k["src"],sha=k["sha"],
                   first=p["eval_first"],frames=p["frames"],stimulus=p["eval_seed"]+j,
                   verify=day not in seen)
        seen.add(day)


def waveform(item,p):
    k=item["id"]
    path=ARCHIVE/item["src"]/(k+".npy")
    check(digest(path)==item["sha"],"来源校验不符")
    h=np.load(path,allow_pickle=False)
    _,tx,unit=payload(item["stimulus"],(item["frames"]+p["acquisition"])*1024)
    return transmit(h,item["first"],tx,unit,p["acquisition"],p["snr"])


def replay(row,p,pool):
    path=OUT/"trace"/(row["id"]+".npz")
    if path.exists():
        return
    h,x,y,noise=waveform(row,p)
    pilots=x[:,LAYOUT.pilots].copy()
    jobs=[pool.submit(receive,row["span"],float(v),p["arms"],u.copy(),pilots.copy(),True)
          for v,u in zip(noise,y,strict=True)]
    results=[j.result() for j in jobs]
    start=row["first"]+p["acquisition"]*1024
    # 全部接收进程返回后才计算标签误差。不同方法的物理轨迹相同。
    labels=np.packbits(x[:,LAYOUT.data]>0,axis=-1)
    wrong,hz,mse,res,slots,active=[],[],[],[],[],[]
    for j,(bits,mu,f,r,(slot,on)) in enumerate(results):
        if row["verify"]:
            b,g,_=baseline(PR,row["span"],float(noise[j]),"joint",y[j],pilots)
            check(np.array_equal(bits[0],b) and np.array_equal(g,f),"每日 A 基线不一致")
        target=np.stack([truth(h,start+1024*i,q) for i,q in enumerate(f)])
        wrong.append(bits^labels)
        mse.append(np.sum(abs(mu-target[None])**2,axis=-1))
        hz.append(f)
        slots.append(slot)
        active.append(on)
        res.append(r)
    save(path,wrong=np.stack(wrong),hz=np.stack(hz),mse=np.stack(mse),noise=noise,
         slot=np.array(slots),active=np.array(active),residual=np.array(res),
         stimulus=row["stimulus"],verified=row["verify"],tx=binary_hash(x),
         received=binary_hash(y),pilots=binary_hash(pilots))


def real_run(p,pool):
    archive.ARCHIVE=ARCHIVE/"stockert"
    catalog={r["id"]:r for r in real.load()}
    span=read(real.OUT/"run.json")["span"]
    tasks=[]
    for k,past in read(real.OUT/"summary.json").items():
        path=OUT/"real"/(k+".npz")
        if path.exists():
            continue
        front=real.Front(catalog[k])
        y,pilots,meta=real.capture(front)
        check(all(past[q]==v for q,v in meta.items()) and len(y)==past["frames"],"实发观测变更")
        job=pool.submit(receive,span,meta["noise"],p["arms"],y,pilots,False)
        tasks.append((job,k,path,front,meta))
    for job,k,path,front,meta in tasks:
        bits,_,f,r,(slot,on)=job.result()
        tx=np.stack([real.source(front.tx,i,i+1024)[LAYOUT.data] for i in
                     range(real.HEADER,real.HEADER+len(f)*1024,1024)])
        wrong=bits^np.packbits(tx>0,axis=-1)
        save(path,wrong=wrong[None],hz=f[None],residual=np.array([r]),slot=np.array([slot]),
             active=np.array([on]),noise=np.array([meta["noise"]]),received=meta["receive_hash"],
             pilots=meta["pilot_hash"])
        print("real",k,flush=True)


def real_check(k,z):
    old=read(SECOND/"summary.json")["rows"]["real"][k]
    more=read(THIRD/"short.json")["rows"]["real"][k]
    p1=SECOND/"real"/(k+".npz")
    p2=THIRD/"real"/(k+".npz")
    check(digest(p1)==old["sha256"] and digest(p2)==more["sha256"],"实发旧结果有变")
    with np.load(p1,allow_pickle=False) as u,np.load(p2,allow_pickle=False) as v:
        previous=np.concatenate([u["wrong"][:,:5],v["wrong"]],axis=1)
        check(np.array_equal(z["wrong"][:,:8],previous) and np.array_equal(z["hz"],u["hz"]),
              "原始实发的八组判决或频率未复现")
    meta=read(real.OUT/"summary.json")[k]
    check(meta["noise"]==z["noise"][0] and meta["pilot_hash"]==z["pilots"]
          and meta["receive_hash"]==z["received"],"实发输入不匹配")


def gate_counts(counts,active,p):
    """按捕获档位复用相同状态下的一种读出，与单独运行的会话选择完全一致。"""
    chosen=np.array([p["arms"].index(k) for k in p["gate_arms"]])
    check(active.dtype==np.bool_ and active.shape==(len(counts),),"门控输入异常")
    gated=np.where(active[:,None],counts[:,chosen],counts[:,:1])
    return np.concatenate([counts,gated],axis=1)


def audit(p,items):
    rows={}
    meta=read(real.OUT/"summary.json")
    check(len(items)==76 and len(meta)==6 and sum(r["verify"] for r in items)==5,"来源不全")
    for group,source in (("trace",{r["id"]:r for r in items}),("real",meta)):
        rows[group]={}
        for k,r in source.items():
            fp=OUT/group/(k+".npz")
            with np.load(fp,allow_pickle=False) as z:
                n=7 if group=="trace" else 1
                v=z["wrong"]
                shape=(n,len(p["arms"]),r["frames"])
                check(v.shape==(*shape,96) and v.dtype==np.uint8 and np.isfinite(z["hz"]).all()
                      and z["hz"].shape==(n,r["frames"]) and z["residual"].shape==(n,)
                      and np.all((z["residual"]>=0)&(z["residual"]<=1.05e-5)),"逐帧记录错误")
                slots,on=zip(*(selection(float(q)) for q in z["noise"]),strict=True)
                check(np.array_equal(slots,z["slot"]) and np.array_equal(on,z["active"]),
                      "保护分支与捕获分档不一致")
                if group=="trace":
                    mse=z["mse"]
                    check(z["stimulus"]==r["stimulus"] and z["verified"]==r["verify"]
                          and mse.shape==shape and np.isfinite(mse).all() and mse.min()>=0,
                          "回放刺激或误差标签错误")
                else:
                    real_check(k,z)
                e=np.unpackbits(v,axis=-1).sum((2,3),dtype=np.int64)
                rows[group][k]=dict(sha256=digest(fp),active=z["active"].tolist(),
                                    errors=gate_counts(e,z["active"],p).tolist())
    return dict(lock=digest(LOCK),arms=p["arms"]+["G"+k for k in p["gate_arms"]],rows=rows)


def run(mode,workers):
    p=read(PLAN)
    hs=manifest()
    if mode=="seal":
        items=list(plan(p))
        check(len(items)==76 and len(set(i["id"] for i in items))==76,"刺激规划不全")
        write(LOCK,dict(files=hs,items=items,commit=head()))
        return
    lock=read(LOCK)
    check(lock["files"]==hs,"已封存接收实现或权重改变")
    items=lock["items"]
    if mode=="run":
        name=reserve("evaluation",[r["stimulus"] for r in items],dict(lock=digest(LOCK)))
        t=monotonic()
        with ProcessPoolExecutor(workers) as pool:
            for i,row in enumerate(items,1):
                replay(row,p,pool)
                if i==1 or i%4==0:
                    print("trace",i,round(monotonic()-t,2),flush=True)
            real_run(p,pool)
        write(OUT/"summary.json",audit(p,items))
        finish(REGISTRY,name,"completed","七档配对刺激、六段实发和按捕获估噪的保护方案。")
    check(read(OUT/"summary.json")==audit(p,items),"归档复核失败")
    print("逐位、频率及保护复核完成",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("seal","run","audit"))
    cli.add_argument("--workers",type=int,default=7)
    args=cli.parse_args()
    run(args.mode,args.workers)
