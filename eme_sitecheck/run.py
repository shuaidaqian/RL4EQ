"""固定已训练的全套方法，在 WSRT 实测探测重建的等效信道上比较。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from time import monotonic
import numpy as np

from evaluation.seed_registry import reserve_seeds
from eme_calibrated_prior import run as parent
from eme_calibrated_prior.common import REGISTRY,PLAN as CONFIG,hashes
from eme_calibrated_prior.receiver import receive,selection
from eme_calibrated_prior.channel import payload,transmit
from eme_neural.data import (ROOT,PR,LAYOUT,truth,digest,read,write,check,save,finish,head)
from eme_neural.run import binary_hash,baseline
from .sources import CACHE,PLAN,OBS,OUT,selected

LOCK=OUT/"receive.lock.json"


def manifest():
    p,q=read(CONFIG),read(PLAN)
    check(parent.manifest()==read(parent.LOCK)["files"],"第四轮模型或接收输入变化")
    check(all(q[k]==p[k] for k in ("snr","primary","boundary","acquisition")),"档位配置变化")
    rows=read(OBS)["records"]
    sources=selected()
    check(list(rows)==[i["id"] for i in sources] and len(sources)==16,"跨站来源不完整")
    orig=read(ROOT/"data/eme/october/geometry.json")["chosen"]
    common={r["stamp"] for r in orig}
    for i in sources:
        k=i["id"]
        r=rows[k]
        check(r["shared"]==i["shared"]==(i["stamp"] in common),"同发标记错误")
        if r["shared"]:
            src=read(ROOT/"docs/results/eme_october01"/(k+".json"))
            check(src["tx"]==r["tx"],"不同接收站的发射参考未对齐")
        check(r["checks"]["closure"]<=1.e-6 and np.isfinite(r["checks"]["skill"]),
              "轨迹检验不完整")
    return hashes([PLAN,CONFIG,OBS,parent.LOCK,OUT/"geometry.json",OUT/"source.json",
                   ROOT/"data/eme/october/catalog.json",ROOT/"data/eme/october/geometry.json",
                   ROOT/"eme_october/extract.py",ROOT/"eme_chirp/geometry.py",
                   ROOT/"eme_geometry/horizons.py",ROOT/"eme_chirp/estimate.py",
                   *sorted((ROOT/"eme_sitecheck").glob("*.py"))])


def plan(p):
    for j,(k,r) in enumerate(read(OBS)["records"].items()):
        path=CACHE/"tracks"/(k+".npy")
        check(digest(path)==r["hash"],"站点复轨迹摘要变化")
        yield dict(id=k,span=r["geo"]["span_hz"],sha=r["hash"],shared=r["shared"],
                   stimulus=p["eval_seed"]+j)


def replay(item,p,arms,pool):
    k=item["id"]
    dest=OUT/"trace"/(k+".npz")
    if dest.exists():
        return
    path=CACHE/"tracks"/(k+".npy")
    check(digest(path)==item["sha"],"测量缓存改变")
    raw=np.load(path,allow_pickle=False)
    n=(p["frames"]+p["acquisition"])*1024
    _,tx,unit=payload(item["stimulus"],n)
    h,x,y,nv=transmit(raw,p["first"],tx,unit,p["acquisition"],p["snr"])
    known=x[:,LAYOUT.pilots].copy()
    span=item["span"]
    jobs=[pool.submit(receive,span,float(v),arms,w.copy(),known.copy(),True)
          for v,w in zip(nv,y,strict=True)]
    results=[j.result() for j in jobs]
    start=p["first"]+p["acquisition"]*1024
    ref=np.packbits(x[:,LAYOUT.data]>0,axis=-1)
    errors,ms,hz,res,active=[],[],[],[],[]
    for j,(bits,m,f,r,(_,use)) in enumerate(results):
        old,z,_=baseline(PR,span,float(nv[j]),"joint",y[j],known)
        check(np.array_equal(bits[0],old) and np.array_equal(z,f),"A 的判决或频率有变")
        target=np.stack([truth(h,start+q*1024,v) for q,v in enumerate(f)])
        errors.append(bits^ref)
        hz.append(f)
        res.append(r)
        ms.append(np.sum(abs(m-target[None])**2,axis=-1))
        active.append(use)
    save(dest,wrong=np.stack(errors),hz=np.stack(hz),mse=np.stack(ms),residual=np.array(res),
         noise=nv,active=np.array(active),stimulus=item["stimulus"],verified=True,
         tx=binary_hash(x),wave=binary_hash(y),pilots=binary_hash(known))


def audit(p,cfg,items):
    rows={}
    check(len(items)==16 and sum(i["shared"] for i in items)==9,"观测数量不全")
    for item in items:
        k=item["id"]
        path=OUT/"trace"/(k+".npz")
        with np.load(path,allow_pickle=False) as z:
            a=z["wrong"]
            shape=(7,len(cfg["arms"]),p["frames"])
            m,f,v=z["mse"],z["hz"],z["residual"]
            on=np.array([selection(float(q))[1] for q in z["noise"]])
            check(a.dtype==np.uint8 and a.shape==(*shape,96) and f.shape==(7,p["frames"])
                  and m.shape==shape and np.min(m)>=0. and np.isfinite(m).all()
                  and np.isfinite(f).all() and v.shape==(7,) and np.all((v>=0.)&(v<=1.05e-5))
                  and z["stimulus"]==item["stimulus"] and z["verified"] and
                  np.array_equal(on,z["active"]),"核验未通过")
            counts=np.unpackbits(a,axis=-1).sum((2,3),dtype=np.int64)
            rows[k]=dict(sha256=digest(path),active=on.tolist(),shared=item["shared"],
                         errors=parent.gate_counts(counts,on,cfg).tolist())
    return dict(lock=digest(LOCK),arms=cfg["arms"]+["G"+k for k in cfg["gate_arms"]],rows=rows)


def run(mode,workers):
    files=manifest()
    p,cfg=read(PLAN),read(CONFIG)
    if mode=="seal":
        write(LOCK,dict(files=files,items=list(plan(p)),commit=head()))
        return
    locked=read(LOCK)
    check(locked["files"]==files,"已封存的输入发生改变")
    items=locked["items"]
    if mode=="run":
        name=p["experiment"]
        seeds=[i["stimulus"] for i in items]
        old=[r for r in read(REGISTRY)["experiments"] if r["experiment"]==name]
        if old:
            check(old[0]["seeds"]==seeds and old[0]["status"]=="running" and
                  old[0]["details"]["lock"]==digest(LOCK),"不允许重复登记")
        else:
            reserve_seeds(ROOT,experiment=name,seeds=seeds,purpose=p["purpose"],
                          details=dict(lock=digest(LOCK),commit=head()))
        t=monotonic()
        with ProcessPoolExecutor(workers) as pool:
            for i,row in enumerate(items,1):
                replay(row,p,cfg["arms"],pool)
                print("WSRT",i,round(monotonic()-t,2),flush=True)
        write(OUT/"summary.json",audit(p,cfg,items))
        finish(REGISTRY,name,"completed","WSRT 两日十六段七档独立刺激，逐段核验原始基线。")
    check(audit(p,cfg,items)==read(OUT/"summary.json"),"归档不符")
    print("WSRT 核验完成",flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("seal","run","audit"))
    cli.add_argument("--workers",type=int,default=7)
    args=cli.parse_args()
    run(args.mode,args.workers)
