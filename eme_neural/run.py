"""全新配对刺激与既有实发。所有接收版本共享同一条因果前端轨迹。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from time import monotonic
import numpy as np

from eme_age.receiver import receive as baseline
from eme_stockert import archive
from eme_transition import real
from .data import (ROOT, PR, REGISTRY, PLAN, BANK, ARCHIVE, OUT, LAYOUT, check,
                   code_hash, digest, eval_plan, finish, head, read, reserve, save,
                   truth, waveform, write)
from .receiver import receive

LOCK = OUT/"receive.lock.json"
ORIGINAL = ROOT/"docs/results/eme_projection_real01"


def fingerprint():
    fit = read(OUT/"fit.json")
    for k,h in fit["files"].items():
        check(digest(OUT/f"{k}.npz")==h,"已训练的权重改变")
    files=[PLAN, PLAN.with_name("eme_abc02_fit.json"),BANK,OUT/"fit.json",OUT/"training.json",
           ORIGINAL/"summary.json",real.OUT/"summary.json",real.OUT/"run.json",
           ROOT/"eme_abc/common.py",ROOT/"eme_modelcase/channel.py",ROOT/"eme_chirp/replay.py"]
    for k in ("eme_neural","eme_transition","eme_reliability","eme_native","eme_age",
              "lunar_transition","eme_stream","eme_stockert","eme_bridge","measured_eme",
              "eme_learned","eme_moments","eme_predict","eme_soft","eme_validation"):
        files.extend(sorted((ROOT/k).glob("*.py")))
    out={f.relative_to(ROOT).as_posix():code_hash(f) for f in files}
    out["PR"]=digest(PR)
    return out


def binary_hash(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def prepare(pool, p, item):
    path = OUT/"trace"/(item["id"]+".npz")
    if path.exists():
        return None
    h,x,y,noise=waveform(item,p)
    pilots=x[:,LAYOUT.pilots].copy()
    jobs=[pool.submit(receive,item["span"],float(v),p["arms"],samples.copy(),pilots.copy(),True)
          for v,samples in zip(noise,y,strict=True)]
    return h,x,y,noise,pilots,jobs


def collect(item,p,batch,verify):
    h,x,y,noise,pilots,jobs = batch
    results=[j.result() for j in jobs]
    # 此前仅提供接收样本和更新导频。所有版本输出完毕后才取数据位与复轨迹计分。
    ref = np.packbits(x[:,LAYOUT.data]>0,axis=-1)
    wrong,hz,mse,worst = [],[],[],[]
    first = item["first"] + p["acquisition"]*1024
    for j,(bits,mu,f,r) in enumerate(results):
        if verify:
            b,z,_ = baseline(PR,item["span"],float(noise[j]),"joint",y[j],pilots)
            check(np.array_equal(bits[0],b) and np.array_equal(z,f), "A 没有复现原接收器")
        g = np.stack([truth(h,first+1024*k,q) for k,q in enumerate(f)])
        mse.append((abs(mu-g[None])**2).sum(-1))
        wrong.append(bits ^ ref)
        hz.append(f)
        worst.append(r)
    path = OUT/"trace"/(item["id"]+".npz")
    save(path,wrong=np.stack(wrong),hz=np.stack(hz),mse=np.stack(mse),noise=noise,
         residual=np.array(worst),wave=binary_hash(y),pilot=binary_hash(pilots),
         tx=binary_hash(x),seed=item["seed"],check_a=verify)


def run_real(pool,p):
    archive.ARCHIVE = ARCHIVE/"stockert"
    catalog = {r["id"]:r for r in real.load()}
    orig = read(real.OUT/"summary.json")
    span = read(real.OUT/"run.json")["span"]
    pending=[]
    for name,row in orig.items():
        path=OUT/"real"/(name+".npz")
        if path.exists():
            continue
        front=real.Front(catalog[name])
        y,known,meta=real.capture(front)
        check(len(y)==row["frames"] and all(row[k]==v for k,v in meta.items()),
              "实录接收、导频或噪声已改变")
        job=pool.submit(receive,span,meta["noise"],p["arms"],y,known,False)
        pending.append((job,path,front))
    for job,path,front in pending:
        bits,_,f,r=job.result()
        x=np.stack([real.source(front.tx,k,k+1024)[LAYOUT.data] for k in
                    range(real.HEADER,real.HEADER+len(f)*1024,1024)])
        wrong=bits^np.packbits(x>0,axis=-1)
        save(path,wrong=wrong[None],hz=f[None],residual=np.array([r]))
        print("real",path.name,flush=True)


def audit(p,items):
    realrows=read(ORIGINAL/"summary.json")
    check(len(items)==76 and len(realrows)==6,"数据组不全")
    d={}
    for group, rows in (("trace",{v["id"]:v for v in items}),("real",realrows)):
        d[group]={}
        for k,r in rows.items():
            path=OUT/group/(k+".npz")
            with np.load(path,allow_pickle=False) as z:
                a=z["wrong"]
                n=4 if group=="trace" else 1
                shape=(n,len(p["arms"]),r["frames"])
                check(a.shape==(*shape,96) and a.dtype==np.uint8 and
                      np.isfinite(z["hz"]).all() and z["hz"].shape==(n,shape[-1])
                      and np.all((z["residual"]>=0)&(z["residual"]<=1.05e-5)),"结果异常")
                if group=="trace":
                    check(bool(z["check_a"])==(k==next(i["id"] for i in items
                                                        if i["id"][:8]==k[:8])),
                          "逐日 A 核对不完整")
                    check(z["seed"]==r["seed"] and z["mse"].shape==shape
                          and np.isfinite(z["mse"]).all() and np.all(z["mse"]>=0),
                          "监督指标无效")
                else:
                    ref=ORIGINAL/path.name
                    check(digest(ref)==r["sha256"],"原参考文件有变")
                    with np.load(ref,allow_pickle=False) as f:
                        check(np.array_equal(a[0,0],f["wrong"][3]),"实发 A 逐位未复现")
                d[group][k]=dict(sha256=digest(path),errors=np.unpackbits(
                    a,axis=-1).sum((-1,-2),dtype=np.int64).tolist())
    return dict(lock=digest(LOCK),rows=d)


def run(mode,workers):
    p=read(PLAN)
    hashes=fingerprint()
    if mode=="seal":
        items=list(eval_plan(p))
        write(LOCK,dict(commit=head(),files=hashes,items=items))
        return
    lock=read(LOCK)
    check(lock["files"]==hashes,"接收实现或输入变更")
    items=lock["items"]
    if mode=="run":
        name=reserve("evaluation",[x["seed"] for x in items],dict(lock=digest(LOCK)))
        t=monotonic()
        dates=set()
        with ProcessPoolExecutor(workers) as pool:
            for i in range(0,len(items),2):
                tasks=[(r,prepare(pool,p,r)) for r in items[i:i+2]]
                for r,job in tasks:
                    date=r["id"][:8]
                    if job is not None:
                        collect(r,p,job,date not in dates)
                    dates.add(date)
                print("trace",i+len(tasks),round(monotonic()-t,2),flush=True)
            run_real(pool,p)
        summary=audit(p,items)
        write(OUT/"summary.json",summary)
        finish(REGISTRY,name,"completed","76 条新刺激和 6 段真实 BPSK 已完成七种读出。")
    check(read(OUT/"summary.json")==audit(p,items),"核查汇总失败")
    print("审核通过")


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=("seal","run","audit"))
    cli.add_argument("--workers",type=int,default=8)
    args=cli.parse_args()
    run(args.mode,args.workers)
