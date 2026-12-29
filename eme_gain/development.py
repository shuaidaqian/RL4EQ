"""在相同的已登记 21 段回放上筛查公共电压尺度机制，不生成新刺激。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_innovation import challenge,run as source
from eme_integrated import change,run as main
from eme_transition.train import ROOT,LAYOUT,read,write_json,git_head,verify_git,digest
from .receiver import receive,DTYPE
from .scale import PARAM,SOURCE,grid

PLAN = ROOT/"docs/protocols/eme_gain_dev01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem


def manifest():
    if change.manifest()!=read(change.LOCK):
        raise ValueError("已归档的 PR 或变化版本不符")
    files = [PLAN,PARAM,SOURCE,change.LOCK,source.PLAN,source.OUT/"bank.json",
             change.OUT/"summary.json",*(ROOT/"eme_gain"/name for name in
             ("__init__.py","scale.py","receiver.py","development.py"))]
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in files}


def validate(w,d,n,shape):
    levels,_ = grid(read(PARAM)["log_rms"])
    if (n.shape!=(shape[0],) or not np.isfinite(n).all() or n.min()<=0
            or w.shape!=shape+(96,) or w.dtype!=np.uint8 or d.shape!=shape or d.dtype!=DTYPE
            or not all(np.isfinite(d[k]).all() for k in DTYPE.names)
            or not (0<=d["residual"].min()<=d["residual"].max()<=1.05e-5)
            or not np.all(w[:,:,:1,:,:32]==w[:,:,:,:,:32])
            or not np.all(d[:,:,:1,:,:32]==d[:,:,:,:,:32])
            or not np.all(w[:,:,:,:1,0]==w[:,:,:,:,0])
            or not np.all(d["gain"][...,0]==1.)
            or not np.all(d["gain"][:,:,:,0]==1.)
            or not (levels[0]-1.e-12<=d["gain"].min()<=d["gain"].max()<=levels[-1]+1.e-12)
            or not (0<d["confidence"].min()<=d["confidence"].max()<=1.+1.e-12)
            or not np.array_equal(d["renewed"],d["strength"]==0.)):
        raise ValueError("输出形状、尺度、公共前缀或求解无效")
    return np.unpackbits(w,axis=-1).sum(-1,dtype=np.int32)


def replay(pool,protocol,settings,span,tx,clean,aux,unit):
    # 每个工作进程只收到本段接收所需的实际波形、可用导频、捕获估噪、几何和冻结设置。
    seq = tx[protocol["acquisition"]*1024:].reshape(-1,64,1024)
    pilots = seq[:,:,LAYOUT.pilots].copy()
    ids = [protocol["cases"].index(k) for k in settings["cases"]]
    results,est = [],[]
    scale = read(PARAM)["log_rms"]
    for n,waves in challenge.stimulus(protocol,tx,clean,aux,unit):
        est.append(n)
        jobs = [pool.submit(receive,main.PR,span,n,(scale,mode),row[i],pilots[j])
                for j,row in enumerate(waves) for i in ids for mode in settings["arms"]]
        results.extend(job.result() for job in jobs)
    # 全部交卷后评分。
    ref = np.packbits(seq[:,:,LAYOUT.data]>0,axis=-1)
    shape = (len(est),len(seq),len(ids),len(settings["arms"]),64)
    b,d = (np.stack(col) for col in zip(*results,strict=True))
    w = b.reshape(*shape,96)^ref[None,:,None,None]
    validate(w,d.reshape(shape),np.array(est),shape)
    return dict(wrong=w,diag=d.reshape(shape),noise=np.array(est))


def summarize(out,rows,shape):
    records,counts,renew,scales = {},[],[],[]
    for k in rows:
        f = out/(k+".npz")
        with np.load(f,allow_pickle=False) as z:
            e = validate(z["wrong"],z["diag"],z["noise"],shape)
            d = z["diag"]
        records[k] = dict(sha256=digest(f),counts=e[...,32:48].sum((0,1,4)).tolist())
        counts.append(e)
        renew.append(d["renewed"])
        scales.append(d["gain"])
    errors,gates,volts = map(np.stack,[counts,renew,scales])
    summary = {}
    for tag,(i,j) in dict(all=(0,64),early=(32,48),late=(48,64),
                          onset=(32,33),during=(33,40),off=(40,41),after=(41,48)).items():
        x = errors[...,i:j]
        r = x.sum((1,2,5),dtype=np.int64)
        summary[tag] = dict(counts=r.sum(0).tolist(),bits=int(x.size//(shape[2]*shape[3])*768),
                            by_snr=x.sum((0,2,5),dtype=np.int64).tolist(),
                            wins=(r[:,:,:1]>r).sum(0).tolist(),ties=(r[:,:,:1]==r).sum(0).tolist(),
                            changes=gates[...,i:j].sum((0,1,2,5)).tolist(),
                            mean_gain=volts[...,i:j].mean((0,1,2,5)).tolist())
    return dict(rows=records,windows=summary)


def run(mode,workers):
    p,src,inputs = read(PLAN),read(source.PLAN),manifest()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if read(LOCK)!=inputs or src["experiment"]!=p["source"] or p["cases"]!=["natural","gain"]:
        raise ValueError("协议或输入不符")
    verify_git([*inputs,LOCK.relative_to(ROOT).as_posix()])
    bank = read(source.OUT/"bank.json")
    rows = bank["rows"]
    if bank["inputs"]!=read(source.LOCK) or len(rows)!=21:
        raise ValueError("已有刺激清单变化")
    if mode=="score":
        OUT.mkdir(exist_ok=True)
        if not (OUT/"run.json").exists():
            write_json(OUT/"run.json",dict(commit=git_head(),inputs=inputs))
        if read(OUT/"run.json")["inputs"]!=inputs:
            raise ValueError("已有回放版本不符")
        with ProcessPoolExecutor(workers) as pool:
            for k,row in rows.items():
                path = OUT/(k+".npz")
                stim = source.STORE/path.name
                if digest(stim)!=row["sha256"]:
                    raise ValueError("输入刺激变化")
                if path.exists():
                    continue
                with np.load(stim,allow_pickle=False) as f:
                    x,y,z = (f[k] for k in ("tx","signal","noise"))
                # 自然和全局衰减两种条件都不调用另一时刻的路径，辅助波形填原波形。
                result = replay(pool,src,p,row["span"],x,y,y,z)
                main.trained.save(path,**result)
                print(k,"完成",flush=True)
    if read(OUT/"run.json")["inputs"]!=inputs or manifest()!=inputs:
        raise ValueError("版本已变")
    report = summarize(OUT,rows,(4,4,2,3,64))
    a = np.array(report["windows"]["early"]["counts"],dtype=int)
    change_count = a[:,:1]-a
    net = change_count[1]+np.minimum(change_count[0],0)
    net[change_count[1]<=0] = 0
    report["net"] = net.tolist()
    report["select"] = p["arms"][int(net.argmax())] if net.max()>0 else None
    if mode=="score":
        write_json(OUT/"summary.json",report)
    elif read(OUT/"summary.json")!=report:
        raise ValueError("回放汇总不一致")
    print(report["select"],report["net"])


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("seal","score","audit"))
    cli.add_argument("--workers",type=int,default=8)
    args = cli.parse_args()
    run(args.mode,args.workers)
