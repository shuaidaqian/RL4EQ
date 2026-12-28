"""对两套原始 BPSK 实录作相同帧龄的回溯，不重新训练或调节前端。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_bridge.receiver import Edge, marginal
from eme_transfer import receiver as wide, run as archive
from eme_transition import real
from eme_transition.gaussian import Message
from eme_transition.train import ROOT,LAYOUT,read,write_json,digest,git_head,verify_git
from . import run as dev
from .receiver import receive

PLAN = ROOT/"docs/protocols/eme_age_real01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
BUNDLE = archive.BUNDLE


def manifest():
    if dev.manifest()!=read(dev.LOCK) or archive.manifest()!=read(archive.OUT/"run.json")["inputs"]:
        raise ValueError("原判决或捕获程序有变")
    files = [PLAN,ROOT/"eme_age/real.py",dev.LOCK,archive.LOCK,
             ROOT/"eme_stream/replay.py",ROOT/"eme_transition/real.py",
             ROOT/"eme_stockert/front.py",ROOT/"eme_stockert/acquire.py",
             *[s/f for s in [archive.OUT,real.OUT] for f in ("run.json","summary.json")]]
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in files}


def forecast(d):
    """多时间基下按实际速率和已有边缘频谱传播首帧观测。"""
    m,s,prior = d.model,d.refiner,d.message
    weights = (1.-m.hazard)*m.weight+m.hazard*d.frequency.base
    hz = float(weights.sum(0)@m.freq)
    p = d.frequency.projection.condition(weights,hz)
    cov = np.einsum("q,qlij->lij",weights.sum(1),p)
    old,cross = d.pair(weights,hz,prior.hz)
    mu,v = wide.predict(cov,old,cross,prior,1.)
    phase = np.exp(2j*np.pi*hz*1024/(m.rate*1000.))
    edge = Edge(phase*(mu@s.end),marginal(v,s.end),marginal(cov,s.end))
    return weights,Message(mu,v,cov,hz),edge


def worker(rate,span,noise,arm,y,pilots):
    if rate==50:
        return receive(BUNDLE,span,noise,arm,y,pilots)
    if (rate not in (10,20,40) or arm not in ("anchor","joint","fresh")
            or y.shape!=(len(y),1024) or pilots.shape!=(len(y),224)):
        raise ValueError("接收输入无效")
    d = wide.build(BUNDLE,"track","shared",rate,noise,span)
    # 时间基随符号速率变化；冻结的对象与 50 千符号每秒相同。
    log = np.empty((len(y),96),np.uint8)
    hz = np.empty(len(y))
    residual = 0.
    for i,(wave,p) in enumerate(zip(y,pilots,strict=True)):
        ahead = forecast(d) if i and arm=="anchor" else None
        z,info = d.step(wave,p)
        if (z.shape!=(768,) or not np.isfinite(z).all() or not np.isfinite(info["hz"])
                or not 0<=info["residual"]<=1.05e-5):
            raise ArithmeticError("跨速率判决异常")
        if ahead is not None:
            d.model.weight,d.message,d.refiner.edge = ahead
        if arm=="fresh":
            d.message = d.refiner.edge = None
        log[i],hz[i] = np.packbits(z>0),info["hz"]
        residual = max(residual,info["residual"])
    return log,hz,residual


def score_episode(pool,plan,rate,span,noise,waves,pilots,truth):
    n = len(waves)
    if n<5 or pilots.shape!=(n,224) or waves.shape!=(n,1024):
        raise ValueError("时段无法构造末五帧")
    pairs = [(0,n),(n-5,n)]
    for stop in range(64,n+1,64):
        pairs.extend((stop-length,stop) for length in plan["ages"])
    requests = {}
    for start,stop in pairs:
        for arm in plan["arms"]:
            k = (start,stop,arm)
            if k not in requests:
                requests[k] = pool.submit(worker,rate,span,noise,arm,
                                          waves[start:stop].copy(),pilots[start:stop].copy())
    outputs = {k:j.result() for k,j in requests.items()}
    # 此回调只存在于评分进程，所有时间区间均交卷后才获取数据位。
    x = truth()
    if x.shape!=(n,768) or not np.isin(x,[-1.,1.]).all():
        raise ValueError("缺少对齐后的双极性参考")
    ref = np.packbits(x>0,axis=-1)
    err = []
    for a,b in pairs:
        bits = np.stack([outputs[a,b,arm][0] for arm in plan["arms"]])
        if not (np.array_equal(bits[0,:2],bits[1,:2]) and np.array_equal(bits[0,0],bits[2,0])):
            raise ValueError("起始判决未对齐")
        err.append(np.unpackbits(bits^ref[a:b],axis=-1).sum(-1,dtype=np.int16))
    blocks = np.empty((n//64,3,93),np.int16)
    for i in range(len(blocks)):
        blocks[i] = np.concatenate(err[2+3*i:5+3*i],axis=-1)
    return dict(full=err[0],short=err[1],blocks=blocks,hz=outputs[0,n,"joint"][1],
                residual=max(v[2] for v in outputs.values()))


def replay(pool,p,name,ref,span,waves,pilots,truth):
    if (ref["receive_hash"]!=sha256(waves.tobytes()).hexdigest()
            or ref["pilot_hash"]!=sha256(pilots.tobytes()).hexdigest()
            or ref["frames"]!=len(waves)):
        raise ValueError("已同步实录、导频或长度发生变化")
    path = OUT/(name+".npz")
    if not path.exists():
        pack = score_episode(pool,p,ref.get("rate",50),span,ref["noise"],waves,pilots,truth)
        tmp = path.with_suffix(".pending")
        with tmp.open("wb") as f:
            np.savez_compressed(f,**pack)
        tmp.rename(path)
        print(name,len(waves),"帧完成",flush=True)


def collect(p,raw,other):
    frames = read(real.OUT/"run.json")["span"]
    transfer = read(archive.OUT/"run.json")["span"]
    index = {item["id"]:item for item in real.load()}
    with ProcessPoolExecutor(2) as pool:
        for name,ref in raw.items():
            front = real.Front(index[name])
            y,pilots,obs = real.capture(front)
            if obs["noise"]!=ref["noise"]:
                raise ValueError("估噪不同")
            def reference():
                return np.stack([real.source(front.tx,i,i+1024)[LAYOUT.data]
                                 for i in range(real.HEADER,real.HEADER+front.frames*1024,1024)])
            replay(pool,p,name,ref,frames,y,pilots,reference)
        visited = set()
        for item in archive.inventory():
            session = item["session"]
            samples = archive.observe(item)
            tx,size = archive.transmitter(item)
            for offset in [0,*read(archive.REPEAT)["slots"].get(session,[])]:
                name = f"{session}_{offset:02d}"
                visited.add(name)
                info,y = archive.frontend(item,offset,samples,tx,size)
                ref = other[name]
                if info["status"]!=ref["status"] or ref["rate"]!=item["rate"]:
                    raise ValueError("历史捕获状态有变")
                if y is None:
                    continue
                if not np.isclose(info["noise"],ref["noise"],rtol=1.e-12,atol=1.e-14):
                    raise ValueError("跨速率估噪有变")
                ix = np.arange(1024,1024*(1+len(y))).reshape(-1,1024)
                pilots = archive.labels(tx,size,ix[:,LAYOUT.pilots])
                replay(pool,p,name,ref,transfer,y,pilots,lambda:archive.labels(tx,size,ix[:,LAYOUT.data]))
        if visited!=set(other):
            raise ValueError("时段缺失")


def aggregate(rows):
    bits = 768*sum(r["frames"] for r in rows)
    e = np.array([r["errors"] for r in rows])
    gap = e[:,1:]-e[:,:1]
    stats = dict(segments=len(rows),bits=bits,ber=(e.sum(0)/bits).tolist(),
                 signs=[(gap>0).sum(0).tolist(),(gap==0).sum(0).tolist(),(gap<0).sum(0).tolist()])
    for name in ("last5","last3"):
        size = int(name[-1])
        stats[name] = (np.mean([r[name] for r in rows],axis=0)/(size*768)).tolist()
    count = sum(r["blocks"] for r in rows)
    stats["blocks"] = count
    if count:
        for k in ("blocks5","blocks3"):
            stats[k] = (np.sum([r[k] for r in rows],axis=0)/(int(k[-1])*count*768)).tolist()
    return stats


def summarize(raw,other):
    archive_rows,failed = {},[]
    for records,folder in ((raw,real.OUT),(other,archive.OUT)):
        for k,ref in records.items():
            if ref.get("status")=="failed":
                failed.append(k)
                continue
            path = OUT/(k+".npz")
            old = folder/path.name
            if digest(old)!=ref["sha256"]:
                raise ValueError("既有判决存档有变")
            n = ref["frames"]
            with np.load(path,allow_pickle=False) as f,np.load(old,allow_pickle=False) as g:
                e,short,blocks = f["full"],f["short"],f["blocks"]
                if (e.shape!=(3,n) or short.shape!=(3,5) or blocks.shape!=(n//64,3,93)
                        or not np.array_equal(e[0],g["data"][0]["errors"])
                        or not np.allclose(f["hz"],g["data"][0]["hz"],atol=1e-10,rtol=0)
                        or not 0<=float(f["residual"])<=1.05e-5):
                    raise ValueError(f"实录 {k} 未复现或输出无效")
            if len(blocks) and not np.array_equal(e[:,:64],blocks[0,:,:64]):
                raise ValueError("首块与连续接收不同")
            record = dict(sha256=digest(path),frames=n,rate=ref.get("rate",50),
                          errors=e.sum(1).tolist(),blocks=n//64)
            for m in (3,5):
                record[f"last{m}"] = [a[:,-m:].sum(1).tolist() for a in (short,e)]
                record[f"blocks{m}"] = [blocks[...,j-m:j].sum((0,2)).tolist() for j in (93,88,64)]
            archive_rows[k] = record
    if len(archive_rows)!=36 or len(failed)!=1:
        raise ValueError("六段与 31 个候选时段未全部列出")
    stats = {str(rate):aggregate([v for v in archive_rows.values() if v["rate"]==rate])
             for rate in (50,40,20,10)}
    return dict(rows=archive_rows,failed=failed,by_rate=stats)


def run(mode):
    p,inputs = read(PLAN),manifest()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if read(LOCK)!=inputs:
        raise ValueError("实录帧龄版本变化")
    verify_git([*inputs,*read(dev.LOCK),LOCK.relative_to(ROOT).as_posix()])
    raw,other = (read(folder/"summary.json") for folder in (real.OUT,archive.OUT))
    if mode=="score":
        OUT.mkdir(exist_ok=True)
        if not (OUT/"run.json").exists():
            write_json(OUT/"run.json",dict(inputs=inputs,commit=git_head()))
        if read(OUT/"run.json")["inputs"]!=inputs:
            raise ValueError("部分结果版本不同")
        collect(p,raw,other)
    if read(OUT/"run.json")["inputs"]!=inputs or manifest()!=inputs:
        raise ValueError("归档版本不一致")
    result = summarize(raw,other)
    if mode=="score":
        write_json(OUT/"summary.json",result)
    elif result!=read(OUT/"summary.json"):
        raise ValueError("实录计数无法重现")
    print({k:v["ber"] for k,v in result["by_rate"].items()})


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("seal","score","audit"))
    run(parser.parse_args().mode)
