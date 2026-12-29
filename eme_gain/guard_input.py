"""只按接收端输入生成开关决定和复播判决，独立于误码评分。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_innovation import challenge
from eme_transition import real,train
from eme_transition.train import ROOT,LAYOUT,digest,git_head,read,verify_git,write_json
from lunar_transition import Offline
from . import transfer as old
from .guard import Guarded,choose,log_power,threshold
from .receiver import projection
from .scale import PARAM

PLAN = ROOT/"docs/protocols/eme_gain_guard01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
SAVE = OUT/"switches"
FIT = OUT/"training.json"
CHOICES = OUT/"inputs.json"
LIVE = OUT/"live.json"
CACHE = ROOT/"artifacts"/PLAN.stem


def manifest():
    # 固定归档摘要。生成开关时不读源实验的逐位判决、误码表或原始数据位置。
    if (old.manifest()!=read(old.LOCK) or read(old.OUT/"bank.json")["inputs"]!=read(old.LOCK)
            or read(train.OUT/"bank.json")["inputs"]!=read(train.LOCK)
            or read(old.OBS/"run.json")["inputs"]!=read(old.LOCK)):
        raise ValueError("训练、复播或接收版本不一致")
    p = read(PLAN)
    if (p["source"]!=old.OUT.name or p["real"]!=old.OBS.name or p["training"]!=train.OUT.name):
        raise ValueError("转用的实验不对")
    paths = [PLAN,old.LOCK,old.PLAN,train.LOCK,train.PLAN,train.OUT/"bank.json",PARAM,
             old.OUT/"bank.json",old.OUT/"summary.json",old.OBS/"summary.json",old.OBS/"run.json",
             real.OUT/"run.json",real.OUT/"summary.json",old.change.switches.PLAN,
             ROOT/"eme_gain/guard.py",ROOT/"eme_gain/guard_input.py",ROOT/"eme_gain/guard_score.py"]
    return {f.relative_to(ROOT).as_posix():sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for f in paths}


def setup():
    p = read(train.PLAN)
    rows = read(train.OUT/"bank.json")["rows"]
    if (len(rows)!=11 or any(not k.startswith("20250910") for k in rows)
            or p["frames"]!=192 or p["snrs"]!=[0,5,10,15]):
        raise ValueError("只允许固定的训练日和四档协议")
    levels = []
    for k,r in rows.items():
        path = train.STORE/(k+".npz")
        if digest(path)!=r["sha256"]:
            raise ValueError("原训练刺激变化")
        with np.load(path,allow_pickle=False) as f:
            y,n = (f[name][p["acquisition"]*1024:].reshape(192,1024) for name in ("signal","noise"))
        levels.append([[log_power(frame) for frame in y+10**(-db/20.)*n] for db in p["snrs"]])
    logp = np.array(levels)
    per = np.max(np.abs(np.diff(logp,axis=-1)),axis=-1)
    limits = per.max(0)
    return logp,dict(snrs=p["snrs"],centers=list(Offline.load(old.main.PR).centers),
                     tracks=list(rows),maximum=per.tolist(),limits=limits.tolist(),
                     power_drop_db=(10*limits/np.log(10)).tolist())


def simulated(k,src):
    p = read(old.PLAN)
    j,(_,track,h,span) = src[k]
    if j%2:
        p = dict(p,signs=p["signs"][::-1])
    path = old.STORE/(k+".npz")
    r = read(old.OUT/"bank.json")["rows"][k]
    if (r["source"]!=h or digest(track)!=h or r["span"]!=span or r["seed"]!=p["seeds"][j]
            or digest(path)!=r["sha256"]):
        raise ValueError("轨迹、方位、载荷或原始刺激变化")
    with np.load(path,allow_pickle=False) as f:
        x,y,z = (f[t] for t in ("tx","signal","noise"))
    aux = challenge.delayed(p,np.load(track,allow_pickle=False),x)
    start = p["acquisition"]*1024
    clean,unit = (a[start:].reshape(2,64,1024) for a in (y,z))
    known = x[start:].reshape(2,64,1024)[:,:,LAYOUT.pilots].copy()
    noise,waves = [],[]
    for db,(n,obs) in zip(p["snrs"],challenge.stimulus(p,x,y,aux,z),strict=True):
        waves.append(old.extend(p,obs,clean,unit*10**(-db/20.)))
        noise.append(n)
    return np.stack(waves),known,np.array(noise),span


def observed(k,source):
    front = real.Front(source[k])
    y,known,meta = real.capture(front)
    r = read(real.OUT/"summary.json")[k]
    if len(y)!=r["frames"] or any(r[tag]!=val for tag,val in meta.items()):
        raise ValueError("前端输入或估噪不一致")
    schedule = old.change.switches.events(len(y),read(old.change.switches.PLAN))
    waves = [y,*[old.change.switches.rotate(y,schedule,i*7,50000) for i in (1,-1)],
             *[old.change.phase(y,schedule,i) for i in (1,-1)]]
    return np.stack(waves)[None,None],known[None],np.array([meta["noise"]]),read(real.OUT/"run.json")["span"]


def sources():
    sim = {row[0]:(i,row) for i,row in enumerate(old.main.rep.sources())}
    raw = {row["id"]:row for row in real.load()}
    if (list(sim)!=list(read(old.OUT/"bank.json")["rows"]) or len(sim)!=55 or len(raw)!=6
            or set(sim)&set(raw)):
        raise ValueError("来源分组不全")
    return sim,raw


def hash_array(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def select(waves,known,noise,span,fit):
    # 只向 choose 传入当前会话的接收波形和已定阈值。导频仅记录摘要供复核。
    shape = waves.shape[:-1]
    if (len(shape)!=4 or known.shape!=(shape[1],shape[3],224)
            or noise.shape!=(shape[0],) or not np.isfinite(waves).all() or
            not np.isin(known,[-1,1]).all()):
        raise ValueError("分段或已知更新位置错误")
    levels = np.empty(shape)
    flags = np.empty(shape,dtype=bool)
    limits = [threshold(n,fit["centers"],fit["limits"]) for n in noise]
    for i,j,k in np.ndindex(shape[:3]):
        levels[i,j,k],flags[i,j,k] = choose(waves[i,j,k],limits[i])
    if flags[...,0].any() or not np.all(flags[:,:,:1,:32]==flags[...,:32]):
        raise ValueError("首帧或共有前缀决策异常")
    meta = dict(waves=hash_array(waves),pilots=hash_array(known),noise=noise.tolist(),
                shape=list(shape),span=span,limits=limits,active=flags.sum((0,1,3)).tolist())
    return levels,flags,meta


def prepare(inputs):
    fit = read(FIT)
    if fit["inputs"]!=inputs or digest(OUT/"training.npz")!=fit["sha256"]:
        raise ValueError("训练记录已变")
    SAVE.mkdir(exist_ok=True)
    rows = {}
    for label,fun,src in zip(("sim","raw"),(simulated,observed),sources(),strict=True):
        for k in src:
            w,p,n,s = fun(k,src)
            levels,flag,meta = select(w,p,n,s,fit)
            dest = SAVE/(k+".npz")
            if dest.exists():
                with np.load(dest,allow_pickle=False) as f:
                    if not np.array_equal(levels,f["logp"]) or not np.array_equal(flag,f["active"]):
                        raise ValueError("重算开关与本地记录不同")
            else:
                old.main.trained.save(dest,logp=levels,active=flag)
            rows[k] = dict(source=label,sha256=digest(dest),**meta)
            print(k,"已保存开关",flush=True)
    write_json(CHOICES,dict(commit=git_head(),inputs=inputs,training=digest(FIT),rows=rows))


def live_stream(waves,pilots,span,noise,scale,limits):
    """独立的在线接收进程。无参考位、开关时间、已存开关或评分表输入。"""
    rx = Guarded(projection(old.main.PR,span),noise,scale,limits)
    data = np.empty((len(waves),96),np.uint8)
    flag = np.empty(len(waves),bool)
    for t,(y,p) in enumerate(zip(waves,pilots,strict=True)):
        soft,info = rx.step(y,p)
        data[t] = np.packbits(soft>0)
        flag[t] = info["active"]
    return data,flag


def check_choices(inputs):
    results = read(CHOICES)
    if results["inputs"]!=inputs or results["training"]!=digest(FIT) or len(results["rows"])!=61:
        raise ValueError("决定清单与版本不一致")
    for k,row in results["rows"].items():
        if digest(SAVE/(k+".npz"))!=row["sha256"]:
            raise ValueError("开关决定变化")
    return results["rows"]


def live(inputs,workers):
    rows = check_choices(inputs)
    fit = read(FIT)
    scale = read(PARAM)["log_rms"]
    sim,raw = sources()
    # 在第一条轨迹上跑全部 56 个条件，并覆盖六段自然实录全部 1,969 帧。
    jobs = {}
    with ProcessPoolExecutor(workers) as pool:
        for k in [*raw,next(iter(sim))]:
            w,p,n,s = observed(k,raw) if k in raw else simulated(k,sim)
            if rows[k]["waves"]!=hash_array(w) or rows[k]["pilots"]!=hash_array(p) or (
                    rows[k]["noise"]!=n.tolist() or rows[k]["span"]!=s):
                raise ValueError("独立接收的输入不一致")
            shape = (1,1,1) if k in raw else w.shape[:3]
            jobs[k] = (shape,[pool.submit(live_stream,w[i,j,h],p[j],s,n[i],scale,fit["limits"])
                              for i,j,h in np.ndindex(shape)])
        packed = {}
        for k,(shape,tasks) in jobs.items():
            b,g = (np.stack(z) for z in zip(*(job.result() for job in tasks),strict=True))
            sig = [hash_array(t) for t in b]
            packed[k] = (b.reshape(*shape,*b.shape[1:]),g.reshape(*shape,-1),sig)
    results = {}
    for k,(b,g,sig) in packed.items():
        with np.load(SAVE/(k+".npz"),allow_pickle=False) as f:
            if not np.array_equal(g,f["active"][:,:,:g.shape[2]]):
                raise ValueError("在线开关与已存决定不一致")
        CACHE.mkdir(exist_ok=True)
        dest = CACHE/("live_"+k+".npz")
        old.main.trained.save(dest,decisions=b)
        results[k] = dict(sha256=digest(dest),streams=sig,frames=g.size,active=int(g.sum()))
    write_json(LIVE,dict(inputs=inputs,choices=digest(CHOICES),rows=results,commit=git_head()))


def run(mode,workers):
    inputs = manifest()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if inputs!=read(LOCK):
        raise ValueError("版本变动")
    verify_git([*inputs,LOCK.relative_to(ROOT).as_posix()])
    if mode=="fit":
        OUT.mkdir(exist_ok=True)
        levels,details = setup()
        dest = OUT/"training.npz"
        old.main.trained.save(dest,logp=levels)
        write_json(FIT,dict(inputs=inputs,sha256=digest(dest),commit=git_head(),**details))
        print(details["power_drop_db"])
    elif mode=="choose":
        prepare(inputs)
    elif mode=="live":
        live(inputs,workers)
    if manifest()!=inputs:
        raise ValueError("运行期间版本变化")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("seal","fit","choose","live"))
    cli.add_argument("--workers",type=int,default=8)
    args = cli.parse_args()
    run(args.mode,args.workers)
