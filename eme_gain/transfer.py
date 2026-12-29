"""事先规定额外两种强度，在另外 55 个时段配对复核。原始 BPSK 单列。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_innovation import challenge
from eme_recovery.analysis import sign_tests
from eme_transition import real
from eme_transition.train import ROOT,LAYOUT,bank,read,write_json,digest,git_head,verify_git
from . import development as dev
from .development import main,change
from .receiver import receive
from .scale import PARAM

PLAN = ROOT/"docs/protocols/eme_gain_transfer01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
OBS = ROOT/"docs/results/eme_gain_real01"
STORE = ROOT/"artifacts"/PLAN.stem


def manifest():
    if dev.manifest()!=read(dev.LOCK):
        raise ValueError("幅度机制或原接收机变动")
    a,p = read(change.PLAN),read(PLAN)
    if any(p[k]!=a[k] for k in ("snrs","first","acquisition","frames","length","offsets","signs",
                                 "onset","slope","jump_pi","attenuation","hold","lag")):
        raise ValueError("与此前回放的变化条件不对应")
    if (p["arms"]!=read(dev.PLAN)["arms"] or p["cases"]!=a["cases"]+list(p["extra"])
            or p["focus"]!=["gain","mild","deep"] or p["prior"]!="PR"):
        raise ValueError("方案与筛查或变化顺序不符")
    files = [PLAN,dev.LOCK,dev.OUT/"summary.json",change.OUT/"bank.json",change.OBS/"summary.json",
             ROOT/"eme_gain/transfer.py"]
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in files}


def selected():
    report = read(dev.OUT/"summary.json")
    errors = np.asarray(report["windows"]["early"]["counts"],dtype=np.int64)
    net = errors[1,0]-errors[1]-np.maximum(errors[0]-errors[0,0],0)
    if net.max()<=0 or read(dev.PLAN)["arms"][int(net.argmax())]!=report["select"]:
        raise ValueError("没有按事前准则入选的候选")
    return int(net.argmax())


def extend(plan,waves,clean,add):
    """同一噪声只加入一次。额外衰减只乘在无噪卷积输出上。"""
    if (clean.shape!=(2,64,1024) or add.shape!=clean.shape or waves.shape!=(2,5,64,1024)
            or not np.array_equal(waves[:,0],clean+add)):
        raise ValueError("未变化的波形不一致")
    out = [waves]
    for factor,duration in plan["extra"].values():
        z = clean.copy()
        for row,offset in zip(z,plan["offsets"],strict=True):
            start = plan["onset"]*1024+offset
            stop = start+duration*1024
            if not (0<factor<1 and 0<=start<stop<=row.size):
                raise ValueError("无效的幅度或持续时长")
            row.reshape(-1)[start:stop] *= factor
        out.append((z+add)[:,None])
    return np.concatenate(out,axis=1)


def replay(pool,p,span,tx,y,aux,z):
    start = p["acquisition"]*1024
    x,clean,unit = (a[start:].reshape(2,64,1024) for a in (tx,y,z))
    pilots = x[:,:,LAYOUT.pilots].copy()
    results,noise = [],[]
    scale = read(PARAM)["log_rms"]
    inputs = challenge.stimulus(p,tx,y,aux,z)
    for db,(n,waves) in zip(p["snrs"],inputs,strict=True):
        obs = extend(p,waves,clean,unit*10**(-db/20.))
        noise.append(n)
        tasks = [pool.submit(receive,main.PR,span,n,(scale,mode),wave,pilots[j])
                 for j,chunk in enumerate(obs) for wave in chunk for mode in p["arms"]]
        results.extend(r.result() for r in tasks)
    ref = np.packbits(x[:,:,LAYOUT.data]>0,axis=-1)
    shape = (4,2,7,3,64)
    b,d = (np.stack(z) for z in zip(*results,strict=True))
    wrong = b.reshape(*shape,96)^ref[None,:,None,None]
    dev.validate(wrong,d.reshape(shape),np.array(noise),shape)
    return dict(wrong=wrong,diag=d.reshape(shape),noise=np.array(noise))


def analyze(p,rows):
    report = dev.summarize(OUT,rows,(4,2,7,3,64))
    k = selected()
    report["selected"] = p["arms"][k]
    report["cases"] = p["cases"]
    err = np.array([r["counts"] for r in report["rows"].values()],dtype=np.int64)
    differences = {}
    for case in p["focus"]:
        x = err[:,p["cases"].index(case)]
        for j in (0,3-k):
            differences[case+"_"+p["arms"][j]] = (x[:,j]-x[:,k])/(4*2*16*768)
    report["tests"] = sign_tests(differences,np.array([k[:8] for k in rows]))
    return report


def synthetic(mode,p,inputs,workers):
    src = main.rep.sources()
    old = read(change.OUT/"bank.json")["rows"]
    if (len(src)!=55 or list(old)!=[r[0] for r in src]
            or set(old).intersection(read(dev.OUT/"summary.json")["rows"])
            or any(old[k]["source"]!=h for k,_,h,_ in src)):
        raise ValueError("与筛查时段有交集或轨迹有变")
    if mode=="bank":
        bank(p,inputs,OUT,STORE,src)
        return
    stored = read(OUT/"bank.json")
    rows = stored["rows"]
    if stored["inputs"]!=inputs or list(rows)!=list(old):
        raise ValueError("登记清单不符")
    for (k,_,h,span),seed in zip(src,p["seeds"],strict=True):
        if (rows[k]["source"],rows[k]["span"],rows[k]["seed"])!=(h,span,seed):
            raise ValueError("轨迹或载荷不符")
    if mode=="score":
        with ProcessPoolExecutor(workers) as pool:
            for j,(k,track,h,span) in enumerate(src):
                path = OUT/(k+".npz")
                stim = STORE/path.name
                if digest(stim)!=rows[k]["sha256"] or digest(track)!=h:
                    raise ValueError("输入摘要变化")
                if path.exists():
                    with np.load(path,allow_pickle=False) as f:
                        dev.validate(f["wrong"],f["diag"],f["noise"],(4,2,7,3,64))
                    continue
                with np.load(stim,allow_pickle=False) as f:
                    x,y,n = (f[a] for a in ("tx","signal","noise"))
                local = dict(p,signs=p["signs"][::-1] if j%2 else p["signs"])
                aux = challenge.delayed(p,np.load(track,allow_pickle=False),x)
                result = replay(pool,local,span,x,y,aux,n)
                main.trained.save(path,**result)
                print(k,"完成",flush=True)
    return analyze(p,rows)


def raw_one(pool,p,k,row,span,schedule):
    dest = OBS/(k+".npz")
    if dest.exists():
        return
    front = real.Front(next(r for r in real.load() if r["id"]==k))
    y,known,meta = real.capture(front)
    if len(y)!=row["frames"] or any(row[a]!=v for a,v in meta.items()):
        raise ValueError("实录条件与先前记录不符")
    waves = [y,*[change.switches.rotate(y,schedule,i*7,50000) for i in (1,-1)],
             *[change.phase(y,schedule,i) for i in (1,-1)]]
    s = read(PARAM)["log_rms"]
    jobs = [pool.submit(receive,main.PR,span,meta["noise"],(s,mode),w,known)
            for w in waves for mode in p["arms"]]
    b,d = (np.stack(v) for v in zip(*(r.result() for r in jobs),strict=True))
    bits = b.reshape(5,3,len(y),96)
    # 已有的六段原始波形只在全部任务给出判决后读取未知数据。
    tx = np.stack([real.source(front.tx,i,i+1024)[LAYOUT.data] for i in
                   range(real.HEADER,real.HEADER+len(y)*1024,1024)])
    w = bits^np.packbits(tx>0,axis=-1)
    sig = np.array([sha256(u.tobytes()).hexdigest() for u in b]).reshape(5,3)
    main.trained.save(dest,wrong=w,diag=d.reshape(5,3,len(y)),decisions=sig)
    print(k,"完成",flush=True)


def observed(mode,p,inputs,workers):
    archive = read(change.OBS/"summary.json")
    old = archive["rows"]
    src = read(real.OUT/"summary.json")
    if set(old)!=set(src) or len(old)!=6:
        raise ValueError("原始录波条数不符")
    if mode=="real":
        OBS.mkdir(exist_ok=True)
        if not (OBS/"run.json").exists():
            write_json(OBS/"run.json",dict(inputs=inputs,commit=git_head()))
        if read(OBS/"run.json")["inputs"]!=inputs:
            raise ValueError("原始波形复核版本不符")
        with ProcessPoolExecutor(workers) as pool:
            for k,row in src.items():
                raw_one(pool,p,k,row,read(real.OUT/"run.json")["span"],old[k]["events"])
    if read(OBS/"run.json")["inputs"]!=inputs:
        raise ValueError("实录版本不一致")
    rows = {}
    for k,r in old.items():
        dest,ref = (folder/(k+".npz") for folder in (OBS,change.OBS))
        if digest(ref)!=r["sha256"]:
            raise ValueError("实录 SP 参照改变")
        with np.load(dest,allow_pickle=False) as f,np.load(ref,allow_pickle=False) as g:
            w,d = f["wrong"],f["diag"]
            if (not np.array_equal(w[:,0],g["wrong"][:,2]) or
                    not np.array_equal(f["decisions"][:,0],g["decisions"][:,2])
                    or not np.all(w[1:,:,:40]==w[:1,:,:40])):
                raise ValueError("原 SP 判决没有逐位复现")
            e = dev.validate(w[None,None],d[None,None],np.array([src[k]["noise"]]),
                             (1,1,5,3,r["frames"]))[0,0]
        ix = np.concatenate([ev["sample"]//1024+np.arange(16) for ev in r["events"]])
        rows[k] = dict(sha256=digest(dest),frames=r["frames"],errors=e.sum(2).tolist(),
                       early=e[...,ix].sum(2).tolist(),renewals=d["renewed"].sum(-1).tolist(),
                       mean_gain=d["gain"].mean(-1).tolist())
    return dict(conditions=archive["conditions"],arms=p["arms"],selected=p["arms"][selected()],rows=rows)


def run(mode,workers):
    p,inputs = read(PLAN),manifest()
    selected()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if read(LOCK)!=inputs:
        raise ValueError("封存版本已变")
    verify_git([*inputs,LOCK.relative_to(ROOT).as_posix()])
    if mode in ("real","check-real"):
        path,s = OBS/"summary.json",observed(mode,p,inputs,workers)
    else:
        path,s = OUT/"summary.json",synthetic(mode,p,inputs,workers)
    if mode=="bank":
        return
    if manifest()!=inputs:
        raise ValueError("运行中版本变化")
    if mode in ("score","real"):
        write_json(path,s)
    elif read(path)!=s:
        raise ValueError("复核失败")
    print(mode,"完成")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("seal","bank","score","audit","real","check-real"))
    cli.add_argument("--workers",type=int,default=8)
    args = cli.parse_args()
    run(args.mode,args.workers)
