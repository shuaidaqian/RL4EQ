"""固定百径接收先验，另以 55 段轨迹和六段原始录波复核变化恢复。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_recovery.analysis import sign_tests
from eme_innovation import run as dev,challenge
from eme_innovation.receiver import receive,DTYPE
from eme_transition import real
from eme_transition.train import ROOT,LAYOUT,read,write_json,verify_git,digest,bank,git_head
from lunar_switching import real as switches
from . import run as core

PLAN = ROOT/"docs/protocols/eme_integrated_change01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
STORE = ROOT/"artifacts"/PLAN.stem
OBS = ROOT/"docs/results/eme_integrated_change_real01"


def manifest():
    if core.manifest()!=read(core.LOCK) or dev.manifest()!=read(dev.LOCK):
        raise ValueError("原有先验或判别程序变化")
    cfg,p = read(dev.PLAN),read(PLAN)
    for k in ("snrs","first","acquisition","cases","length","onset","slope","jump_pi",
              "attenuation","hold","lag"):
        if p[k]!=cfg[k]:
            raise ValueError("干预与原方案不对应")
    files = [PLAN,core.LOCK,dev.LOCK,dev.OUT/"summary.json",core.trained.REAL/"summary.json",
             switches.PLAN,ROOT/"lunar_switching/real.py",ROOT/"eme_integrated/change.py"]
    return {f.relative_to(ROOT).as_posix():sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for f in files}


class Bound:
    def __init__(self,pool):
        self.pool = pool

    def submit(self,fn,path,span,noise,arm,y,pilots):
        if fn is not receive or path!=dev.BUNDLE:
            raise ValueError("工作入口错误")
        return self.pool.submit(receive,core.PR,span,noise,arm,y,pilots)


def verify(w,d):
    if (w.shape!=d.shape+(96,) or w.dtype!=np.uint8 or d.dtype!=DTYPE or d.shape[-2]!=3
            or not all(np.isfinite(d[k]).all() for k in DTYPE.names)
            or not (0<=d["residual"].min()<=d["residual"].max()<=1.05e-5)
            or not np.all(w[...,0:1,0,:]==w[...,1:,0,:])
            or d["renewed"][...,:2,:].any() or d["renewed"][...,0].any()
            or not np.array_equal(d["renewed"],d["strength"]==0)
            or not np.array_equal(d["renewed"][...,2,:],d["log_ratio"][...,2,:]>np.log(49))):
        raise ValueError("判决、响应或初始状态不符")
    return np.unpackbits(w,axis=-1).sum(-1,dtype=np.int32)


def check(pack):
    w,d,n = (pack[k] for k in ("wrong","diag","noise"))
    if (d.shape!=(4,2,5,3,64) or n.shape!=(4,) or not np.isfinite(n).all() or n.min()<=0
            or not np.all(w[:,:,1:,:,:32]==w[:,:,:1,:,:32])
            or not np.all(d[:,:,1:,:,:32]==d[:,:,:1,:,:32])):
        raise ValueError("估噪、窗口或公共前缀不符")
    return verify(w,d)


def summary(p,rows):
    items,data,events = {},[],[]
    for k in rows:
        path = OUT/(k+".npz")
        with np.load(path,allow_pickle=False) as f:
            pack = {j:f[j] for j in f.files}
        e = check(pack)
        data.append(e)
        events.append(pack["diag"]["renewed"])
        items[k] = dict(sha256=digest(path),noise=pack["noise"].tolist(),
                        early=e[...,32:48].sum((0,1,4)).tolist())
    e,d = np.stack(data),np.stack(events)
    dates = np.array([k[:8] for k in rows])
    out,metrics = {},{}
    for t,case in enumerate(p["cases"]):
        out[case] = {}
        for win,(i,j) in dict(early=(32,48),late=(48,64),all=(0,64),event=(32,33),
                              after1_3=(33,36),after4_7=(36,40),after8_15=(40,48)).items():
            a = e[:,:,:,t,:,i:j]
            out[case][win] = dict(ber=(a.mean((0,1,2,4))/768).tolist(),
                                   counts=a.sum((0,1,2,4)).tolist(),
                                   bits=int(a.size//3*768),
                                   by_snr=(a.mean((0,2,4))/768).tolist(),
                                   renewals=d[:,:,:,t,:,i:j].sum((0,1,2,4)).tolist())
        if t:
            x = e[:,:,:,t,:,32:48]
            for label,(i,j) in p["comparisons"].items():
                metrics[case+"_"+label] = (x[...,i,:]-x[...,j,:]).mean((1,2,3))/768
    return dict(rows=items,windows=out,tests=sign_tests(metrics,dates))


def synthetic(mode,p,inputs,workers):
    src = core.rep.sources()
    if len(src)!=55 or any(k in read(dev.OUT/"bank.json")["rows"] for k,_,_,_ in src):
        raise ValueError("轨迹分组不对")
    if mode=="bank":
        bank(p,inputs,OUT,STORE,src)
        return
    stored = read(OUT/"bank.json")
    rows = stored["rows"]
    if stored["inputs"]!=inputs or list(rows)!=[r[0] for r in src]:
        raise ValueError("登记不符")
    for (k,_,h,span),seed in zip(src,p["seeds"],strict=True):
        if (rows[k]["source"],rows[k]["span"],rows[k]["seed"])!=(h,span,seed):
            raise ValueError("配对刺激不符")
    if mode=="score":
        with ProcessPoolExecutor(workers) as pool:
            for j,(k,track,h,span) in enumerate(src):
                path = OUT/(k+".npz")
                stim = STORE/path.name
                if digest(stim)!=rows[k]["sha256"] or digest(track)!=h:
                    raise ValueError("输入轨迹或刺激不符")
                if path.exists():
                    with np.load(path,allow_pickle=False) as f:
                        check(f)
                    continue
                with np.load(stim,allow_pickle=False) as f:
                    x,y,n = (f[a] for a in ("tx","signal","noise"))
                local = dict(p,signs=p["signs"][::-1] if j%2 else p["signs"])
                aux = challenge.delayed(p,np.load(track,allow_pickle=False),x)
                result = challenge.replay(Bound(pool),local,span,x,y,aux,n)
                check(result)
                core.trained.save(path,**result)
                print(k,"完成",flush=True)
    return summary(p,rows)


def phase(wave,schedule,sign):
    step = np.zeros(wave.size,dtype=int)
    for ev in schedule:
        step[ev["sample"]] = 1 if ev["on"] else -1
    active = np.cumsum(step)
    if active.min()<0 or active.max()>1 or abs(sign)!=1:
        raise ValueError("相位开关序列错误")
    return wave*np.exp(.5j*np.pi*sign*active.reshape(wave.shape))


def raw_one(pool,p,k,row,span,schedule):
    path = OBS/(k+".npz")
    if path.exists():
        return
    front = real.Front(next(r for r in real.load() if r["id"]==k))
    y,pilots,meta = real.capture(front)
    if len(y)!=row["frames"] or any(row[a]!=v for a,v in meta.items()):
        raise ValueError("实录条件变化")
    waves = [y,*[switches.rotate(y,schedule,sign*7,50000) for sign in (1,-1)],
             *[phase(y,schedule,sign) for sign in (1,-1)]]
    jobs = [pool.submit(receive,core.PR,span,row["noise"],arm,w,pilots)
            for w in waves for arm in p["arms"]]
    bits,diag = (np.stack(v) for v in zip(*(task.result() for task in jobs),strict=True))
    tx = np.stack([real.source(front.tx,i,i+1024)[LAYOUT.data] for i in
                   range(real.HEADER,real.HEADER+len(y)*1024,1024)])
    wrong = bits.reshape(5,3,len(y),96)^np.packbits(tx>0,axis=-1)
    core.trained.save(path,wrong=wrong,diag=diag.reshape(5,3,len(y)),
                      decisions=np.array([sha256(u.tobytes()).hexdigest() for u in bits]).reshape(5,3))
    print(k,"完成",flush=True)


def measured(mode,p,inputs,workers):
    orig = read(real.OUT/"summary.json")
    old = read(core.trained.REAL/"summary.json")
    events = {k:switches.events(r["frames"],read(switches.PLAN)) for k,r in orig.items()}
    if mode=="real":
        OBS.mkdir(exist_ok=True)
        if not (OBS/"run.json").exists():
            write_json(OBS/"run.json",dict(inputs=inputs,commit=git_head()))
        if read(OBS/"run.json")["inputs"]!=inputs:
            raise ValueError("实录版本不同")
        span = read(real.OUT/"run.json")["span"]
        with ProcessPoolExecutor(workers) as pool:
            for k,row in orig.items():
                raw_one(pool,p,k,row,span,events[k])
    if read(OBS/"run.json")["inputs"]!=inputs:
        raise ValueError("实录协议变化")
    rows = {}
    for k,r in orig.items():
        path,ref = (d/(k+".npz") for d in (OBS,core.trained.REAL))
        if digest(ref)!=old[k]["sha256"]:
            raise ValueError("实录主接收器存档有变")
        with np.load(path,allow_pickle=False) as f,np.load(ref,allow_pickle=False) as g:
            w,d = f["wrong"],f["diag"]
            e = verify(w,d)
            start = events[k][0]["sample"]//1024
            if (e.shape!=(5,3,r["frames"]) or f["decisions"][0,0]!=g["decisions"][3]
                    or not np.array_equal(w[0,0],g["wrong"][3])
                    or not np.all(w[1:,:,:start]==w[:1,:,:start])):
                raise ValueError("参照或受扰前判决有变")
        ix = np.concatenate([ev["sample"]//1024+np.arange(16) for ev in events[k]])
        if ix.max()>=r["frames"] or len(set(ix))!=len(ix):
            raise ValueError("窗口重叠或越界")
        rows[k] = dict(sha256=digest(path),frames=r["frames"],events=events[k],
                       errors=e.sum(2).tolist(),early=e[...,ix].sum(2).tolist(),
                       renewals=d["renewed"][...,ix].sum(2).tolist())
    return dict(rows=rows,conditions=["natural","+7","-7","+pi/2","-pi/2"])


def run(mode,workers):
    p,inputs = read(PLAN),manifest()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if read(LOCK)!=inputs:
        raise ValueError("封存版本发生变化")
    verify_git([*inputs,*read(dev.LOCK),LOCK.relative_to(ROOT).as_posix()])
    if mode in ("real","check-real"):
        path,s = OBS/"summary.json",measured(mode,p,inputs,workers)
    else:
        path,s = OUT/"summary.json",synthetic(mode,p,inputs,workers)
    if mode=="bank":
        return
    if manifest()!=inputs:
        raise ValueError("运行期间版本变化")
    if mode in ("score","real"):
        write_json(path,s)
    elif s!=read(path):
        raise ValueError("复核失败")
    print(mode,"完成")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode",choices=("seal","bank","score","audit","real","check-real"))
    cli.add_argument("--workers",type=int,default=4)
    args = cli.parse_args()
    run(args.mode,args.workers)
