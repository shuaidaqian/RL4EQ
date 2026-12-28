"""沿用已冻结的 50 千符号每秒干预和评分，入口绑定到校准的百径先验。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_age import run as age,replicate as rep,real as raw
from eme_age.analysis import validate,descriptive,compare
from eme_age.receiver import receive
from eme_projection import run as trained
from eme_recovery.analysis import sign_tests
from eme_transition import real,benchmark as dev
from eme_transition.train import ROOT,LAYOUT,read,bank,digest,write_json,verify_git,git_head

PLAN = ROOT/"docs/protocols/eme_integrated01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
STORE = ROOT/"artifacts"/PLAN.stem
OBS = ROOT/"docs/results/eme_integrated_real01"
PR = trained.FIT/"PR.npz"


def manifest():
    p = read(PLAN)
    if (p["prior"]!="PR" or trained.manifest(read(trained.PLAN))!=read(trained.LOCK)
            or raw.manifest()!=read(raw.LOCK)):
        raise ValueError("接收器、训练参数或前端有变")
    for k in ("snrs","ages","arms","frames","windows","acquisition","first"):
        if p[k]!=read(age.PLAN)[k]:
            raise ValueError("帧龄方案不符")
    files = [PLAN,trained.LOCK,raw.LOCK,trained.REAL/"summary.json",trained.OUT/"summary.json",
             ROOT/"eme_integrated/__init__.py",ROOT/"eme_integrated/run.py"]
    hashes = {f.relative_to(ROOT).as_posix():sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
              for f in files}
    hashes[PR.relative_to(ROOT).as_posix()] = digest(PR)
    return hashes


class PriorPool:
    """只给同一接收程序绑定 PR，复用原有窗口调度、标签隔离和评分。"""
    def __init__(self,pool):
        self.pool = pool

    def submit(self,worker,source,span,noise,arm,y,pilots):
        if not ((worker is age.receive and source==age.BUNDLE) or
                (worker is raw.worker and source==50)):
            raise ValueError("不支持的工作函数或场景")
        return self.pool.submit(receive,PR,span,noise,arm,y,pilots)


def summarize(p,rows):
    archive,counts = {},[]
    for name in rows:
        file = OUT/(name+".npz")
        with np.load(file,allow_pickle=False) as f:
            d = {k:f[k] for k in f.files}
        e = validate(d,p)
        archive[name] = dict(sha256=digest(file),noise=d["noise"].tolist(),
                             errors=e[...,:64].sum((1,3)).tolist(),residual=float(d["residual"].max()))
        counts.append(e)
    data = np.stack(counts)
    dates = np.array([key[:8] for key in rows])
    if len(set(dates))!=5 or len(data)!=76:
        raise ValueError("段数或日期错误")
    def subgroup(e):
        return {k:dict(mean=float(x.mean()),wins=int((x>0).sum()),ties=int((x==0).sum()))
                for k,x in compare(e,p).items()}
    return dict(rows=archive,tests=sign_tests(compare(data,p),dates),
                secondary=rep.stability(data,dates,p["snrs"]),
                groups={"A":subgroup(data[:21]),"B":subgroup(data[21:])},
                by_day={d:descriptive(data[dates==d]) for d in sorted(set(dates))},
                bits_per_arm=len(rows)*4*p["windows"]*64*768,**descriptive(data))


def measured(p,mode,inputs,workers):
    original = read(real.OUT/"summary.json")
    reference = read(trained.REAL/"summary.json")
    index = read(trained.PLAN)["arms"].index(p["prior"])
    if mode=="real":
        OBS.mkdir(exist_ok=True)
        if not (OBS/"run.json").exists():
            write_json(OBS/"run.json",dict(inputs=inputs,commit=git_head()))
        if read(OBS/"run.json")["inputs"]!=inputs:
            raise ValueError("实录版本不一致")
        files = {r["id"]:r for r in real.load()}
        span = read(real.OUT/"run.json")["span"]
        with ProcessPoolExecutor(workers) as pool:
            for k,row in original.items():
                path = OBS/(k+".npz")
                if path.exists():
                    continue
                front = real.Front(files[k])
                wave,known,meta = real.capture(front)
                if any(row[t]!=v for t,v in meta.items()) or len(wave)!=row["frames"]:
                    raise ValueError("原始捕获不符")
                def truth():
                    return np.stack([real.source(front.tx,i,i+1024)[LAYOUT.data]
                                     for i in range(real.HEADER,real.HEADER+len(wave)*1024,1024)])
                pack = raw.score_episode(PriorPool(pool),p,50,span,meta["noise"],wave,known,truth)
                trained.save(path,**pack)
                print(k,"完成",flush=True)
    if read(OBS/"run.json")["inputs"]!=inputs:
        raise ValueError("录波版本有变")
    rows = {}
    for k,row in original.items():
        n = row["frames"]
        path,old = (d/(k+".npz") for d in (OBS,trained.REAL))
        if digest(old)!=reference[k]["sha256"]:
            raise ValueError("先验参照不符")
        with np.load(path,allow_pickle=False) as f,np.load(old,allow_pickle=False) as g:
            e,short,blocks = f["full"],f["short"],f["blocks"]
            base = np.unpackbits(g["wrong"][index],axis=-1).sum(1)
            if (e.shape!=(3,n) or blocks.shape!=(n//64,3,93) or short.shape!=(3,5)
                    or not np.array_equal(e[0],base)
                    or not np.allclose(f["hz"],g["hz"][index],atol=1e-10,rtol=0)
                    or not 0<=f["residual"]<=1.05e-5 or not np.array_equal(e[:,:64],blocks[0,:,:64])):
                raise ValueError("没有复现百径先验的连续实录结果")
        r = dict(sha256=digest(path),frames=n,errors=e.sum(1).tolist(),blocks=n//64)
        for m in (3,5):
            r[f"last{m}"] = [a[:,-m:].sum(1).tolist() for a in (short,e)]
            r[f"blocks{m}"] = [blocks[...,j-m:j].sum((0,2)).tolist() for j in (93,88,64)]
        rows[k] = r
    return dict(rows=rows,stats=raw.aggregate(list(rows.values())))


def synthetic(p,mode,inputs,workers):
    samples = dev.sources(p)+rep.sources()
    if len(samples)!=76 or len({r[2] for r in samples})!=76:
        raise ValueError("轨迹数量或摘要不符")
    if mode=="bank":
        bank(p,inputs,OUT,STORE,samples)
        return
    source = read(OUT/"bank.json")
    rows = source["rows"]
    if list(rows)!=[r[0] for r in samples] or source["inputs"]!=inputs:
        raise ValueError("配对输入或顺序错误")
    for (k,_,h,span),seed in zip(samples,p["seeds"],strict=True):
        row = rows[k]
        if (row["source"],row["span"],row["seed"])!=(h,span,seed):
            raise ValueError("刺激不符")
    if mode=="score":
        with ProcessPoolExecutor(workers) as pool:
            age.collect(PriorPool(pool),p,OUT,STORE,rows)
    return summarize(p,rows)


def run(mode,workers):
    p,inputs = read(PLAN),manifest()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if inputs!=read(LOCK):
        raise ValueError("封存版本变化")
    verify_git([*inputs,*read(trained.LOCK),*read(age.LOCK),LOCK.relative_to(ROOT).as_posix()])
    if mode in ("real","check-real"):
        folder = OBS
        s = measured(p,mode,inputs,workers)
    else:
        folder = OUT
        s = synthetic(p,mode,inputs,workers)
    if mode=="bank":
        return
    if manifest()!=inputs:
        raise ValueError("运行期间版本变化")
    if mode in ("score","real"):
        write_json(folder/"summary.json",s)
    elif read(folder/"summary.json")!=s:
        raise ValueError("归档复核失败")
    print(mode,"已验证")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("seal","bank","score","audit","real","check-real"))
    parser.add_argument("--workers",type=int,default=8)
    args = parser.parse_args()
    run(args.mode,args.workers)
