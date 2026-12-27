"""平稳高斯系数预测的训练、五日比较及同条件实录回溯。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np

from eme_change import run as change
from eme_long import tune
from eme_recovery.analysis import sign_tests
from eme_transition import benchmark as dev, real
from eme_transition.train import (ROOT, RULE, bank, digest, evaluate, git_head, index,
                                  read, validate, verify_git, write_json)
from .receiver import work

FIT = ROOT/"docs/protocols/eme_linear_fit01.json"
EVAL = ROOT/"docs/protocols/eme_linear_eval01.json"
TRAIN = ROOT/"docs/results"/FIT.stem
OUT = ROOT/"docs/results"/EVAL.stem
OBS = ROOT/"docs/results/eme_linear_real01"


def manifest(p):
    if (change.manifest()!=read(change.LOCK) or tune.manifest()!=read(tune.LOCK)
            or dev.manifest()!=read(dev.LOCK)):
        raise ValueError("原接收机或分组改变")
    paths = [FIT,EVAL,change.LOCK,tune.LOCK,dev.LOCK,RULE,dev.POLICY,ROOT/"eme_recovery/analysis.py",
             ROOT/"eme_validation/analysis.py",ROOT/"eme_transition/real.py",
             ROOT/"eme_stream/replay.py",real.OUT/"run.json",real.OUT/"summary.json",
             *sorted((ROOT/"eme_linear").glob("*.py"))]
    if p==EVAL:
        if manifest(FIT)!=read(FIT.with_suffix(".lock.json")):
            raise ValueError("训练程序不符")
        if fitting(read(FIT),read(TRAIN/"bank.json")["rows"])!=read(TRAIN/"summary.json"):
            raise ValueError("未复现训练")
        paths.extend([FIT.with_suffix(".lock.json"),TRAIN/"summary.json"])
    return tune.hashes(paths)


def arm(method,beta):
    return ("fixed" if method=="stationary" else "posterior",(method,beta))


def designs(plan):
    if plan["experiment"]==FIT.stem:
        return [arm(k,b) for k in plan["kinds"] for b in plan["discounts"]]
    public = read(dev.POLICY)["policy"]
    selected = read(TRAIN/"summary.json")["policy"]
    if not public["centers"]==selected["centers"]==read(RULE)["centers"]:
        raise ValueError("估噪分档改变")
    settings = []
    for method,choice in plan["arms"]:
        if choice=="shared":
            beta = public["discount"]["shared"]
        elif choice=="fitted":
            beta = selected["discount"][method]
        elif choice=="unit":
            beta = 1.
        else:
            raise ValueError("未登记的折扣")
        settings.append(arm(method,beta))
    return settings


def checks(a,noise,frames,settings):
    validate(a)
    if a.shape!=(len(noise),len(settings),frames):
        raise ValueError("采样数不符")
    slots = index(noise,read(RULE)["centers"])
    for j,(kind,(mode,value)) in enumerate(settings):
        target = np.full(len(noise),value) if np.isscalar(value) else np.array(value)[slots]
        if not np.all(a["beta"][:,j]==target[:,None]):
            raise ValueError("估噪分档或历史折扣不符")
        for k in range(j):
            if kind==settings[k][0] and not np.array_equal(a[:,j,0]["errors"],a[:,k,0]["errors"]):
                raise ValueError("同类首帧不一致")
            if mode==settings[k][1][0]:
                mask = a["beta"][:,k,0]==target
                if not np.array_equal(a[mask,j],a[mask,k]):
                    raise ValueError("相同配置与同输入的结果不一致")


def arrays(folder,plan,rows):
    settings = designs(plan)
    archive,noise,records = {},[],[]
    for name in rows:
        path = folder/(name+".npz")
        with np.load(path,allow_pickle=False) as f:
            a,n = f["data"],f["noise"]
        if n.shape!=(4,):
            raise ValueError("缺档")
        checks(a,n,plan["frames"],settings)
        archive[name] = dict(sha256=digest(path),noise=n.tolist(),errors=a["errors"].sum(-1).tolist())
        records.append(a["errors"].copy())
        noise.append(n)
    return archive,np.stack(records),np.stack(noise)


def fitting(plan,rows):
    archive,e,n = arrays(TRAIN,plan,rows)
    policy = tune.select(plan,e.sum(-1),n,read(RULE)["centers"])
    return dict(rows=archive,policy=policy)


def comparison(plan,rows):
    archive,e,n = arrays(OUT,plan,rows)
    dates = np.array([s[:8] for s in archive])
    if len(archive)!=21 or len(set(dates.tolist()))!=5:
        raise ValueError("轨迹不全")
    contrasts = {}
    for k,(i,j) in plan["comparisons"].items():
        contrasts[k] = (e[:,:,i].sum((1,2))-e[:,:,j].sum((1,2)))/(4*768*plan["frames"])
    daily = {day:(e[dates==day].mean((0,3))/768).tolist() for day in sorted(set(dates.tolist()))}
    return dict(rows=archive,tests=sign_tests(contrasts,dates),by_day=daily,
                bits=21*4*768*plan["frames"],by_snr=(e.mean((0,3))/768).tolist(),
                first=(e[...,0].mean(0)/768).tolist(),late=(e[...,500:].mean((0,3))/768).tolist(),
                ber=(e.mean((0,1,3))/768).tolist())


def trial(p,plan,inputs,mode):
    folder = TRAIN if p==FIT else OUT
    store = ROOT/"artifacts"/p.stem
    sources = tune.sources(plan) if p==FIT else dev.sources(plan)
    if mode=="bank":
        bank(plan,inputs,folder,store,sources)
        return
    saved = read(folder/"bank.json")
    rows = saved["rows"]
    if saved["inputs"]!=inputs or list(rows)!=[s[0] for s in sources]:
        raise ValueError("库版本或内容变化")
    for (name,_,expected,span),seed in zip(sources,plan["seeds"],strict=True):
        r = rows[name]
        if (r["source"],r["span"],r["seed"])!=(expected,span,seed):
            raise ValueError("输入来源错误")
    if mode=="score":
        settings = designs(plan)
        with ProcessPoolExecutor(4) as pool:
            for name,row in rows.items():
                dest = folder/(name+".npz")
                if not dest.exists():
                    evaluate(pool,plan,row,store/dest.name,dest,work,settings)
    summary = (fitting if p==FIT else comparison)(plan,rows)
    if inputs!=manifest(p):
        raise ValueError("运行时版本改变")
    if mode=="score":
        write_json(folder/"summary.json",summary)
    elif read(folder/"summary.json")!=summary:
        raise ValueError("复算不一致")
    print(summary["policy"]["discount"] if p==FIT else summary["ber"])


def recording(plan,inputs,mode):
    settings = designs(plan)
    previous = read(real.OUT/"summary.json")
    span = read(real.OUT/"run.json")["span"]
    if mode=="score":
        OBS.mkdir(exist_ok=True)
        if not (OBS/"run.json").exists():
            write_json(OBS/"run.json",dict(inputs=inputs,commit=git_head(),settings=settings))
        items = {s["id"]:s for s in real.load()}
        with ProcessPoolExecutor(3) as pool:
            for name,row in previous.items():
                dest = OBS/(name+".npz")
                if dest.exists():
                    continue
                front = real.Front(items[name])
                wave,pilots,meta = real.capture(front)
                if any(row[k]!=v for k,v in meta.items()) or row["frames"]!=len(wave):
                    raise ValueError("实录或导频发生变化")
                jobs = [pool.submit(work,k,span,read(RULE),meta["noise"],opt,wave,pilots)
                        for k,opt in settings]
                a = real.judge(front,[f.result() for f in jobs],settings)
                with dest.open("xb") as f:
                    np.savez_compressed(f,data=a)
                print(name,a["errors"].sum(1).tolist(),flush=True)
    if read(OBS/"run.json")["inputs"]!=inputs or manifest(EVAL)!=inputs:
        raise ValueError("实录版本不符")
    result = {}
    for name,row in previous.items():
        p = OBS/(name+".npz")
        ref = real.OUT/p.name
        if digest(ref)!=row["sha256"]:
            raise ValueError("旧存档改变")
        with np.load(p,allow_pickle=False) as f,np.load(ref,allow_pickle=False) as g:
            a = f["data"]
            if not np.array_equal(a[0],g["data"][0]):
                raise ValueError("未复现旧主方法")
        checks(a[None],np.array([row["noise"]]),row["frames"],settings)
        result[name] = dict(frames=row["frames"],noise=row["noise"],sha256=digest(p),
                            errors=a["errors"].sum(-1).tolist())
    if mode=="score":
        write_json(OBS/"summary.json",result)
    elif read(OBS/"summary.json")!=result:
        raise ValueError("实录复算不一致")


def run(stage,mode):
    p = FIT if stage=="fit" else EVAL
    lock = p.with_suffix(".lock.json")
    inputs,plan = manifest(p),read(p)
    if mode=="seal":
        write_json(lock,inputs)
        return
    if inputs!=read(lock):
        raise ValueError("方案或权重不一致")
    verify_git([*inputs,lock.relative_to(ROOT).as_posix()])
    if stage=="real":
        if mode not in ("score","audit"):
            raise ValueError("实录无需生成载荷")
        recording(plan,inputs,mode)
    else:
        trial(p,plan,inputs,mode)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=["fit","eval","real"])
    parser.add_argument("mode",choices=["seal","bank","score","audit"])
    args = parser.parse_args()
    run(args.stage,args.mode)
