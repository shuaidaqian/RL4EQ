"""在相同的参数网格上比较常数、单参数分档、联合分档和共享规则。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_age import run as age
from eme_long import tune
from eme_recovery.analysis import sign_tests
from eme_transition import real,benchmark as dev
from eme_transition.train import (ROOT,RULE,bank,digest,evaluate,git_head,
                                  read,verify_git,write_json)
from .policy import check,evaluation,fit,training,work

FIT = ROOT/"docs/protocols/eme_calfit01.json"
EVAL = ROOT/"docs/protocols/eme_caleval01.json"
TRAIN = ROOT/"docs/results"/FIT.stem
OUT = ROOT/"docs/results"/EVAL.stem
OBS = ROOT/"docs/results/eme_calreal01"


def manifest(plan):
    if age.manifest()!=read(age.LOCK) or tune.manifest()!=read(tune.LOCK):
        raise ValueError("先验或训练分组改变")
    files = [FIT,EVAL,age.LOCK,tune.LOCK,RULE,ROOT/"eme_holdout/controls.py",
             ROOT/"eme_transition/real.py",real.OUT/"summary.json",real.OUT/"run.json",
             *sorted((ROOT/"eme_calibration").glob("*.py"))]
    if plan==EVAL:
        if (manifest(FIT)!=read(FIT.with_suffix(".lock.json"))
                or summary(FIT,read(TRAIN/"bank.json")["rows"])!=read(TRAIN/"summary.json")):
            raise ValueError("训练版本有变")
        files.extend([FIT.with_suffix(".lock.json"),TRAIN/"summary.json"])
    return {f.relative_to(ROOT).as_posix():sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for f in files}


def designs(plan):
    p = read(plan)
    if plan==FIT:
        return training(p)
    return evaluation(p,read(TRAIN/"summary.json")["policy"])


def summary(plan,rows):
    p,arms = read(plan),designs(plan)
    folder = TRAIN if plan==FIT else OUT
    centers = read(RULE)["centers"]
    log,arr,noise = {},[],[]
    for k in rows:
        path = folder/(k+".npz")
        with np.load(path,allow_pickle=False) as f:
            a,n = f["data"],f["noise"]
        check(a,arms,n,centers,p["frames"])
        if len(n)!=4:
            raise ValueError("缺少信噪比档")
        e = a["errors"].sum(-1)
        log[k] = dict(sha256=digest(path),errors=e.tolist(),noise=n.tolist())
        arr.append(e)
        noise.append(n)
    e = np.stack(arr)
    if plan==FIT:
        return dict(rows=log,policy=fit(p,e,np.stack(noise),centers))
    dates = np.array([k[:8] for k in rows])
    if len(e)!=21 or len(set(dates))!=5:
        raise ValueError("日期或段数有变")
    n = 768*p["frames"]
    diffs = {k:(e[...,i]-e[...,j]).sum(1)/(4*n) for k,(i,j) in p["comparisons"].items()}
    return dict(rows=log,tests=sign_tests(diffs,dates),ber=(e.mean((0,1))/n).tolist(),
                by_day={d:(e[dates==d].mean(0)/n).tolist() for d in sorted(set(dates))},
                by_snr=(e.mean(0)/n).tolist(),bits_per_arm=int(len(e)*4*n))


def raw(mode,inputs):
    p = read(EVAL)
    arms = designs(EVAL)
    old = read(real.OUT/"summary.json")
    rule = read(RULE)
    span = read(real.OUT/"run.json")["span"]
    if mode=="score":
        OBS.mkdir(exist_ok=True)
        if not (OBS/"run.json").exists():
            write_json(OBS/"run.json",dict(inputs=inputs,commit=git_head(),arms=arms))
        if read(OBS/"run.json")["inputs"]!=inputs:
            raise ValueError("实录版本已有变动")
        items = {s["id"]:s for s in real.load()}
        with ProcessPoolExecutor(4) as pool:
            for name,row in old.items():
                target = OBS/(name+".npz")
                if target.exists():
                    continue
                front = real.Front(items[name])
                wave,pilots,meta = real.capture(front)
                if any(row[k]!=v for k,v in meta.items()) or row["frames"]!=len(wave):
                    raise ValueError("录波或导频发生变化")
                requests = [pool.submit(work,kind,span,rule,meta["noise"],beta,wave,pilots)
                            for kind,beta in arms]
                logs = real.judge(front,[job.result() for job in requests],arms)
                with target.open("xb") as f:
                    np.savez_compressed(f,data=logs)
                print(name,"完成",flush=True)
    if read(OBS/"run.json")["inputs"]!=inputs or manifest(EVAL)!=inputs:
        raise ValueError("输入有变")
    ref = p["arms"].index(["measured","published"])
    result = {}
    for name,row in old.items():
        path = OBS/(name+".npz")
        base = real.OUT/path.name
        if digest(base)!=row["sha256"]:
            raise ValueError("旧接收器档案改变")
        with np.load(path,allow_pickle=False) as f,np.load(base,allow_pickle=False) as orig:
            a = f["data"]
            for field in ("errors","first","hz","residual","beta","reset","q2"):
                if not np.array_equal(a[field][ref],orig["data"][field][0]):
                    raise ValueError("未复现实录主方法")
        check(a[None],arms,[row["noise"]],rule["centers"],row["frames"])
        result[name] = dict(sha256=digest(path),frames=row["frames"],noise=row["noise"],
                            errors=a["errors"].sum(1).tolist())
    return result


def run(stage,mode):
    plan = FIT if stage=="fit" else EVAL
    lock = plan.with_suffix(".lock.json")
    inputs,p = manifest(plan),read(plan)
    if mode=="seal":
        if stage=="real":
            raise ValueError("实录沿用评估协议")
        write_json(lock,inputs)
        return
    if read(lock)!=inputs:
        raise ValueError("已封存的版本不符")
    verify_git([*inputs,*read(age.LOCK),lock.relative_to(ROOT).as_posix()])
    if stage=="real":
        if mode=="bank":
            raise ValueError("实录无需合成刺激")
        folder = OBS
        result = raw(mode,inputs)
    else:
        folder,store = (TRAIN if stage=="fit" else OUT),ROOT/"artifacts"/plan.stem
        seq = tune.sources(p) if stage=="fit" else dev.sources(p)
        if mode=="bank":
            bank(p,inputs,folder,store,seq)
            return
        saved = read(folder/"bank.json")
        rows = saved["rows"]
        if saved["inputs"]!=inputs or list(rows)!=[s[0] for s in seq]:
            raise ValueError("刺激顺序错误")
        for (key,_,h,span),seed in zip(seq,p["seeds"],strict=True):
            r = rows[key]
            if (r["source"],r["span"],r["seed"])!=(h,span,seed):
                raise ValueError("来源不一致")
        if mode=="score":
            settings = designs(plan)
            with ProcessPoolExecutor(4) as pool:
                for name,r in rows.items():
                    target = folder/(name+".npz")
                    if not target.exists():
                        evaluate(pool,p,r,store/target.name,target,work,settings)
        result = summary(plan,rows)
    if manifest(plan)!=inputs:
        raise ValueError("运行期版本发生变化")
    if mode=="score":
        write_json(folder/"summary.json",result)
    elif read(folder/"summary.json")!=result:
        raise ValueError("结果复核失败")
    print(plan.stem,stage,"完成")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage",choices=("fit","eval","real"))
    parser.add_argument("mode",choices=("seal","bank","score","audit"))
    args = parser.parse_args()
    run(args.stage,args.mode)
