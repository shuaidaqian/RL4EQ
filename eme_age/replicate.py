"""锁定 21 段帧龄算法，在另外 55 段轨迹重放，并检查预定的误码分辨尺度。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import math

import numpy as np

from eme_holdout import run as records
from eme_recovery.analysis import sign_tests
from eme_validation.analysis import holm
from . import run as first
from .analysis import compare,descriptive,validate,views
from .run import ROOT,bank,collect,digest,read,verify_git,write_json

PLAN = ROOT/"docs/protocols/eme_age55.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
STORE = ROOT/"artifacts"/PLAN.stem


def upper(w,n):
    """独立、成功率可异。若平均命中率不超过 1/2，给出上尾界。"""
    if not 0<=w<=n or n<=0:
        raise ValueError("命中数越界")
    if 2*w<=n:
        return 1.
    if w==n:
        return 2.**(-n)
    p = w/n
    return math.exp(-n*(p*math.log(2*p)+(1-p)*math.log(2*(1-p))))


def stability(e,dates,snrs):
    # 同一评分时刻的差，先按段取得净误码差整数，再判断尺度。
    vals = views(e)
    span = e.shape[2]
    def last(k):
        return vals[k][...,-5:].sum((2,4),dtype=np.int64)
    d = last(64)-last(24)
    result = {}
    for method,values in [("own",d[...,0]),("gap",d[...,1]-d[...,0])]:
        for db,col in zip(snrs,values.T,strict=True):
            def summary(delta):
                return dict(count=len(delta),hits=int((abs(delta)<span).sum()),
                            mean_bits=float(delta.mean()/span),
                            mean_abs_bits=float(abs(delta).mean()/span))
            item = summary(col)
            item["per_track"] = col.tolist()
            item["p"] = upper(item["hits"],len(col))
            item["sensitivity"] = {str(x):int((abs(col)<x*span).sum()) for x in (.5,2)}
            item["by_date"] = {day:summary(col[dates==day]) for day in sorted(set(dates.tolist()))}
            result[f"{method}_{db}"] = item
    for item,adj in zip(result.values(),holm([v["p"] for v in result.values()]),strict=True):
        item["holm"] = float(adj)
        item["supported"] = bool(adj<.05 and all(
            2*x["hits"]>x["count"] and abs(x["mean_bits"])<1
            for x in [item,*item["by_date"].values()]))
    return result


def manifest(p):
    a,b = read(first.LOCK),read(records.LOCK)
    if first.manifest()!=a or records.manifest()!=b:
        raise ValueError("帧龄算法或轨迹来源有变")
    template = read(first.PLAN)
    for key in ("arms","ages","frames","windows","first","snrs","acquisition"):
        if p[key]!=template[key]:
            raise ValueError("主实验与复核不一致")
    files = [PLAN,first.LOCK,first.OUT/"bank.json",first.OUT/"summary.json",
             records.LOCK,records.FOLDER/"run.json",ROOT/"eme_age/replicate.py"]
    return {x.relative_to(ROOT).as_posix():sha256(x.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for x in files}


def sources():
    samples = records.sources(read(records.LOCK))
    if Counter(k[:8] for k,_,_,_ in samples)!={"20250621":5,"20250911":37,"20250916":13}:
        raise ValueError("样本数有变")
    prior = read(first.OUT/"bank.json")["rows"]
    if set(prior)&{k for k,_,_,_ in samples} or {r["source"] for r in prior.values()}&{h for _,_,h,_ in samples}:
        raise ValueError("开发轨迹重复")
    return samples


def summarize(p,rows):
    archive,errors = {},[]
    for stamp in rows:
        path = OUT/(stamp+".npz")
        with np.load(path,allow_pickle=False) as pack:
            data = {k:pack[k] for k in pack.files}
        e = validate(data,p)
        errors.append(e)
        archive[stamp] = dict(sha256=digest(path),noise=data["noise"].tolist(),
                              errors=e[...,:64].sum((1,3)).tolist(),residual=float(data["residual"].max()))
    e = np.stack(errors)
    dates = np.array([k[:8] for k in rows])
    return dict(rows=archive,tests=sign_tests(compare(e,p),dates),
                secondary=stability(e,dates,p["snrs"]),
                by_day={d:descriptive(e[dates==d]) for d in sorted(set(dates))},
                bits_per_arm=int(len(e)*4*p["windows"]*64*768),**descriptive(e))


def run(mode):
    p = read(PLAN)
    inputs,samples = manifest(p),sources()
    if mode=="seal":
        write_json(LOCK,inputs)
        return
    if read(LOCK)!=inputs:
        raise ValueError("帧龄复核未锁定")
    verify_git([*inputs,*read(first.LOCK),LOCK.relative_to(ROOT).as_posix()])
    if mode=="bank":
        bank(p,inputs,OUT,STORE,samples)
        return
    saved = read(OUT/"bank.json")
    rows = saved["rows"]
    if saved["inputs"]!=inputs or list(rows)!=[v[0] for v in samples]:
        raise ValueError("刺激不对应")
    for (k,_,h,span),seed in zip(samples,p["seeds"],strict=True):
        if (rows[k]["source"],rows[k]["seed"],rows[k]["span"])!=(h,seed,span):
            raise ValueError("来源、种子或几何错配")
    if mode=="score":
        with ProcessPoolExecutor(4) as pool:
            collect(pool,p,OUT,STORE,rows)
    result = summarize(p,rows)
    if manifest(p)!=inputs:
        raise ValueError("版本已变")
    if mode=="score":
        write_json(OUT/"summary.json",result)
    elif read(OUT/"summary.json")!=result:
        raise ValueError("汇总复核失败")
    for group in ("tests","secondary"):
        print(group,[k for k,r in result[group].items() if r["supported"]])


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=("seal","bank","score","audit"))
    run(parser.parse_args().mode)
