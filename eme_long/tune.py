"""相同训练次数和同一折扣网格的平行基线。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np

from eme_holdout import run as confirm
from eme_holdout.controls import worker
from eme_transition import train
from eme_transition.train import (ROOT, RULE, bank, digest, evaluate, index, key, read,
                                  validate, verify_git, write_json)


PLAN = ROOT/"docs/protocols/eme_long_tune01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
STORE = ROOT/"artifacts"/PLAN.stem


def hashes(paths):
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in paths}


def manifest():
    if confirm.manifest() != read(confirm.LOCK):
        raise ValueError("原对照版本已变")
    return hashes([PLAN,confirm.LOCK,train.LOCK,train.SOURCE,RULE,ROOT/"eme_long/__init__.py",ROOT/"eme_long/tune.py"])


def sources(plan):
    rows = read(train.SOURCE)["records"]
    data = []
    for stamp in train.groups()["training"]:
        if not stamp.startswith("2025-09-10T"):
            raise ValueError("混入其他日期")
        name = key(stamp)
        row = rows[stamp]
        data.append((name, ROOT/"artifacts"/plan["trajectories"]/(name+".npy"),
                     row["trajectory_sha256"],row["geo"]["span_hz"]))
    return data


def dispatch(kind, span, rule, noise, option, waves, pilots):
    name, beta = option
    method = "edge_shared" if name == "edge" else "shared"
    table = dict(centers=rule["centers"],discount={"shared":[beta]*len(rule["centers"])})
    return worker(kind, span, rule, noise, (method,table), waves, pilots)


def select(plan, error, noise, centers):
    opts = plan["discounts"]
    counts = error.reshape(*noise.shape,len(plan["kinds"]),len(opts))
    slots = np.stack([index(ns,centers) for ns in noise])
    policies = {kind:[] for kind in plan["kinds"]}
    fit = plan["fit"]
    diagnostics = []
    for n in range(len(centers)):
        pack = counts[:fit][slots[:fit]==n]
        if len(pack)==0:
            raise ValueError("某估噪档缺少训练样本")
        total = pack.sum(0)
        diagnostics.append(dict(n=len(pack),counts=total.tolist()))
        for kind, losses in zip(plan["kinds"],total,strict=True):
            j = min(range(len(opts)), key=lambda k:(losses[k],abs(opts[k]-.5),opts[k]))
            policies[kind].append(opts[j])
    paired = np.empty(counts.shape[:-1],int)
    for i,k in enumerate(plan["kinds"]):
        chosen = np.array([opts.index(v) for v in policies[k]])[slots]
        paired[...,i] = np.take_along_axis(counts[...,i,:],chosen[...,None],axis=-1)[...,0]
    return dict(centers=centers,discount=policies,training=diagnostics,slots=slots.tolist(),
                selected_errors=paired.tolist())


def analysis(plan, saved):
    rows,errors,noise = {},[],[]
    for name in saved["rows"]:
        dest = OUT/(name+".npz")
        with np.load(dest,allow_pickle=False) as f:
            a,n = f["data"],f["noise"]
        validate(a)
        expected = np.tile(plan["discounts"],len(plan["kinds"]))
        if a.shape != (4,len(expected),plan["frames"]) or not np.all(a["beta"]==expected[None,:,None]):
            raise ValueError("对照档位不符")
        e = a["errors"].sum(-1)
        rows[name] = dict(sha256=digest(dest),errors=e.tolist(),noise=n.tolist())
        errors.append(e)
        noise.append(n)
    fitted = select(plan,np.stack(errors),np.stack(noise),read(RULE)["centers"])
    return dict(rows=rows,policy=fitted)


def run(mode):
    plan, inputs = read(PLAN),manifest()
    if mode == "seal":
        write_json(LOCK,inputs)
        return
    if inputs != read(LOCK):
        raise ValueError("与预登记版本不同")
    verify_git([*inputs,LOCK.relative_to(ROOT).as_posix()])
    selected = sources(plan)
    if mode == "bank":
        bank(plan,inputs,OUT,STORE,selected)
        return
    saved = read(OUT/"bank.json")
    if saved["inputs"] != inputs or list(saved["rows"]) != [s[0] for s in selected]:
        raise ValueError("资料库不一致")
    for (name,_,expected,span),seed in zip(selected,plan["seeds"],strict=True):
        r = saved["rows"][name]
        if (r["source"],r["span"],r["seed"]) != (expected,span,seed):
            raise ValueError("来源不一致")
    if mode=="score":
        arms = [("track" if k=="edge" else k,(k,b)) for k in plan["kinds"] for b in plan["discounts"]]
        with ProcessPoolExecutor(4) as pool:
            for name,row in saved["rows"].items():
                dest = OUT/(name+".npz")
                if not dest.exists():
                    evaluate(pool,plan,row,STORE/dest.name,dest,dispatch,arms)
    result = analysis(plan,saved)
    if manifest()!=inputs:
        raise ValueError("训练过程中版本变化")
    if mode=="score":
        write_json(OUT/"summary.json",result)
    elif result!=read(OUT/"summary.json"):
        raise ValueError("重算结果不一致")
    print(result["policy"]["discount"])


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["seal","bank","score","audit"])
    run(p.parse_args().mode)
