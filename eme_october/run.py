"""先锁定 2025 接收机与 2026 提取器，再按顺序提取和评分。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np

from eme_validation.run import (ROOT, RULE, PLAN as BASE, LOCK as FROZEN, LAYOUT, check, digest,
    finish, generate, git_head, read, reserve_seeds, score, verify_git, write_json, start, resolve,
    acquisition_noise)
from .extract import process, key
from .sky import SKY, CAT, selection

PLAN = ROOT / "docs/protocols/eme_october01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT / "docs/results" / PLAN.stem
STORE = ROOT / "artifacts" / PLAN.stem


def manifest():
    check()
    paths = [PLAN,FROZEN,SKY,CAT,*sorted((ROOT/"eme_october").glob("*.py"))]
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
            for p in paths}


def prepare():
    OUT.mkdir(exist_ok=True)
    STORE.mkdir(exist_ok=True)
    if not (OUT/"run.json").exists():
        write_json(OUT/"run.json",dict(inputs=manifest(),commit=git_head(),protocol=PLAN.name))
    if read(OUT/"run.json")["inputs"] != manifest():
        raise ValueError("输入变化")
    for row in read(SKY)["chosen"]:
        stamp = key(row["stamp"])
        log = OUT/(stamp+".json")
        if not log.exists():
            print(stamp,flush=True)
            data = process(row,STORE)
            write_json(log,data)
            print(data["checks"],flush=True)


def bank(plan):
    rows = {}
    for row, seed in zip(read(SKY)["chosen"],plan["seeds"],strict=True):
        stem = key(row["stamp"])
        data = read(OUT/(stem+".json"))
        path = STORE/(stem+".npy")
        if digest(path) != data["hash"] or row["geo"] != data["geo"]:
            raise ValueError("输入轨迹与登记不符")
        rows[stem] = dict(seed=seed,span=row["geo"]["span_hz"],source=data["hash"])
    name = plan["experiment"]
    registry = reserve_seeds(ROOT,experiment=name,seeds=plan["seeds"],purpose="validation",
                             details=dict(commit=git_head(),lock=digest(LOCK)))
    try:
        for stem,row in rows.items():
            x,y,z = generate(plan,row["seed"],np.load(STORE/(stem+".npy"),allow_pickle=False))
            dest = STORE/(stem+".npz")
            with dest.open("xb") as f:
                np.savez(f,tx=x,signal=y,noise=z)
            row["hash"] = digest(dest)
        write_json(OUT/"bank.json",rows)
    except BaseException as exc:
        finish(registry,name,"failed",repr(exc))
        raise
    finish(registry,name,"completed","9 条跨年复轨迹条件下的配对载荷已归档。")


def evaluate(plan):
    old = read(BASE)
    old["devices"] = {k:old["devices"][k] for k in ("calibrated","uncorrected","local","analytic","maps")}
    old["linear"] = {"uncorrected":"original"}
    rows = {}
    with ProcessPoolExecutor(4) as pool:
        for stem,row in read(OUT/"bank.json").items():
            path = STORE/(stem+".npz")
            dest = OUT/(stem+".npz")
            if digest(path) != row["hash"]:
                raise ValueError("刺激摘要不同")
            if not dest.exists():
                with np.load(path,allow_pickle=False) as f:
                    tx,signal,z = f["tx"],f["signal"],f["noise"]
                x = tx.reshape(-1,1024)[plan["acquisition"]:]
                pilots = x[:,LAYOUT.pilots].copy()
                logs, noise = [], []
                for db in plan["snrs"]:
                    y = signal+10**(-db/20.)*z
                    n = acquisition_noise(tx[:2560],y[:2560],581)
                    waves = y.reshape(-1,1024)[plan["acquisition"]:]
                    jobs = start(pool,old,read(RULE),row["span"],n,waves,pilots)
                    a,b,_ = resolve_without_history_controls(jobs,old)
                    pred = [(np.unpackbits(a[k],axis=-1).astype(bool),b[k]) for k in plan["arms"]]
                    logs.append(score(pred,x[:,LAYOUT.data]>0))
                    noise.append(n)
                    print(stem,db,flush=True)
                with dest.open("xb") as f:
                    np.savez_compressed(f,data=np.stack(logs),noise=noise)
            with np.load(dest,allow_pickle=False) as f:
                rows[stem] = dict(errors=f["data"]["errors"].sum(-1).tolist(),sha256=digest(dest))
    if manifest() != read(LOCK):
        raise ValueError("输入变化")
    write_json(OUT/"summary.json",rows)


def resolve_without_history_controls(jobs,plan):
    a,b = {},{}
    for name,job in jobs.items():
        bits,d,_ = job.result()
        a[name],b[name] = bits[0],d
        if name == "uncorrected":
            a["original"],b["original"] = bits[1],d.copy()
    if not np.array_equal(a["local"][0],a["calibrated"][0]):
        raise ValueError("重置首帧不一致")
    return a,b,None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["seal","prepare","score"])
    mode = parser.parse_args().mode
    if mode == "seal":
        write_json(LOCK,manifest())
    else:
        if manifest() != read(LOCK):
            raise ValueError("未通过锁定检查")
        verify_git([*read(LOCK),LOCK.relative_to(ROOT).as_posix()])
        if mode == "prepare":
            prepare()
        else:
            if not (OUT/"bank.json").exists():
                bank(read(PLAN))
            evaluate(read(PLAN))
