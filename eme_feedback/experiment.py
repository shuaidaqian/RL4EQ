"""开发用，统计约束仿真和六段原开发录音严格分开。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import platform
import subprocess

import numpy as np

from eme_bridge.replay import git_head, write_json
from eme_native.build import LIBRARY
from eme_native.kernel import libraries
from eme_sep16.experiment import assignments, generate, inputs, ROOT, digest
from eme_stress.run import finish
from eme_tail.replay import development
from evaluation.seed_registry import reserve_seeds
from measured_eme.blocks import Layout
from measured_eme.rates import acquisition_noise
from .receiver import receiver


PLAN = ROOT/"docs/protocols/eme_feedback_dev02.json"
LOCK = PLAN.with_suffix(".lock.json")
DTYPE = np.dtype([
    ("errors","<i2"), ("online_only","<i2"), ("arm_only","<i2"), ("first","<i2"),
    ("q2","<f4"), ("hz","<f8"), ("strength","<f4"), ("residual","<f4"), ("ms","<f4")
])


def seal(plan=PLAN):
    codes = inputs()
    for name in ("eme_frequency","eme_compact","eme_native","eme_feedback"):
        for p in (ROOT/name).iterdir():
            if p.suffix in {".py",".cpp"}:
                codes[p.relative_to(ROOT).as_posix()] = sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    codes[plan.relative_to(ROOT).as_posix()] = sha256(plan.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return dict(sorted(codes.items()))


def decode(rate, options, noise, rx, pilots):
    m = receiver(rate, noise, options)
    decisions = np.empty((len(rx),768), bool)
    d = np.zeros(len(rx), DTYPE)
    for i, (y, k) in enumerate(zip(rx, pilots, strict=True)):
        z, info = m.step(y,k)
        if z.shape != (768,) or not np.isfinite(z).all() or info["residual"] > 1.05e-5:
            raise ArithmeticError("无效均衡输出")
        decisions[i] = z>0
        for key in ("hz","q2","residual","ms"):
            d[key][i] = info[key]
        d["strength"][i] = info.get("strength", m.refiner.strength)
    return decisions, d


def evaluate(rate, arms, estimate, x, y):
    layout = Layout.clusters(4)
    pilot = x[:,layout.pilots].copy()
    first = np.flatnonzero(layout.data)<256
    result = [decode(rate,opt,estimate,y,pilot) for opt in arms.values()]
    # 所有算法均返回决策后才取评分标签。
    truth = x[:,layout.data]>0
    baseline = result[0][0]!=truth
    for z, d in result:
        wrong = z!=truth
        d["errors"] = wrong.sum(1)
        d["online_only"] = (baseline & ~wrong).sum(1)
        d["arm_only"] = (wrong & ~baseline).sum(1)
        d["first"] = wrong[:,first].sum(1)
    return np.stack([d for _,d in result])


def one(plan, seed, scene):
    rate = scene[0]
    scale = rate//10
    x, clean, noise, hz, path = generate(seed, scene)
    data, calibration = [], []
    for snr in plan["snrs"]:
        y = clean+10**(-snr/20.)*noise
        n = 512*scale
        estimate = acquisition_noise(x.ravel()[:n],y.ravel()[:n],116*scale+1)
        calibration.append(dict(snr=snr,estimate=estimate,rx_hash=sha256(y.tobytes()).hexdigest()))
        data.append(evaluate(rate,plan["arms"],estimate,x[scale:],y[scale:]))
    return np.stack(data), hz, dict(seed=seed,scene=scene,path=asdict(path),calibration=calibration)


def validate(data, arms):
    err = data["errors"]
    if (not all(np.isfinite(data[k]).all() for k in DTYPE.names)
            or np.any(err<0) or np.any(err>768) or np.any(data["first"]>192)
            or np.any(data["first"]>err) or np.any(data["ms"] <= 0)
            or np.any(data["strength"] < 0) or np.any(data["strength"] > 1)
            or np.any(data["residual"] > 1.051e-5)
            or not np.array_equal(err-err[..., :1, :], data["arm_only"]-data["online_only"])):
        raise ValueError("逐帧校验失败")
    for k, opt in enumerate(arms.values()):
        beta = data["strength"][..., k, :]
        if "strength" in opt:
            if not np.all(beta == opt["strength"]):
                raise ValueError("固定强度不符")
        elif np.any(beta[..., :2] != .40625):
            raise ValueError("切换时序异常")


def summarize(data, arms, width):
    validate(data, arms)
    rows = []
    for k, name in enumerate(arms):
        arm = data[...,k,:]
        e = arm["errors"]
        rows.append(dict(arm=name,bits=int(768*e.size),errors=int(e.sum()),
                         ber=float(e.mean()/768),first=float(e[..., :width].mean()/768),
                         last=float(e[..., -width:].mean()/768),
                         beta=float(arm["strength"][...,2:].mean(dtype=np.float64)),
                         median_ms=float(np.median(arm["ms"]))))
    return rows


def real(plan, folder):
    sessions = {}
    for name,rate,noise,stream in development(plan["real"]):
        x,y = (np.stack(v) for v in zip(*list(stream), strict=True))
        data = evaluate(rate,plan["arms"],noise,x,y)
        archive = folder/f"{name}.npz"
        np.savez_compressed(archive, data=data)
        sessions[name] = dict(rate=rate, sha256=digest(archive),
                              summary=summarize(data,plan["arms"],rate//10))
        print(name,[row["errors"] for row in sessions[name]["summary"]],flush=True)
    write_json(folder/"real.json",sessions)

def simulate(plan, folder, workers, run):
    name = plan["experiment"]
    jobs = assignments(plan)
    if next(iter(plan["arms"])) != "online":
        raise ValueError("配对基线须排在第一位")
    reg = reserve_seeds(ROOT,experiment=name,seeds=plan["seeds"],purpose=plan["purpose"],
                        details=dict(commit=git_head(),protocol=PLAN.name,lock=digest(LOCK)))
    try:
        write_json(folder/"run.json",run)
        for rate in plan["rates"]:
            batch = [job for job in jobs if job[1][0]==rate]
            output = folder/f"r{rate}"
            output.mkdir()
            results = [None]*len(batch)
            with ProcessPoolExecutor(workers) as pool:
                tasks = {pool.submit(one,plan,*job):i for i,job in enumerate(batch)}
                for n, task in enumerate(as_completed(tasks),1):
                    i = tasks[task]
                    result = task.result()
                    if result[2]["seed"] != batch[i][0]:
                        raise ValueError("会话编号不符")
                    validate(result[0],plan["arms"])
                    results[i] = result
                    checkpoint = ROOT/"artifacts"/name
                    checkpoint.mkdir(exist_ok=True, parents=True)
                    np.savez_compressed(checkpoint/f"{batch[i][0]}.npz", data=result[0],
                                        offsets=result[1], info=json.dumps(result[2]))
                    print(rate,n,len(batch),batch[i][0],flush=True)
            arrays, offsets, info = zip(*results, strict=True)
            data = np.stack(arrays)
            path = output/"frames.npz"
            np.savez_compressed(path,data=data,offsets=np.stack(offsets))
            write_json(output/"audit.json",dict(sha256=digest(path),sessions=info))
            per_snr = {str(db):summarize(data[:,j],plan["arms"],rate//10)
                       for j,db in enumerate(plan["snrs"])}
            write_json(output/"summary.json",dict(all=summarize(data,plan["arms"],rate//10),
                                                  snr=per_snr))
        if seal()!=json.loads(LOCK.read_text(encoding="utf8")):
            raise RuntimeError("运行时输入被修改")
    except BaseException as exc:
        finish(reg,name,"failed",str(exc) or type(exc).__name__)
        raise
    finish(reg,name,"completed","按方案完成分速率、分信噪比和逐帧配对校验。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true")
    parser.add_argument("--workers",type=int,default=3)
    parser.add_argument("--mode",choices=["real","sim"])
    args = parser.parse_args()
    codes = seal()
    if args.seal:
        write_json(LOCK,codes)
        return
    if not args.mode or args.workers<1:
        parser.error("指定 real 或 sim 以及正的进程数")
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    if codes != json.loads(LOCK.read_text(encoding="utf8")):
        raise RuntimeError("冻结输入不符")
    paths = [*codes, LOCK.relative_to(ROOT).as_posix()]
    subprocess.run(["git","ls-files","--error-unmatch","--",*paths],cwd=ROOT,check=True,stdout=subprocess.DEVNULL)
    subprocess.run(["git","diff","--exit-code","HEAD","--",*paths],cwd=ROOT,check=True)
    fft = Path(libraries()[0]._name)
    folder = ROOT/"docs/results"/plan["experiment"]/args.mode
    folder.mkdir(parents=True)
    run = dict(commit=git_head(),plan=dict(plan),inputs=codes,
               binaries={p.name:digest(p) for p in (LIBRARY,fft)},
               workers=1 if args.mode=="real" else args.workers,cpu=platform.processor())
    if args.mode=="real":
        run["plan"].pop("seeds")
        write_json(folder/"run.json",run)
        real(plan,folder)
    else:
        simulate(plan,folder,args.workers,run)


if __name__=="__main__":
    main()
