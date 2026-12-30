"""只离线使用的配对训练数据。教师是一条固定、按帧因果的 PR-J 接收轨迹。"""
from concurrent.futures import ProcessPoolExecutor
import argparse
import numpy as np

from eme_bridge.receiver import marginal
from lunar_transition import Offline
from .data import (ROOT, PLAN, REGISTRY, PR, OBS, OUT, CACHE, LAYOUT, check, save, write,
                   read, digest, code_hash, finish, reserve, training_plan, waveform, truth)


def teacher(span, est, waves, pilots):
    # 只观察波形、已知导频、估噪与天体几何，不接触任何离线监督值。
    rx = Offline.load(PR).project(span).receiver(est)
    u = rx.refiner.basis.mean(axis=0)
    mu, var, prior, hz = [], [], [], []
    for y, k in zip(waves, pilots, strict=True):
        _, diag = rx.step(y, k)
        check(diag["residual"]<=1.05e-5,"接收未收敛")
        msg = rx.message
        mu.append(msg.mean @ u)
        var.append(marginal(msg.variance,u))
        prior.append(marginal(msg.base,u))
        hz.append(msg.hz)
    return map(np.stack,(mu,var,prior,hz))


def make(job):
    row, p = job
    path = CACHE/"training"/(row["id"]+".npz")
    if not path.exists():
        h,x,y,n = waveform(row,p)
        pilots = x[:, LAYOUT.pilots].copy()
        vals = []
        for v, w in zip(n,y,strict=True):
            mu, var, prior, hz = teacher(row["span"],float(v),w,pilots)
            start = row["first"] + p["acquisition"]*1024
            target = np.stack([truth(h,start+1024*j,f) for j,f in enumerate(hz)])
            vals.append((mu,var,prior,hz,target))
        mu,var,prior,hz,target = [np.stack(s) for s in zip(*vals,strict=True)]
        check(np.isfinite(mu).all() and np.isfinite(target).all()
              and (var>=0).all() and (prior>0).all(), "训练片段无效")
        save(path,mean=mu.astype('complex64'),var=var.astype('float32'),prior=prior.astype('float32'),
             target=target.astype('complex64'),hz=hz,noise=n,seed=row["seed"])
    with np.load(path,allow_pickle=False) as f:
        check(f["mean"].shape == (4,p["train_frames"],581) and f["seed"]==row["seed"],
              "续跑时输入检查失败")
        loss = np.mean(np.sum(abs(f["mean"]-f["target"])**2,axis=-1),axis=-1)
    return dict(sha=digest(path),mse=loss.tolist())


def main(workers):
    p = read(PLAN)
    jobs = list(training_plan(p))
    check(len(jobs)==p["n_sim"]+p["n_cal"], "训练计划数量不对")
    manifest = {f.relative_to(ROOT).as_posix():code_hash(f) for f in
                [PLAN, OBS, ROOT/"eme_neural/data.py", ROOT/"eme_neural/teacher.py",
                 ROOT/"eme_modelcase/channel.py", ROOT/"eme_chirp/replay.py"]}
    manifest["PR"]=digest(PR)
    name=reserve("training",[r["seed"] for r in jobs]+p["starts"],manifest)
    rows = {}
    with ProcessPoolExecutor(workers) as pool:
        for i, (row,res) in enumerate(zip(jobs,pool.map(make,[(r,p) for r in jobs]),strict=True)):
            rows[row["id"]] = res
            if i%8==0:
                print(i, row["id"], res["mse"], flush=True)
    write(OUT/"training.json",dict(manifest=manifest,rows=rows))
    finish(REGISTRY,name,"completed","已生成同一接收器的时延估计与训练标签。按登记初始化训练模型。")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--workers",type=int,default=8)
    main(parser.parse_args().workers)
