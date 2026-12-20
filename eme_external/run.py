"""先冻结方法，再提取外部统计，最后登记随机场并做整批评估。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from eme_bridge.replay import write_json, git_head
from eme_geometry.development import codes
from eme_geometry.law import rank_for, learn
from eme_moments.experiment import ROOT, read, assignments, digest
from eme_native.build import LIBRARY
from eme_native.kernel import libraries
from eme_stress.run import finish
from evaluation.seed_registry import reserve_seeds
from .analysis import analyze
from .fields import one
from .source import PLAN, GEOMETRY, OBSERVATION


LOCK = PLAN.with_suffix(".lock.json")


def manifest():
    paths = codes(PLAN)
    for f in [GEOMETRY,*sorted((ROOT/"eme_external").glob("*.py"))]:
        paths[f.relative_to(ROOT).as_posix()] = sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    return dict(sorted(paths.items()))


def verify_data(plan):
    info = read(OBSERVATION/"summary.json")
    target = OBSERVATION/"profiles.npz"
    if plan["source"]!=info["source"] or info["profiles_sha256"]!=digest(target):
        raise ValueError("外部观测来源不符")
    with np.load(target,allow_pickle=False) as profiles:
        for rate in plan["rates"]:
            for q in plan["q"]:
                w = profiles[f"stockert_{rate}_q{q}"]
                if (w.shape!=(round(11.6*rate)+1,65) or not np.isfinite(w).all()
                        or w.min()<0 or abs(w.sum()-1.)>1e-12):
                    raise ValueError("评测统计无效")
    return info


def verify_git(paths):
    subprocess.run(["git","ls-files","--error-unmatch","--",*paths],cwd=ROOT,check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run(["git","diff","--exit-code","HEAD","--",*paths],cwd=ROOT,check=True)


def batch(plan,folder,jobs,workers):
    out = folder/f"r{jobs[0][1][0]}"
    out.mkdir()
    save = ROOT/"artifacts"/plan["experiment"]
    save.mkdir(parents=True,exist_ok=True)
    results = [None]*len(jobs)
    with ProcessPoolExecutor(workers) as pool:
        tasks = {pool.submit(one,plan,*job):i for i,job in enumerate(jobs)}
        for n,task in enumerate(as_completed(tasks),1):
            i = tasks[task]
            d,hz,info = task.result()
            if info["seed"]!=jobs[i][0]:
                raise ValueError("会话编号不符")
            results[i] = d,hz,info
            with (save/f"{info['seed']}.npz").open("xb") as f:
                np.savez_compressed(f,data=d,offsets=hz,metadata=json.dumps(info))
            print(out.name,n,len(jobs),info["seed"],flush=True)
    arrays,offsets,metadata = zip(*results,strict=True)
    archive = out/"frames.npz"
    with archive.open("xb") as f:
        np.savez_compressed(f,data=np.stack(arrays),offsets=np.stack(offsets))
    write_json(out/"audit.json",dict(sha256=digest(archive),sessions=metadata))


def execute(plan, folder, inputs, observed, workers):
    name = plan["experiment"]
    if folder.exists() or workers<1:
        raise ValueError("目标已存在或进程数无效")
    jobs = assignments(plan)
    fft = Path(libraries()[0]._name)
    run = dict(plan=plan,inputs=inputs,commit=git_head(),workers=workers,
               observed=observed,binaries={p.name:digest(p) for p in (LIBRARY,fft)})
    reg = reserve_seeds(ROOT,experiment=name,seeds=plan["seeds"],purpose=plan["purpose"],
                        details=dict(commit=run["commit"],protocol=PLAN.name,lock=sha256(LOCK.read_bytes().replace(b"\r\n",b"\n")).hexdigest(),
                                     profiles=observed["profiles_sha256"]))
    try:
        folder.mkdir(parents=True)
        write_json(folder/"run.json",run)
        for rate in plan["rates"]:
            subset = [j for j in jobs if j[1][0]==rate]
            batch(plan,folder,subset,workers)
        if manifest()!=inputs or observed!=verify_data(plan):
            raise RuntimeError("评测期间输入变化")
        summary = {str(r):analyze(plan,folder,r) for r in plan["rates"]}
        write_json(folder/"summary.json",summary)
    except BaseException as exc:
        finish(reg,name,"failed",str(exc) or type(exc).__name__)
        raise
    finish(reg,name,"completed","外部统计条件下的四档配对与十二项主比较均完成。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal",action="store_true")
    parser.add_argument("--workers",type=int,default=3)
    args = parser.parse_args()
    plan = read(PLAN)
    w = read(GEOMETRY)["summary"]["target"]["width"]
    for r in plan["rates"]:
        if rank_for(learn(r,w))!=plan["ranks"][str(r)]:
            raise ValueError("预先选定的秩与离线训练不一致")
    inputs = manifest()
    if args.seal:
        write_json(LOCK,inputs)
        return
    if inputs!=read(LOCK):
        raise ValueError("与预先登记的清单不符")
    observed = verify_data(plan)
    paths = [*inputs,*[p.relative_to(ROOT).as_posix() for p in
                       (LOCK,OBSERVATION/"summary.json",OBSERVATION/"profiles.npz")]]
    verify_git(paths)
    execute(plan,ROOT/"docs/results"/plan["experiment"],inputs,observed,args.workers)


if __name__=="__main__":
    main()
