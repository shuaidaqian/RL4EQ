"""冻结输入、登记新场并归档完整会话。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json

import numpy as np

from eme_predict.experiment import (ROOT, LAYOUT, acquisition_noise, assignments, digest, environment,
                                    finish, generate, git_head, manifest as base, read, reserve_seeds,
                                    score, span, verify_git, write_json)
from .analysis import analyze
from .receiver import decisions


PLAN = ROOT / "docs/protocols/eme_high01.json"
LOCK = PLAN.with_suffix(".lock.json")


def manifest():
    inputs = base()
    for p in (PLAN, *sorted((ROOT / "eme_high").glob("*.py"))):
        inputs[p.relative_to(ROOT).as_posix()] = sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return dict(sorted(inputs.items()))


def one(plan, seed, scene):
    rate, site, _, _ = scene
    if rate != 50:
        raise ValueError("本次只确认五十千符号每秒")
    x, clean, noise, hz, path = generate(seed, scene)
    width = span(site)
    audit, rows = [], []
    pilots = x[5:, LAYOUT.pilots].copy()
    for db in plan["snrs"]:
        y = clean + 10**(-db/20.) * noise
        estimate = acquisition_noise(x.ravel()[:2560], y.ravel()[:2560], 581)
        audit.append(dict(snr=db, estimate=estimate, rx_hash=sha256(y.tobytes()).hexdigest()))
        results = decisions(width, estimate, plan["arms"], y[5:], pilots)
        index = list(plan["arms"]).index
        for name in ("post", "local", "online"):
            if not np.array_equal(results[index(name)][0][0], results[index("combine")][0][0]):
                raise ValueError("首帧判决受到历史影响")
        rows.append(score(results, x[5:, LAYOUT.data] > 0))
    return np.stack(rows), hz, dict(seed=seed, scene=scene, path=asdict(path), calibration=audit,
                                    rank=2, span=width, first_equal=True)


def execute(plan, out, workers, inputs):
    paths = [*inputs, LOCK.relative_to(ROOT).as_posix()]
    verify_git(paths)
    if out.exists() or workers < 1:
        raise ValueError("目标已存在或工作进程数无效")
    jobs = assignments(plan)
    results = [None]*len(jobs)
    name = plan["experiment"]
    run = dict(plan=plan, commit=git_head(), env=environment(), inputs=inputs, workers=workers)
    lock = sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    registry = reserve_seeds(ROOT, experiment=name, seeds=plan["seeds"], purpose=plan["purpose"],
                             details=dict(commit=run["commit"], protocol=PLAN.name, lock=lock))
    try:
        out.mkdir(parents=True)
        write_json(out / "run.json", run)
        storage = ROOT / "artifacts" / name
        storage.mkdir(parents=True)
        with ProcessPoolExecutor(workers) as pool:
            tasks = {pool.submit(one, plan, *job):i for i, job in enumerate(jobs)}
            for count, task in enumerate(as_completed(tasks), 1):
                i = tasks[task]
                row, hz, meta = task.result()
                if meta["seed"] != jobs[i][0]:
                    raise ValueError("随机场编号不一致")
                with (storage / f"{meta['seed']}.npz").open("xb") as f:
                    np.savez_compressed(f, data=row, offsets=hz, info=json.dumps(meta))
                results[i] = row, hz, meta
                print(count, len(jobs), meta["seed"], flush=True)
        data, offsets, info = zip(*results, strict=True)
        folder = out / "r50"
        folder.mkdir()
        path = folder / "frames.npz"
        with path.open("xb") as f:
            np.savez_compressed(f, data=np.stack(data), offsets=np.stack(offsets))
        write_json(folder / "audit.json", dict(sha256=digest(path), sessions=info))
        if manifest() != inputs:
            raise RuntimeError("运行时输入改变")
        write_json(out / "summary.json", analyze(plan, out))
    except BaseException as exc:
        finish(registry, name, "failed", str(exc) or type(exc).__name__)
        raise
    finish(registry, name, "completed", "高速档七臂逐帧对照及九项预登记比较完成。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    plan = read(PLAN)
    inputs = manifest()
    if args.seal:
        write_json(LOCK, inputs)
        return
    if read(LOCK) != inputs:
        raise ValueError("输入与冻结版本不符")
    execute(plan, ROOT / "docs/results" / plan["experiment"], args.workers, inputs)


if __name__ == "__main__":
    main()
