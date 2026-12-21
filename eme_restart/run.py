"""新刺激、同一复轨迹的配对重启干预。前缀估噪、当前波形与导频完全相同。"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from eme_chirp.extract import key
from eme_validation.run import (LAYOUT, PLAN as PREVIOUS, LOCK as BASE, RULE, ROOT, acquisition_noise,
                                check, digest, finish, generate, git_head, read, reserve_seeds,
                                sources, verify_git, write_json)
from eme_validation.receiver import online, training
from .analysis import analyze, score


PLAN = ROOT / "docs/protocols/eme_restart01.json"
LOCK = PLAN.with_suffix(".lock.json")
FOLDER = ROOT / "docs/results" / PLAN.stem
STORE = ROOT / "artifacts" / PLAN.stem


def manifest():
    check()
    files = [PLAN, BASE, ROOT / "docs/results/eme_tracks_eval01/summary.json",
             *sorted((ROOT / "eme_restart").glob("*.py"))]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in files}


def selected(plan):
    prev = read(PREVIOUS)
    if (prev["trajectories"] != plan["source"] or prev["experiment"] != plan["previous"]
            or set(prev["seeds"]) & set(plan["seeds"])):
        raise ValueError("来源变更或随机编号重复")
    batches = np.array(plan["seeds"]).reshape(12, 4).tolist()
    for (stamp, path, _, span), seeds in zip(sources(prev), batches, strict=True):
        yield stamp, path, span, seeds


def inputs(plan):
    if FOLDER.exists() or STORE.exists():
        raise FileExistsError("输出已存在")
    pairs = list(selected(plan))
    name = plan["experiment"]
    registry = reserve_seeds(ROOT, experiment=name, seeds=plan["seeds"], purpose=plan["purpose"],
                            details=dict(commit=git_head(), protocol=PLAN.name, lock=digest(LOCK)))
    try:
        FOLDER.mkdir(parents=True)
        STORE.mkdir(parents=True)
        write_json(FOLDER / "run.json", dict(plan=plan, commit=git_head(), inputs=read(LOCK),
                   columns=["continuous", "restart", "continuous_only", "restart_only"]))
        bank = {}
        for stamp, path, span, seeds in pairs:
            h = np.load(path, allow_pickle=False)
            for seed in seeds:
                tx, y, z = generate(plan, seed, h)
                file = STORE / f"{seed}.npz"
                with file.open("xb") as f:
                    np.savez(f, tx=tx, signal=y, noise=z)
                bank[str(seed)] = dict(stamp=stamp, sha256=digest(file), span=span, source=digest(path))
            print(stamp, "生成完成", flush=True)
        write_json(FOLDER / "bank.json", bank)
    except BaseException as exc:
        finish(registry, name, "failed", repr(exc))
        raise
    finish(registry, name, "completed", "按既定相位分组完成 48 份独立载荷和复噪声的抽样。")


def slices(plan, phase):
    start = plan["offset"]+phase
    if phase not in plan["phases"] or start+plan["blocks"]*plan["length"] > plan["frames"]:
        raise ValueError("干预窗口超界")
    return start+np.arange(plan["length"]*plan["blocks"]).reshape(plan["blocks"], plan["length"])


def submit(span, rule, estimate, rx, pilots, ix):
    if rx.shape != (1000, 1024) or pilots.shape != (1000, 224) or ix.shape != (18, 50):
        raise ValueError("波形、导频或重启索引错误")
    model = training("track", span)
    run = online(model, rule, estimate)
    cold = online(model, rule, estimate)
    a = np.empty((1000, 96), np.uint8)
    b = np.empty((*ix.shape, 96), np.uint8)
    peak = 0.

    def step(session, i):
        nonlocal peak
        z, info = session.step(rx[i], pilots[i])
        peak = max(peak, info["residual"])
        if z.shape != (768,) or not np.isfinite(z).all() or peak > 1.05e-5:
            raise ArithmeticError("接收状态无效")
        return np.packbits(z > 0)

    for i in range(len(rx)):
        a[i] = step(run, i)
    for k, group in enumerate(ix):
        cold.reset()
        for j, i in enumerate(group):
            b[k, j] = step(cold, i)
    return a[ix], b, peak


def evaluate(plan, workers):
    bank = read(FOLDER / "bank.json")
    rule = read(RULE)
    if read(FOLDER / "run.json")["inputs"] != manifest():
        raise ValueError("程序或参数变化")
    with ProcessPoolExecutor(workers) as pool:
        for stamp, path, span, seeds in selected(plan):
            dest = FOLDER / (key(stamp)+".npz")
            log = FOLDER / (key(stamp)+".json")
            if log.exists():
                if read(log)["sha256"] != digest(dest):
                    raise ValueError("归档变化")
                continue
            rows, trials = [], []
            for seed, phase in zip(seeds, plan["phases"], strict=True):
                ref = bank[str(seed)]
                file = STORE / f"{seed}.npz"
                if (ref["sha256"] != digest(file) or ref["source"] != digest(path)
                        or ref["stamp"] != stamp or ref["span"] != span):
                    raise ValueError("载荷或分组不符")
                with np.load(file, allow_pickle=False) as f:
                    tx, y, noise = f["tx"], f["signal"], f["noise"]
                x = tx.reshape(-1, 1024)[plan["acquisition"]:]
                pilots = x[:, LAYOUT.pilots].copy()
                ix = slices(plan, phase)
                jobs, diagnostics = [], []
                for db in plan["snrs"]:
                    noisy = y+10**(-db/20.)*noise
                    estimate = acquisition_noise(tx[:2560], noisy[:2560], 581)
                    frames = noisy.reshape(-1, 1024)[plan["acquisition"]:]
                    jobs.append(pool.submit(submit, span, rule, estimate, frames, pilots, ix))
                    diagnostics.append(dict(snr=db, noise=estimate, sha256=sha256(frames.tobytes()).hexdigest()))
                results = [task.result() for task in jobs]
                truth = x[:, LAYOUT.data][ix] > 0
                scores = []
                for (a, b, peak), record in zip(results, diagnostics, strict=True):
                    scores.append(score(a, b, truth))
                    record["max_residual"] = peak
                trials.append(dict(seed=seed, phase=phase, observations=diagnostics))
                rows.append(np.stack(scores))
                print(stamp, seed, flush=True)
            with dest.open("xb") as f:
                np.savez_compressed(f, errors=np.stack(rows))
            write_json(log, dict(trials=trials, sha256=digest(dest)))
    if manifest() != read(LOCK):
        raise ValueError("程序或输入改变")
    write_json(FOLDER / "summary.json", analyze(FOLDER, plan))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["seal", "generate", "score"])
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if args.mode == "seal":
        write_json(LOCK, manifest())
    else:
        if manifest() != read(LOCK):
            raise ValueError("封存清单不符")
        verify_git([*read(LOCK), LOCK.relative_to(ROOT).as_posix()])
        if args.mode == "generate":
            inputs(read(PLAN))
        else:
            evaluate(read(PLAN), args.workers)
