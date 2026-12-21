"""三日预留回放。先封存，后取用复探测，生成一次刺激，再隔离接收和计分。"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from eme_chirp.extract import key
from eme_direct.run import (ROOT, LAYOUT, acquisition_noise, digest, finish, generate, git_head,
                            manifest as original, pair, read, reserve_seeds, score, verify_git, write_json)
from eme_learned.calibrate import FOLDER as CALIBRATION
from eme_tracks.prepare import groups, inputs as extraction
from eme_tracks.train import EXPORT
from .analysis import analyze, labels
from .receiver import submit

PLAN = ROOT / "docs/protocols/eme_validation01.json"
LOCK = PLAN.with_suffix(".lock.json")
RULE = CALIBRATION / "rule.json"
FOLDER = ROOT / "docs/results" / PLAN.stem
STORE = ROOT / "artifacts" / PLAN.stem


def manifest():
    paths = {**original(), **extraction()}
    inputs = [PLAN, RULE, CALIBRATION / "run.json", EXPORT, EXPORT.with_name("training.json"),
              ROOT / "docs/protocols/eme_learned01.json", ROOT / "eme_tracks/train.py",
              ROOT / "eme_learned/calibrate.py", *sorted((ROOT / "eme_validation").glob("*.py")),
              *sorted((ROOT / "eme_reliability").glob("*.py")), *sorted((ROOT / "lunar_stream").glob("*.py"))]
    for p in inputs:
        values = p.read_bytes()
        if p.suffix != ".npz":
            values = values.replace(b"\r\n", b"\n")
        paths[p.relative_to(ROOT).as_posix()] = sha256(values).hexdigest()
    return dict(sorted(paths.items()))


def check():
    inputs = manifest()
    if inputs != read(LOCK) or digest(RULE) != read(CALIBRATION / "run.json")["rule"]:
        raise ValueError("与预先封存的校准表或程序不符")
    verify_git([*inputs, LOCK.relative_to(ROOT).as_posix()])
    return inputs


def sources(plan):
    folder = ROOT / "docs/results" / plan["trajectories"]
    meta, run = read(folder / "summary.json"), read(folder / "run.json")
    stamps = groups()["evaluation"]
    if (meta["failures"] or set(meta["records"]) != set(stamps) or run["selected"] != stamps
            or run["inputs"] != extraction() or run["mode"] != "evaluation"):
        raise ValueError("预留观测与锁定提取器不一致")
    pairs = np.array(plan["seeds"]).reshape(len(stamps), plan["repeats"])
    for stamp, seeds in zip(stamps, pairs.tolist(), strict=True):
        row = meta["records"][stamp]
        path = ROOT / "artifacts" / plan["trajectories"] / (key(stamp)+".npy")
        if digest(path) != row["trajectory_sha256"] or row["stamp"] != stamp:
            raise ValueError("提取结果摘要不符")
        yield stamp, path, seeds, row["geo"]["span_hz"]


def waveforms(plan):
    paths, inputs = list(sources(plan)), check()
    name = plan["experiment"]
    if name != PLAN.stem or STORE.exists() or FOLDER.exists():
        raise FileExistsError("已存在本轮输出或名称冲突")
    registry = reserve_seeds(ROOT, experiment=name, seeds=plan["seeds"], purpose=plan["purpose"],
                             details=dict(commit=git_head(), protocol=PLAN.name, lock=digest(LOCK)))
    try:
        STORE.mkdir(parents=True)
        FOLDER.mkdir(parents=True)
        write_json(FOLDER / "run.json", dict(plan=plan, inputs=inputs, commit=git_head(), rule=read(RULE)))
        bank = {}
        for stamp, path, seeds, span in paths:
            h = np.load(path, allow_pickle=False)
            source = digest(path)
            for seed in seeds:
                tx, y, noise = generate(plan, seed, h)
                dest = STORE / f"{seed}.npz"
                with dest.open("xb") as f:
                    np.savez(f, tx=tx, signal=y, noise=noise)
                bank[str(seed)] = dict(stamp=stamp, span=span, sha256=digest(dest), source=source)
            print(stamp, "刺激就绪", flush=True)
        if check() != inputs:
            raise ValueError("程序变动")
        write_json(FOLDER / "bank.json", bank)
    except BaseException as exc:
        finish(registry, name, "failed", repr(exc))
        raise
    finish(registry, name, "completed", "完成 24 份预留刺激的独立抽样。接收评分另存，按摘要读取，不复抽。")


def start(pool, plan, rule, span, noise, y, pilots, shock=False):
    names = plan["shock"] if shock else plan["devices"]
    return {name: pool.submit(submit, plan["devices"][name], rule, span, noise, y, pilots,
                              not shock and name in plan["linear"]) for name in names}


def resolve(jobs, plan, shock=False):
    results = {name: task.result() for name, task in jobs.items()}
    decisions, stats = {}, {}
    for name, (bits, log, _) in results.items():
        decisions[name], stats[name] = bits[0], log
        if not shock and name in plan["linear"]:
            sub = plan["linear"][name]
            decisions[sub], stats[sub] = bits[1], log.copy()
    if not shock:
        for name in ("local", "slow", "post"):
            if not np.array_equal(decisions[name][0], decisions["calibrated"][0]):
                raise ArithmeticError("历史对照未从相同首帧起步")
    return decisions, stats, np.stack([r[2] for r in results.values()])


def evaluate(pool, plan, rule, span, estimate, waves, pilots, x):
    y, alt = waves
    stop = plan["event_frame"]+1+plan["after"]
    jobs = start(pool, plan, rule, span, estimate, y, pilots)
    parallel = start(pool, plan, rule, span, estimate, alt[:stop], pilots[:stop], shock=True)
    a, b, extra = resolve(jobs, plan)
    c, d, _ = resolve(parallel, plan, shock=True)
    for name in plan["shock"]:
        n = plan["event_frame"]
        if not np.array_equal(a[name][:n], c[name][:n]):
            raise ArithmeticError("阶跃前的共同前缀判决不一致")
    # 只有主进程在全部接收结果就绪后读取评分位置。
    truth = x[:, LAYOUT.data] > 0

    def detail(names, decisions, stats, target):
        items = [(np.unpackbits(decisions[k], axis=-1).astype(bool), stats[k]) for k in names]
        return score(items, target)

    return (detail(labels(plan), a, b, truth), detail(plan["shock"], c, d, truth[:stop]), extra)


def one(pool, plan, rule, path, entry, delta):
    if digest(path) != entry["sha256"]:
        raise ValueError("载荷刺激与登记输入不一致")
    with np.load(path, allow_pickle=False) as f:
        tx, y, noise = f["tx"], f["signal"], f["noise"]
    x = tx.reshape(-1, 1024)[plan["acquisition"]:]
    pilots = x[:, LAYOUT.pilots].copy()
    rows, audit = [], []
    for db in plan["snrs"]:
        noisy = y + 10**(-db/20.)*noise
        estimate = acquisition_noise(tx[:2560], noisy[:2560], 581)
        waves = pair(plan, noisy, delta)
        audit.append(dict(db=db, noise=estimate, waves=[sha256(w.tobytes()).hexdigest() for w in waves]))
        rows.append(evaluate(pool, plan, rule, entry["span"], estimate, waves, pilots, x))
        print(path.stem, db, flush=True)
    return [np.stack(t) for t in zip(*rows, strict=True)], dict(seed=int(path.stem), snrs=audit, delta=delta)


def run(plan, workers):
    inputs = check()
    if read(FOLDER / "run.json")["inputs"] != inputs:
        raise ValueError("参数表或程序在抽样后改变")
    bank, rule = read(FOLDER / "bank.json"), read(RULE)
    records = {}
    with ProcessPoolExecutor(workers) as pool:
        for stamp, source, seeds, span in sources(plan):
            dest = FOLDER / (key(stamp)+".npz")
            log = FOLDER / (key(stamp)+".json")
            if log.exists():
                row = read(log)
                if row["sha256"] != digest(dest) or row["lock"] != digest(LOCK):
                    raise ValueError("已完成记录与封存摘要不一致")
                records[stamp] = row
                continue
            pairs, trials = [], []
            for seed, delta in zip(seeds, plan["delta_hz"], strict=True):
                entry = bank[str(seed)]
                if (entry["source"] != digest(source) or entry["span"] != span or entry["stamp"] != stamp):
                    raise ValueError("记录与刺激分配不符")
                a, info = one(pool, plan, rule, STORE / f"{seed}.npz", entry, delta)
                pairs.append(a)
                trials.append(info)
            arrays = [np.stack(z) for z in zip(*pairs, strict=True)]
            with dest.open("xb") as f:
                np.savez_compressed(f, natural=arrays[0], shock=arrays[1], extra=arrays[2])
            records[stamp] = dict(sha256=digest(dest), trials=trials, lock=digest(LOCK))
            write_json(log, records[stamp])
    if check() != inputs:
        raise ValueError("执行期间输入变化")
    if not (FOLDER / "audit.json").exists():
        write_json(FOLDER / "audit.json", records)
    if read(FOLDER / "audit.json") != records:
        raise ValueError("断点续算输出不同")
    write_json(FOLDER / "summary.json", analyze(FOLDER, plan))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["seal", "check", "generate", "score"])
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    if args.mode == "seal":
        write_json(LOCK, manifest())
    elif args.mode == "check":
        check()
    elif args.mode == "generate":
        waveforms(read(PLAN))
    else:
        run(read(PLAN), args.workers)
