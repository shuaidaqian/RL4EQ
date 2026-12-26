"""独立登记训练刺激，按轨迹配对，在捕获估噪分档中选择共享折扣。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_chirp.extract import key
from eme_learned.calibrate import index
from eme_moments.experiment import validate
from eme_tracks.prepare import groups
from eme_validation.run import (
    ROOT, RULE, LAYOUT, acquisition_noise, check, digest, finish, generate, git_head,
    read, reserve_seeds, score, verify_git, write_json,
)
from .receiver import receive


PLAN = ROOT / "docs/protocols/eme_transition_train01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT / "docs/results" / PLAN.stem
STORE = ROOT / "artifacts" / PLAN.stem
SOURCE = ROOT / "docs/results/eme_tracks_train01/summary.json"


def manifest():
    check()
    paths = [PLAN, RULE, SOURCE, ROOT/"docs/protocols/eme_validation01.lock.json",
             *[ROOT/"eme_transition"/(s+".py") for s in ("__init__", "gaussian", "receiver", "train")]]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in paths}


def bank(plan, inputs, out, store, sources):
    ids = plan["seeds"]
    name = plan["experiment"]
    if store.exists() or out.exists() or len(ids) != len(sources):
        raise ValueError("刺激已有存档或来源未对齐")
    registry = reserve_seeds(ROOT, experiment=name, seeds=ids, purpose=plan["purpose"],
                             details=dict(commit=git_head(), inputs=inputs))
    try:
        out.mkdir()
        store.mkdir()
        rows = {}
        for seed, (stem, path, expected, span) in zip(ids, sources, strict=True):
            if stem in rows or digest(path) != expected:
                raise ValueError("实测轨迹重复或摘要错误")
            x, y, z = generate(plan, seed, np.load(path, allow_pickle=False))
            dest = store/(stem+".npz")
            with dest.open("xb") as f:
                np.savez(f, tx=x, signal=y, noise=z)
            rows[stem] = dict(seed=seed, span=span, source=expected, sha256=digest(dest))
        write_json(out/"bank.json", dict(inputs=inputs, commit=git_head(), rows=rows))
    except BaseException as e:
        finish(registry, name, "failed", repr(e))
        raise
    finish(registry, name, "completed", "配对载荷与单位噪声已归档，另行评分。")


def paired(results, kinds, truth):
    initial = {}
    items = []
    for (bits, stats), kind in zip(results, kinds, strict=True):
        if not np.array_equal(initial.setdefault(kind, bits[0]), bits[0]):
            raise ValueError("同一种先验的首帧不一致")
        items.append((np.unpackbits(bits, axis=-1).astype(bool), stats))
    data = score(items, truth > 0)
    validate(data)
    return data


def evaluate(pool, plan, row, source, target, worker, arms):
    if digest(source) != row["sha256"]:
        raise ValueError("载荷摘要错误")
    with np.load(source, allow_pickle=False) as f:
        tx, signal, unit = f["tx"], f["signal"], f["noise"]
    x = tx.reshape(-1, 1024)[plan["acquisition"]:]
    pilots = x[:, LAYOUT.pilots].copy()
    logs, estimates = [], []
    for db in plan["snrs"]:
        y = signal+10**(-db/20.)*unit
        n = acquisition_noise(tx[:2560], y[:2560], 581)
        waves = y.reshape(-1, 1024)[plan["acquisition"]:]
        jobs = [pool.submit(worker, kind, row["span"], read(RULE), n, option, waves, pilots)
                for kind, option in arms]
        results = [j.result() for j in jobs]
        data = paired(results, [k for k, _ in arms], x[:, LAYOUT.data])
        logs.append(data)
        estimates.append(n)
        print(target.stem, db, data["errors"].sum(1).tolist(), flush=True)
    with target.open("xb") as f:
        np.savez_compressed(f, data=np.stack(logs), noise=estimates)


def select(plan, errors, noise, rule):
    """对各先验分别拟合，再对两先验的总误码拟合共享配置。"""
    folds = plan["fit"]
    slots = np.array([[index(n, rule["centers"]) for n in row] for row in noise])
    e = errors.reshape(*noise.shape, len(plan["kinds"]), len(plan["discounts"]))
    options = np.asarray(plan["discounts"][1:])
    names = [*plan["kinds"], "shared"]
    policy = {name: [] for name in names}
    audit = []
    for i in range(len(rule["centers"])):
        part = e[:folds][slots[:folds] == i]
        if len(part) == 0:
            raise ValueError("缺少训练分档")
        counts = part.sum(0)
        audit.append(dict(n=len(part), counts=counts.tolist()))
        for name, a in zip(names, [*counts, counts.sum(0)], strict=True):
            pick = min(range(len(options)), key=lambda j: (a[j+1], abs(options[j]-.5), options[j]))
            policy[name].append(float(options[pick]))
    return dict(centers=rule["centers"], discount=policy, training=audit, slots=slots.tolist())


def run(plan):
    inputs = manifest()
    if inputs != read(LOCK):
        raise ValueError("与已封存版本不符")
    verify_git([*inputs, LOCK.relative_to(ROOT).as_posix()])
    if not (OUT/"bank.json").exists():
        sources = []
        for stamp in groups()["training"]:
            if not stamp.startswith("2025-09-10T"):
                raise ValueError("训练日期错误")
            row = read(SOURCE)["records"][stamp]
            path = ROOT/"artifacts"/plan["trajectories"]/(key(stamp)+".npy")
            sources.append((key(stamp), path, row["trajectory_sha256"], row["geo"]["span_hz"]))
        bank(plan, inputs, OUT, STORE, sources)
    saved = read(OUT/"bank.json")
    if saved["inputs"] != inputs:
        raise ValueError("库与代码不一致")
    arms = [(k, a) for k in plan["kinds"] for a in plan["discounts"]]
    errors, noise, rows = [], [], {}
    with ProcessPoolExecutor(4) as pool:
        for stamp in groups()["training"]:
            stem = key(stamp)
            target = OUT/(stem+".npz")
            if not target.exists():
                evaluate(pool, plan, saved["rows"][stem], STORE/target.name, target, receive, arms)
            with np.load(target, allow_pickle=False) as f:
                validate(f["data"])
                errors.append(f["data"]["errors"].sum(-1))
                noise.append(f["noise"])
                rows[stem] = dict(errors=errors[-1].tolist(), sha256=digest(target))
    result = select(plan, np.stack(errors), np.stack(noise), read(RULE))
    if manifest() != inputs:
        raise ValueError("计算中版本发生变化")
    write_json(OUT/"summary.json", dict(rows=rows, policy=result))
    print(result["discount"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("seal", "run"))
    if p.parse_args().mode == "seal":
        write_json(LOCK, manifest())
    else:
        run(read(PLAN))
