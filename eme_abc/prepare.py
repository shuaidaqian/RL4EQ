"""第一研究点的可控信道预训练样本及独立训练日的实测校准样本。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from math import ceil

import numpy as np

from eme_chirp.replay import HOP, propagate
from eme_chirp.extract import key
from eme_modelcase.channel import synthesize
from eme_projection.prior import CELL
from eme_stress.run import finish
from evaluation.seed_registry import reserve_seeds
from .common import (ROOT, PLAN, OUT, CACHE, ARCHIVE, REGISTRY, check, digest,
                     head, inputs, read, save, write)
from .features import prefix


def sessions(p):
    source = read(ROOT / "docs/results/eme_tracks_train01/summary.json")["records"]
    check(len(source) == p["train_sources"] and all(
        t.startswith(p["train_date"]+"T") for t in source), "校准日期不符")
    for i in range(p["simulations"]):
        yield ("sim", i, p["first_sim_seed"]+i, p["spans"][i % len(p["spans"])], 0, "")
    for i, (stamp, row) in enumerate(sorted(source.items())):
        for j in range(p["steps"]):
            k = i*p["steps"] + j
            yield (key(stamp), k, p["first_calibration_seed"]+k, row["geo"]["span_hz"],
                   j*p["stride"], row["trajectory_sha256"])


def make(p, item):
    kind, n, seed, span, offset, _ = item
    output = CACHE / "clips" / (str(seed)+".npz")
    if output.exists():
        return digest(output)
    a, b, c = [np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(3)]
    start = offset + p["first"]//HOP
    i = start + ceil(p["acquisition"]*1024/HOP)
    j = start + ceil((p["acquisition"]+p["frames"])*1024/HOP)
    if kind == "sim":
        h = synthesize(span, j+1, p["rays"], a)
        h /= np.sqrt(np.mean(np.sum(abs(h)**2, axis=1)))
    else:
        h = np.load(ARCHIVE / "eme_tracks_train01" / (kind+".npy"), mmap_mode="r")
    check(0 <= start < i < j <= len(h), "训练窗口越界")
    # 标签来自未来均方幅度，只用于离线训练。已知前缀与目标间另有 2,560 符号间隔。
    mass = np.bincount(CELL, weights=np.mean(abs(h[i:j])**2, axis=0))[:100]
    tx = b.choice([-1., 1.], size=p["known"]+580)
    y = propagate(h, start*HOP, tx)
    unit = (c.standard_normal(len(y)) + 1j*c.standard_normal(len(y))) / np.sqrt(2.)
    z = y[None, :] + (10.**(-np.array(p["snrs"])/20.))[:, None] * unit
    x = prefix(tx[580:], z)
    save(output, features=x, target=mass/mass.sum(), identity=np.array([seed, n, i, j]))
    return digest(output)


def run(workers):
    p = read(PLAN)
    tasks = list(sessions(p))
    ids = [v[2] for v in tasks] + p["initializations"]
    meta = dict(inputs=inputs(), count=len(tasks))
    tag = p["experiment"]+"_training"
    for name, expected in {(t[0], t[5]) for t in tasks if t[0] != "sim"}:
        check(digest(ARCHIVE / "eme_tracks_train01" / (name+".npy")) == expected, name)
    entries = [q for q in read(REGISTRY)["experiments"] if q["experiment"] == tag]
    if not entries:
        check(not CACHE.exists() and not (OUT/"training.json").exists(), "已有训练输入")
        reserve_seeds(ROOT, experiment=tag, seeds=ids, purpose="training",
                      details=dict(commit=head(), **meta))
    else:
        row = entries[0]
        check(row["status"] == "running" and row["seeds"] == ids and
              all(row["details"][k] == v for k,v in meta.items()), "非同一次运行或已完成")
    CACHE.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(workers) as pool:
        files = {}
        for k, (item, h) in enumerate(zip(tasks, pool.map(make, [p]*len(tasks), tasks), strict=True)):
            files[str(item[2])] = h
            if k % 100 == 0:
                print(k, item[0], flush=True)
    write(OUT / "training.json", dict(files=files, **meta))
    finish(REGISTRY, tag, "completed", "训练样本生成完毕。初始化按登记清单固定，供同一批预定训练。")
    print("已封存",len(tasks),"个片段",flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--workers", type=int, default=6)
    run(a.parse_args().workers)
