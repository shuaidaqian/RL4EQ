"""A/B/C 与消融共用同一接收函数。只在工作进程交卷后取未知位评分。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from time import monotonic

import numpy as np

from eme_projection.prior import inflate, totals
from eme_stockert import archive
from eme_transition import real
from eme_transition.train import LAYOUT, acquisition_noise
from lunar_transition import Offline
from .common import (ROOT, ARCHIVE, PR, PLAN, OUT, digest, code_hash, head,
                     check, inputs, read, save, write)
from .features import prefix, predict

SOURCES = ROOT/"docs/results/eme_integrated01"
ACTUAL = ROOT/"docs/results/eme_projection_real01"
LOCK = OUT/"receive.lock.json"


def seal():
    fit = read(OUT/"fit.json")
    check(fit["settings"]["input"] == digest(OUT/"training.json")
          and read(OUT/"training.json")["inputs"] == inputs(), "训练输入版本不一致")
    for k, h in fit["files"].items():
        check(digest(OUT/f"{k}.npz") == h, "权重摘要不符")
    files = [SOURCES/"bank.json", SOURCES/"summary.json", ACTUAL/"summary.json",
             OUT/"fit.json", real.OUT/"run.json", real.OUT/"summary.json"]
    for name in ("eme_abc", "eme_transition", "eme_reliability", "eme_native",
                 "lunar_transition", "eme_stockert", "eme_stream", "eme_age"):
        files.extend(sorted((ROOT/name).glob("*.py")))
    return {f.relative_to(ROOT).as_posix(): code_hash(f) for f in files}


def weights(arms):
    values = {}
    for a in arms:
        if a == "A":
            continue
        with np.load(OUT/f"{a}.npz", allow_pickle=False) as f:
            values[a] = {k:f[k] for k in f.files}
    return values


def cell_powers(models, features, base):
    m = totals(base.mass)
    q = m[:-1]/m[:-1].sum()
    table = [np.tile(m, (len(features), 1))]
    for arm, w in models.items():
        ref = (np.ones(100)/100 if arm.startswith("B") else q)
        p = predict(features, w, ref)
        table.append(np.column_stack((p*(1-m[-1]), np.full(len(features), m[-1]))))
    return np.stack(table, axis=1)


def receive(prior, span, noise, waves, pilots):
    """参数包在捕获后固定，逐帧只接触当帧样本和已知位置。"""
    check(waves.shape == (len(waves), 1024) and pilots.shape == (len(waves), 224),
          "在线接收接口错误")
    base = Offline.load(PR)
    offline = base if prior is None else replace(base, mass=inflate(prior))
    rx = offline.project(span).receiver(noise)
    bits = np.empty((len(waves), 96), np.uint8)
    worst = 0.
    for i, (y, k) in enumerate(zip(waves, pilots, strict=True)):
        z, info = rx.step(y, k)
        check(z.shape == (768,) and np.isfinite(z).all()
              and 0 <= info["residual"] <= 1.05e-5 and np.isfinite(info["hz"]), "接收异常")
        bits[i] = np.packbits(z > 0)
        worst = max(worst, info["residual"])
    return bits, worst


def execute(pool, span, noise, waves, pilots, cells):
    check(waves.shape[0] == len(noise) == len(cells), "配对数目有误")
    jobs = [pool.submit(receive, c if k else None, span, v, wave.copy(), pilots.copy())
            for wave, v, mass in zip(waves, noise, cells, strict=True)
            for k, c in enumerate(mass)]
    bits, residual = map(np.stack, zip(*(j.result() for j in jobs), strict=True))
    return bits.reshape(*cells.shape[:2], len(pilots), 96), residual.reshape(cells.shape[:2])


def run_trace(pool, name, row, p, models):
    path = ARCHIVE/"eme_integrated01"/(name+".npz")
    check(digest(path) == row["sha256"], "配对刺激摘要不一致")
    m, n = p["acquisition"], p["frames"]
    with np.load(path, allow_pickle=False) as f:
        tx, clean, unit = [f[k][:(m+n)*1024] for k in ("tx", "signal", "noise")]
    y = np.stack([clean+unit*10**(-db/20.) for db in p["snrs"]])
    head_size = p["known"]
    xn, yn = tx[:head_size].copy(), y[:, :head_size].copy()
    est = np.array([acquisition_noise(xn, u, 581) for u in yn])
    cells = cell_powers(models, prefix(xn, yn), Offline.load(PR))
    pilots = tx.reshape(-1, 1024)[m:, LAYOUT.pilots].copy()
    waves = y.reshape(4, -1, 1024)[:, m:].copy()
    bits, residual = execute(pool, row["span"], est, waves, pilots, cells)
    ref = np.packbits(tx.reshape(-1, 1024)[m:, LAYOUT.data] > 0, axis=-1)
    return dict(wrong=bits ^ ref, residual=residual, cells=cells, noise=est)


def run_real(pool, name, session, row, models):
    front = real.Front(session)
    span = read(real.OUT/"run.json")["span"]
    y, known, meta = real.capture(front)
    check(len(y) == row["frames"] and all(row[k] == v for k, v in meta.items()),
          "接收波形、位置或噪声不一致")
    active = front.active[:2560] @ front.weights["both"] / front.scale["both"]
    cells = cell_powers(models, prefix(front.head[:2560], active[None]), Offline.load(PR))
    est = np.array([meta["noise"]])
    bits, residual = execute(pool, span, est, y[None], known, cells)
    truth = np.stack([real.source(front.tx, t, t+1024)[LAYOUT.data] for t in
                      range(real.HEADER, real.HEADER+len(y)*1024, 1024)])
    return dict(wrong=bits ^ np.packbits(truth > 0, axis=-1),
                residual=residual, cells=cells, noise=est)


def audit(name, group, d, p, old):
    ref = (ACTUAL if group == "real" else SOURCES)/(name+".npz")
    check(digest(ref) == old[name]["sha256"], "历史对照摘要不一致")
    a = d["wrong"]
    frames = p["frames"] if group == "trace" else old[name]["frames"]
    shp = (4 if group == "trace" else 1, len(p["arms"]))
    check(a.dtype == np.uint8 and a.shape == (*shp, frames, 96), "输出形状不一致")
    check(d["residual"].shape == shp and np.all((d["residual"] >= 0) &
          (d["residual"] <= 1.05e-5)), "残差不合格")
    check(d["cells"].shape == (*shp, 101) and np.all(d["cells"] > 0)
          and np.allclose(d["cells"].sum(-1), 1., atol=1.e-12, rtol=0.)
          and np.all(d["cells"][:, :, -1] == d["cells"][0, 0, -1]), "先验不合格")
    with np.load(ref, allow_pickle=False) as f:
        if group == "trace":
            check(np.array_equal(a[:, 0, :64], f["wrong"][:, 0, 0, :64])
                  and np.allclose(d["noise"], f["noise"], rtol=1e-12, atol=0),
                  "A 前 64 帧或捕获估噪未复现")
        else:
            check(np.array_equal(a[0, 0], f["wrong"][3]), "A 实发判决未复现")
    return np.unpackbits(a, axis=-1).sum((-1,-2)).tolist()


def run(mode, workers):
    p = read(PLAN)
    check(p["arms"] == ["A","B","C","B0","C0","L"], "方法顺序改变")
    manifest = seal()
    if mode == "seal":
        write(LOCK, dict(files=manifest, commit=head()))
        return
    check(read(LOCK)["files"] == manifest, "输入或接收程序已更改")
    models = weights(p["arms"])
    trace = read(SOURCES/"bank.json")["rows"]
    original = read(real.OUT/"summary.json")
    check(len(trace) == 76 and len(original) == 6, "来源不完整")
    t = monotonic()
    rows = {}
    with ProcessPoolExecutor(workers) as pool:
        for group, src in (("trace", trace), ("real", original)):
            dest = OUT/group
            prior = read((ACTUAL if group == "real" else SOURCES)/"summary.json")
            if group == "trace":
                prior = prior["rows"]
            elif mode == "run":
                archive.ARCHIVE = ARCHIVE/"stockert"
                catalog = {r["id"]:r for r in real.load()}
            rows[group] = {}
            for idx, (name, row) in enumerate(src.items()):
                path = dest/(name+".npz")
                if not path.exists() and mode == "run":
                    d = (run_trace(pool, name, row, p, models) if group=="trace"
                         else run_real(pool, name, catalog[name], row, models))
                    audit(name, group, d, p, prior)
                    save(path, **d)
                with np.load(path, allow_pickle=False) as f:
                    errors = audit(name, group, dict(f), p, prior)
                rows[group][name] = dict(sha256=digest(path), errors=errors)
                if mode == "run":
                    print(group, idx+1, name, round(monotonic()-t,1), flush=True)
    result = dict(lock=digest(LOCK), rows=rows)
    if mode == "run":
        write(OUT/"summary.json", result)
    check(read(OUT/"summary.json") == result, "摘要错误")
    print("整批结果核对通过")


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("mode", choices=("seal", "run", "audit"))
    a.add_argument("--workers", type=int, default=8)
    args = a.parse_args()
    run(args.mode, args.workers)
