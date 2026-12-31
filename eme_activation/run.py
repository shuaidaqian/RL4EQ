"""固定模型后以独立刺激评分。所有新方法同一输入，评估进程仅交付判决。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
import numpy as np

from eme_neural.run import archive, real
from eme_stress.run import finish
from .common import (ARCHIVE, CAL, EVAL, FIT, LAYOUT, OUT, PLAN, REGISTRY, binary_hash, check,
                     code_hash, digest, earlier, head, read, register, require_commit, save, write)
from .calibration import (TRACE, calibrate, check_calibration, evaluation_lock, items,
                          model_lock, queue_jobs)
from .receiver import receive

POP = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1, dtype=np.int64)


def result_file(group, key):
    return OUT/group/(key+".npz")


def record(group, key, tx, bits, hz, residual, noise, wave, pilots):
    target = np.packbits(tx[:, LAYOUT.data] > 0, axis=-1)
    errors = bits ^ target
    save(result_file(group, key), base=errors[:, 0], delta=errors[:, 1:] ^ errors[:, :1],
         hz=hz, residual=residual, noise=noise, wave=wave, pilots=pilots, hash=binary_hash(errors),
         lock=code_hash(EVAL), verified=True)


def real_jobs(pool):
    previous = archive.ARCHIVE
    try:
        archive.ARCHIVE = ARCHIVE/"stockert"
        catalog = {r["id"]: r for r in real.load()}
        span = read(real.OUT/"run.json")["span"]
        tasks = []
        for k, past in read(real.OUT/"summary.json").items():
            if result_file("real", k).exists():
                continue
            front = real.Front(catalog[k])
            y, pilots, meta = real.capture(front)
            check(len(y) == past["frames"] and all(past[q] == v for q, v in meta.items()),
                  "旧实发观测有变")
            job = pool.submit(receive, span, meta["noise"], y, pilots, read(PLAN), read(FIT))
            tasks.append((job, k, front, meta))
        for job, k, front, meta in tasks:
            bits, hz, res = job.result()
            x = np.stack([real.source(front.tx, i, i+1024) for i in
                          range(real.HEADER, real.HEADER+len(hz)*1024, 1024)])
            record("real", k, x, bits[None], hz[None], np.array([res]), np.array([meta["noise"]]),
                   meta["receive_hash"], meta["pilot_hash"])
            print("实发", k, flush=True)
    finally:
        archive.ARCHIVE = previous


def unpack(group, r, p):
    name = r["id"]
    file = result_file(group, name)
    with np.load(file, allow_pickle=False) as z:
        a = z["base"][:, None]
        e = np.concatenate((a, a ^ z["delta"]), axis=1)
        n = 1 if group == "real" else len(p["snr"])
        arms = earlier.methods(p)
        noise = z["noise"]
        check(e.shape == (n, len(arms), r["frames"], 96) and e.dtype == np.uint8 and
              z["verified"].item() and z["lock"].item() == code_hash(EVAL)
              and z["hash"].item() == binary_hash(e) and
              z["hz"].shape == (n, r["frames"]) and np.isfinite(z["hz"]).all()
              and noise.shape == z["residual"].shape == (n,) and
              np.isfinite(noise).all() and (noise > 0.).all() and
              np.all((z["residual"] >= 0.) & (z["residual"] <= 1.05e-5)), "封存判决异常")
        for k in p["mix"]:
            change = e[:, arms.index(k)] ^ a[:, 0]
            source = e[:, arms.index(k[1:])] ^ a[:, 0]
            check(not np.any(change & ~source), "非负组合改变了两路一致位")
        if group == "real":
            ref = read(earlier.OUT/"real.json")
            old = earlier.OUT/"real"/file.name
            check(digest(old) == ref["rows"][name]["sha256"], "既有实发摘要异常")
            with np.load(old, allow_pickle=False) as prev:
                base = prev["base"][:, None]
                raw = np.concatenate((base, base ^ prev["delta"]), axis=1)
                keep = ("A", "F", "TF")
                check(np.array_equal(raw[:, [ref["arms"].index(k) for k in keep]],
                                     e[:, [arms.index(k) for k in keep]]) and
                      all(np.array_equal(prev[k], z[k]) for k in ("noise", "hz", "wave", "pilots")),
                      "A、F、TF 逐位复现或原始实发输入异常")
        return e, noise


def audit(group):
    p = read(PLAN)
    rows = {}
    for r in items(group):
        e, noise = unpack(group, r, p)
        rows[r["id"]] = dict(errors=POP[e].sum((-1, -2)).tolist(), frames=r["frames"],
                             sha256=digest(result_file(group, r["id"])), noise=noise.tolist(),
                             shared=r.get("shared", False))
    check(set((OUT/group).glob("*.npz")) == {result_file(group, k) for k in rows}, "多余判决文件")
    return dict(lock=code_hash(EVAL), arms=earlier.methods(p), rows=rows)


def execute(group, workers):
    if group == "seal":
        write(CAL, model_lock())
        return
    if group == "calibrate":
        calibrate(workers)
        return
    check(evaluation_lock() == read(EVAL) and model_lock() == read(CAL), "评估输入有变")
    if group == "audit":
        for g in ("stockert", "wsrt", "real"):
            check(audit(g) == read(OUT/(g+".json")), "评估汇总不符")
        print("成对激活归档复核通过")
        return
    check_calibration()
    require_commit([TRACE, FIT, EVAL])
    label = register(group, [r["stimulus"] for r in items(group)]) if group != "real" else None
    run = OUT/(group+".run.json")
    if not run.exists():
        write(run, dict(commit=head(), lock=code_hash(EVAL), workers=workers))
    check(read(run)["lock"] == code_hash(EVAL), "评估时版本变化")

    def complete(key, pending, p):
        jobs, x, nv, wave, pilots = pending
        bits, hz, res = [np.stack(t) for t in zip(*(job.result() for job in jobs), strict=True)]
        record(group, key, x, bits, hz, res, nv, wave, pilots)

    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        if group == "real":
            real_jobs(pool)
        else:
            queue_jobs(group, pool, lambda key: result_file(group, key), complete)
    check(evaluation_lock() == read(EVAL) and model_lock() == read(CAL), "评估中版本变化")
    write(OUT/(group+".json"), audit(group))
    if label:
        finish(REGISTRY, label, "completed", "成对激活对照独立刺激，按站点记录四档误码和逐位变化。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "calibrate", "stockert", "wsrt", "real", "audit"))
    parser.add_argument("--workers", type=int, default=7)
    args = parser.parse_args()
    execute(args.mode, args.workers)
