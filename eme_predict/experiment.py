"""对比使用或不使用复抽头历史的导频预测。仿真与原开发录波分开归档。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from eme_external.analysis import recovery
from eme_external.fields import generate as sep11
from eme_external.run import verify_git
from eme_external.source import OBSERVATION, GEOMETRY
from eme_geometry.law import width, learn
from eme_moments.experiment import (ROOT, acquisition_noise, assignments, decode, development, digest,
                                    finish, git_head, load_rate, read, reserve_seeds, validate, windows, write_json)
from eme_sep16.experiment import generate as sep16, PROFILES
from eme_stream.replay import LAYOUT, MODELS, manifest as original
from eme_stream.benchmark import environment
from lunar_eq import Fitted, fit
from .receiver import Receiver, lag_table


PLAN = ROOT / "docs/protocols/eme_predict_dev01.json"
LOCK = PLAN.with_suffix(".lock.json")


def manifest():
    out = original()
    for p in (PLAN, GEOMETRY, OBSERVATION / "profiles.npz", PROFILES, *sorted((ROOT / "eme_predict").glob("*.py")), ROOT / "eme_stream/benchmark.py", ROOT / "eme_external/analysis.py",
            ROOT / "eme_external/fields.py", ROOT / "eme_external/source.py", ROOT / "eme_external/run.py"):
        out[p.relative_to(ROOT).as_posix()] = (digest(p) if p.suffix == ".npz" else
            sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest())
    return dict(sorted(out.items()))


def span(site):
    if site == "late":
        return read(GEOMETRY)["summary"]["target"]["width"]
    if site not in ("stockert", "ata0", "ata1"):
        raise ValueError("未知观测配置")
    return width("sep16_stockert" if site == "stockert" else "sep16_ata")


@lru_cache(maxsize=12)
def offline(rate, hz):
    law = learn(rate, hz)
    return fit(rate, hz), lag_table(law)


def device(fitted, lag, noise, opts, native=True):
    options = dict(opts)
    moments = lag if options.pop("moment", False) else None
    return Receiver(fitted, noise, native=native, moments=moments, **options)


def decisions(fitted, lag, noise, arms, y, pilots):
    return [decode(device(fitted, lag, noise, opts), y, pilots) for opts in arms.values()]


def score(results, truth):
    baseline = results[0][0] != truth
    for z, d in results:
        wrong = z != truth
        d["errors"] = wrong.sum(1)
        d["first"] = wrong[:, :192].sum(1)
        d["ref_only"] = (baseline & ~wrong).sum(1)
        d["arm_only"] = (wrong & ~baseline).sum(1)
    out = np.stack([d for _, d in results])
    validate(out)
    return out


def generate(seed, scene):
    rate, site, q, motion = scene
    if site == "late":
        return sep11(seed, (rate, "stockert", q, motion))
    return sep16(seed, scene)


def one(plan, seed, scene):
    rate, site, _, _ = scene
    scale = rate // 10
    params = offline(rate, span(site))
    x, clean, noise, hz, path = generate(seed, scene)
    data, audit = [], []
    pilots = x[scale:, LAYOUT.pilots].copy()
    for db in plan["snrs"]:
        y = clean + 10**(-db/20.)*noise
        n = 512*scale
        estimate = acquisition_noise(x.ravel()[:n], y.ravel()[:n], 116*scale+1)
        audit.append(dict(snr=db, estimate=estimate, rx_hash=sha256(y.tobytes()).hexdigest()))
        predictions = decisions(*params, estimate, plan["arms"], y[scale:], pilots)
        data.append(score(predictions, x[scale:, LAYOUT.data] > 0))
    return np.stack(data), hz, dict(seed=seed, scene=scene, path=asdict(path), calibration=audit,
                                   span=params[0].span_hz, rank=params[0].rank)


def batch(folder, plan, rate, workers):
    jobs = [j for j in assignments(plan) if j[1][0] == rate]
    output = folder / f"r{rate}"
    output.mkdir()
    temp = ROOT / "artifacts" / plan["experiment"]
    temp.mkdir(exist_ok=True, parents=True)
    results = [None]*len(jobs)
    with ProcessPoolExecutor(workers) as pool:
        tasks = {pool.submit(one, plan, *job): i for i, job in enumerate(jobs)}
        for count, task in enumerate(as_completed(tasks), 1):
            i = tasks[task]
            row, hz, meta = task.result()
            if meta["seed"] != jobs[i][0]:
                raise ValueError("随机场编号不一致")
            results[i] = row, hz, meta
            with (temp / f"{meta['seed']}.npz").open("xb") as f:
                np.savez_compressed(f, data=row, offsets=hz, info=json.dumps(meta))
            print(rate, count, len(jobs), meta["seed"], flush=True)
    data, offsets, info = zip(*results, strict=True)
    path = output / "frames.npz"
    np.savez_compressed(path, data=np.stack(data), offsets=np.stack(offsets))
    write_json(output / "audit.json", dict(sha256=digest(path), sessions=info))


def check(plan, data):
    validate(data)
    for i, opts in enumerate(plan["arms"].values()):
        d = data[..., i, :]
        if not np.all(d["beta"] == opts.get("strength", .5)):
            raise ValueError("端点回归参数不符")
        if not opts.get("moment", False) and (d["arm_only"][..., 0].any() or d["ref_only"][..., 0].any()):
            raise ValueError("首帧不应受前一帧端点的影响")


def analyze(plan, folder, rate):
    data, hz, sessions = load_rate(plan, folder, rate)
    check(plan, data)
    scale = rate//10
    mae = abs(data["hz"] - hz[:, None, None, :])
    wait, censored, events = recovery(mae, sessions, scale)
    errors = data["errors"] / 768.
    ev = windows(rate, errors, sessions)
    out = {}
    for i, name in enumerate(plan["arms"]):
        e = errors[:, :, i]
        detail = []
        for j, db in enumerate(plan["snrs"]):
            x = e[:, j]
            detail.append(dict(snr=db, ber=float(x.mean()), mae=float(mae[:, j, i].mean()),
                               early=float(x[:, :scale].mean()), last=float(x[:, -scale:].mean()),
                               eighths=x.reshape(len(x), 8, -1).mean((0, 2)).tolist(),
                               changes=ev[:, j, i].mean(0).tolist(), wait=float(wait[:, j, i].mean()),
                               censored=int(censored[j, i]), events=events))
        gain = (errors[:, :, 0]-e).mean((1, 2))
        out[name] = dict(ber=float(e.mean()), mae=float(mae[:, :, i].mean()),
                         wait=float(wait[:, :, i].mean()), changes=ev[:, :, i].mean((0, 1)).tolist(),
                         wins=int((gain>0).sum()), losses=int((gain<0).sum()), snr=detail,
                         stations={k:float(e[[s["scene"][1] == k for s in sessions]].mean())
                                   for k in plan["stations"]})
    return out


def numerical(fitted, lag, noise, rx, pilots, expected):
    a = device(fitted, lag, noise, {}, False)
    b = device(fitted, lag, noise, {})
    rows = []
    for t, (y, k) in enumerate(zip(rx, pilots, strict=True)):
        z, d = a.step(y, k)
        u, h = b.step(y, k)
        if (not np.array_equal(u>0, expected[t]) or max(d["residual"], h["residual"])>1.05e-5
                or not np.isfinite(z).all()):
            raise ValueError("复放不一致或求解失败")
        rows.append((int(np.sum((z>0) != (u>0))), float(max(abs(z-u))), abs(d["hz"]-h["hz"])))
    return dict(flips=sum(r[0] for r in rows), max_soft=max(r[1] for r in rows), max_hz=max(r[2] for r in rows))


def real(plan, out, run):
    out.mkdir(parents=True)
    write_json(out / "run.json", dict(run, plan={k:v for k, v in plan.items() if k != "seeds"}))
    rows = {}
    for name, rate, noise, stream in development(plan["real"]):
        fitted = Fitted.load(MODELS / f"r{rate}.npz")
        lag = lag_table(learn(rate, fitted.span_hz))
        x, y = (np.stack(a) for a in zip(*list(stream), strict=True))
        pilots = x[:, LAYOUT.pilots].copy()
        results = decisions(fitted, lag, noise, plan["arms"], y, pilots)
        num = numerical(fitted, lag, noise, y, pilots, results[list(plan["arms"]).index("predict")][0])
        d = score(results, x[:, LAYOUT.data] > 0)
        check(plan, d)
        path = out / f"{name}.npz"
        np.savez_compressed(path, data=d)
        counts = {key:int(r["errors"].sum()) for key, r in zip(plan["arms"], d, strict=True)}
        rows[name] = dict(sha256=digest(path), bits=len(y)*768, numerical=num, errors=counts)
        print(name, counts, num, flush=True)
    write_json(out / "summary.json", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "real", "simulation"))
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    plan = read(PLAN)
    inputs = manifest()
    if args.mode == "seal":
        write_json(LOCK, inputs)
        return
    if inputs != read(LOCK):
        raise ValueError("与冻结清单不符")
    verify_git([*inputs, LOCK.relative_to(ROOT).as_posix()])
    run = dict(inputs=inputs, env=environment(), commit=git_head(), workers=args.workers)
    if args.mode == "real":
        real(plan, ROOT / "docs/results" / plan["real_experiment"], dict(run, workers=1))
        return
    name = plan["experiment"]
    out = ROOT / "docs/results" / name
    if out.exists() or args.workers < 1:
        raise ValueError("结果目录或进程数不符")
    record = reserve_seeds(ROOT, experiment=name, purpose=plan["purpose"], seeds=plan["seeds"],
                           details=dict(commit=run["commit"], protocol=PLAN.name, lock=sha256(
                               LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()))
    try:
        out.mkdir(parents=True)
        write_json(out / "run.json", dict(run, plan=plan))
        for rate in plan["rates"]:
            batch(out, plan, rate, args.workers)
        if manifest() != inputs:
            raise RuntimeError("运行输入改变")
        write_json(out / "summary.json", {str(r):analyze(plan, out, r) for r in plan["rates"]})
    except BaseException as exc:
        finish(record, name, "failed", str(exc) or type(exc).__name__)
        raise
    finish(record, name, "completed", "两个速率各 48 场的六种条件导频对照完成。")


if __name__ == "__main__":
    main()
