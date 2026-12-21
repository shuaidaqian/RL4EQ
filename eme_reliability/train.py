"""训练集交叉比较回归均值校正和 BPSK 末级检测。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from eme_confidence.inputs import (PLAN as SOURCE, FOLDER, STORE, LAYOUT, ROOT, assignment, digest,
                                   git_head, read, verify_git, waveform, write_json)
from eme_confidence.measure import targets
from eme_direct.receiver import manual
from eme_tracks.train import fit, EXPORT
from .readout import Readout

PLAN = ROOT / "docs/protocols/eme_reliability_train01.json"


def model(kind, span):
    if kind == "hand":
        return manual()
    trained = fit(span, kind)
    return trained.fitted, trained.moments


def trace(kind, alpha, rounds, damping, span, noise, rx, pilots):
    fitted, moments = model(kind, span)
    dev = Readout(fitted, noise, moments, alpha=alpha, rounds=rounds, damping=damping)
    channel, variance, pred, gains = [], [], [], []
    peak = 0.
    for y, k in zip(rx, pilots, strict=True):
        _, info = dev.step(y, k)
        peak = max(peak, info["residual"])
        channel.append(dev.refiner.edge.mean)
        variance.append(dev.refiner.edge.variance)
        pred.append(np.packbits(dev.outputs > 0, axis=-1))
        gains.append([len(info["gains"])-1, info["gains"][0]])
    if peak > 1.05e-5:
        raise ArithmeticError("迭代残差越界")
    return np.stack(pred), np.stack(channel), np.stack(variance), np.array(gains), peak


def score(result, x, target):
    bits, h, var, gains, residual = result
    bad = (np.unpackbits(bits, axis=-1) > 0) != (x[:, None, LAYOUT.data] > 0)
    miss = abs(h-target)**2
    stats = np.column_stack([miss.sum(1), var.sum(1), miss[:, :8].sum(1), var[:, :8].sum(1), gains])
    if not np.isfinite(stats).all():
        raise ArithmeticError("训练统计无效")
    return dict(errors=bad.sum(-1, dtype=np.int16), diagnostics=stats, peak=np.float64(residual))


def main(folder, workers):
    plan, source, audit = read(PLAN), read(SOURCE), read(FOLDER / "summary.json")
    if plan["snrs"] != source["snrs"] or source["experiment"] != plan["inputs"]:
        raise ValueError("训练刺激不一致")
    files = [PLAN, SOURCE, EXPORT, FOLDER / "summary.json", ROOT / "eme_confidence/inputs.py",
             ROOT / "eme_confidence/measure.py", ROOT / "eme_tracks/train.py",
             *sorted((ROOT / "eme_reliability").glob("*.py"))]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in files}
    verify_git(list(hashes))
    folder.mkdir(parents=True)
    write_json(folder / "run.json", dict(plan=plan, inputs=hashes, commit=git_head(), workers=workers,
               axes=["snr", "prior", "alpha", "time", "round_or_diagnostic"],
               statistics=["squared_error", "reported", "error_early", "reported_early", "rounds", "gain"]))
    n = plan["first_frames"]
    records = {}
    with ProcessPoolExecutor(workers) as pool:
        for stamp, seed, span, path in assignment():
            ref = audit[stamp]
            if ref["seed"] != seed or ref["source"] != digest(path):
                raise ValueError("波形与复轨迹不匹配")
            target = targets(np.load(path, allow_pickle=False), source)[:n]
            rows, noise = [], []
            for db, rx, pilots, estimate, x in waveform(STORE / f"{seed}.npz", ref):
                noise.append(estimate)
                jobs = [pool.submit(trace, kind, alpha, plan["rounds"], plan["damping"],
                                    span, estimate, rx[:n], pilots[:n])
                        for kind in plan["priors"] for alpha in plan["strengths"]]
                results = [j.result() for j in jobs]
                rows.extend(score(result, x[:n], target) for result in results)
                print(seed, db, [r["errors"].sum(0).tolist() for r in rows[-len(jobs):]], flush=True)
                del results, jobs
            shape = len(noise), len(plan["priors"]), len(plan["strengths"])
            arrays = {k: np.stack([r[k] for r in rows]).reshape(*shape, *rows[0][k].shape)
                      for k in rows[0]}
            dest = folder / f"{seed}.npz"
            with dest.open("xb") as f:
                np.savez_compressed(f, **arrays)
            records[stamp] = dict(seed=seed, noise=noise, sha256=digest(dest))
    if any(digest(ROOT / k) != v for k, v in hashes.items()):
        raise ValueError("训练期间输入变动")
    write_json(folder / "summary.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/results" / PLAN.stem)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    main(args.output, args.workers)
