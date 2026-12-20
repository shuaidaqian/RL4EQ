"""原始文件验证、双站轨迹提取和两个留样预测诊断。"""
import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

from eme_bridge.replay import git_head, write_json
from eme_external.run import verify_git
from eme_moments.experiment import ROOT, digest, read
from .estimate import extract, trajectory, validation
from .front import dechirp, sync
from .geometry import OUTPUT, SOURCE
from .replay import closure
from .source import RATE, STEP, TAPS, observation, verify_reference


PLAN = ROOT / "docs/protocols/eme_chirp01.json"
LOCK = PLAN.with_suffix(".lock.json")


def manifest():
    selected = [PLAN, SOURCE, OUTPUT, ROOT / "docs/protocols/eme_geometry01.json",
                ROOT / "eme_geometry/horizons.py", ROOT / "eme_bridge/replay.py",
                ROOT / "eme_external/run.py", ROOT / "eme_moments/experiment.py",
                *sorted((ROOT / "eme_chirp").glob("*.py")),
                *sorted((ROOT / "eme_stockert").glob("*.py"))]
    return {p.relative_to(ROOT).as_posix():sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in selected}


def key(stamp):
    return stamp.replace("-", "").replace(":", "")


def describe(h):
    power = abs(h)**2
    pdp = power.mean(0)
    delay = np.arange(len(pdp))*1e3/RATE
    p = pdp/pdp.sum()
    anchor = float(p @ delay)
    rho = {}
    for step in (1, 2, 5, 10, 20, 50, 100):
        x, y = h[:-step], h[step:]
        a = np.vdot(x, y)/np.linalg.norm(x)/np.linalg.norm(y)
        rho[str(step*10)] = [float(a.real), float(a.imag)]
    return dict(mean_power=float(pdp.sum()), delay_90_ms=float(delay[np.searchsorted(p.cumsum(), .9)]),
                delay_mean_ms=anchor, rms_delay_ms=float(np.sqrt(p @ (delay-anchor)**2)),
                ten_ms_power_percentiles=np.percentile(power.sum(1), [5, 50, 95]).tolist(),
                early_power_fraction=float(p[:50].sum()), final_fraction=float(p[-10:].sum()),
                lag_ms=rho)


def process(stamp, plan, storage, download=False):
    raw, logs, geo = observation(stamp, download)
    weights, timing = sync(raw, geo)
    z = dechirp(raw, geo, weights, timing["start"], plan["start_s"], plan["duration_s"])
    width = geo["span_hz"]/2 + plan["margin_hz"]
    tests = validation(z, width)
    bands, coef, noise = extract(z, width)
    start = RATE*plan["start_s"]
    h = trajectory(coef, bands, start)
    if h.shape != (2400, TAPS) or not np.isfinite(h).all() or not np.any(abs(h) > 0.):
        raise ArithmeticError("复轨迹无效")
    closed = closure(h, coef, bands, start)
    if closed["relative_rms"] > 1e-5:
        raise ArithmeticError("两条独立重构路径不一致")
    path = storage / (key(stamp)+".npy")
    with path.open("xb") as f:
        np.save(f, h, allow_pickle=False)
    report = dict(stamp=stamp, files=logs, geo=geo, timing=timing, spacing=STEP,
                  half_band=width, noise=noise, observed_power=float(np.mean(abs(z)**2)),
                  estimated=describe(h), checks=tests, closure=closed, trajectory_sha256=digest(path))
    return report, np.mean(abs(h)**2, 0), np.sum(abs(h)**2, 1)


def execute(mode, folder, storage, download):
    inputs = manifest()
    if mode == "evaluation":
        if inputs != read(LOCK):
            raise ValueError("与事先约定的输入不符")
        verify_git([*inputs, LOCK.relative_to(ROOT).as_posix()])
    plan = read(PLAN)
    selected = read(SOURCE)[mode]
    folder.mkdir(parents=True)
    storage.mkdir(parents=True)
    tx = verify_reference(download)
    write_json(folder / "run.json", dict(mode=mode, plan=plan, selected=selected, tx=tx, inputs=inputs,
                                         commit=git_head()))
    rows, arrays = {}, {}
    for stamp in selected:
        print(stamp, flush=True)
        row, profile, power = process(stamp, plan, storage, download=download)
        rows[stamp] = row
        arrays[key(stamp)+"_pdp"] = profile
        arrays[key(stamp)+"_power"] = power
        write_json(folder / (key(stamp)+".json"), row)
        print(stamp, row["checks"]["gaps"]["skill"], row["closure"]["relative_rms"], flush=True)
    if manifest() != inputs:
        raise ValueError("提取期间程序变动")
    path = folder / "profiles.npz"
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)
    write_json(folder / "summary.json", dict(profiles_sha256=digest(path), records=rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("development", "evaluation", "seal"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "seal":
        write_json(LOCK, manifest())
        return
    plan = read(PLAN)
    name = plan["development"] if args.mode == "development" else plan["experiment"]
    folder = args.output if args.output else ROOT / "docs/results" / name
    storage = args.output / "local" if args.output else ROOT / "artifacts" / name
    execute(args.mode, folder, storage, args.download)


if __name__ == "__main__":
    main()
