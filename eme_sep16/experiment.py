"""冻结双站外部统计试验。传播端与只见波形和导频的接收端分开。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
from itertools import product
import json
import subprocess

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from eme_bridge.receiver import build
from eme_bridge.replay import git_head, manifest, write_json
from eme_stress.wave import N, Path, draw_path, scatter, phase
from eme_stress.run import DETAIL, finish
from evaluation.seed_registry import reserve_seeds
from measured_eme.blocks import Layout
from measured_eme.observations import ROOT, digest
from measured_eme.rates import acquisition_noise
from .extract import SEAL, SPEC

PLAN = ROOT/"docs/protocols/eme_sep16_confirm01.json"
LOCK = PLAN.with_suffix(".lock.json")
PROFILES = SEAL.parent/"profiles.npz"


def inputs():
    codes = manifest(PLAN, "eme_stress", "eme_sep16", "eme_report")
    for p in (SPEC, SEAL, SEAL.parent/"summary.json", ROOT/"evaluation/seed_registry.py"):
        codes[p.relative_to(ROOT).as_posix()] = sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    codes[PROFILES.relative_to(ROOT).as_posix()] = digest(PROFILES)
    return codes


def assignments(plan):
    scenes = [(rate, s, q, m) for rate, count in zip(plan["rates"], plan["repetitions"], strict=True)
              for _ in range(count) for s, q, m in product(plan["stations"], plan["q"], plan["motions"])]
    return list(zip(plan["seeds"], scenes, strict=True))


def schedule(path, scale):
    times = tuple(scale*i for i in path.events)
    ref = Path(path.kind, path.first, path.last, times)
    # 用 10 k 参考坐标描述物理时间。高速捕获也保留 102.4 ms。
    freq = ref.frequency(128*scale)
    return ref, np.r_[np.full((scale-1)*N, path.first), freq]


def generate(seed, scene):
    rate, station, q, motion = scene
    scale = rate//10
    with np.load(PROFILES, allow_pickle=False) as maps:
        w = maps[f"{station}_{rate}_q{q}"]
    rng = np.random.default_rng(seed)
    path, hz = schedule(draw_path(rng, motion), scale)
    frequency = np.arange(-32, 33)*.5+rng.uniform(-.25, .25, w.shape)

    def circular(shape):
        return (rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2.)

    a = circular(w.shape)*np.sqrt(w)
    tx = rng.choice([-1., 1.], len(hz)+len(w)-1)
    history = sliding_window_view(tx, len(w))[:, ::-1]
    # scatter 与 phase 以 10 ksample/s 计。真实频率除以 scale 后，每符号相位相同。
    clean = scatter(history, a, frequency/scale, block=128 if scale==1 else 32)*phase(hz/scale)
    return (tx[len(w)-1:].reshape(-1, N), clean.reshape(-1, N), circular(len(hz)).reshape(-1, N),
            hz.reshape(-1, N)[scale:].mean(1), path)


def decode(rate, params, noise, rx, pilots):
    device = build(rate, noise, params)
    decisions = np.empty((len(rx), 768), bool)
    stats = np.zeros(len(rx), DETAIL)
    for i, (y, pilot) in enumerate(zip(rx, pilots, strict=True)):
        z, info = device.step(y, pilot)
        if z.shape!=(768,) or not np.isfinite(z).all():
            raise ArithmeticError("无效均衡输出")
        decisions[i] = z>0
        for key in ("hz", "q2", "ms", "residual"):
            stats[key][i] = info[key]
    return decisions, stats


def one(plan, seed, scene):
    rate = scene[0]
    scale = rate//10
    x, signal, noise, hz, path = generate(seed, scene)
    layout = Layout.clusters(4)
    pilot = x[scale:, layout.pilots].copy()
    first = np.flatnonzero(layout.data)<256
    rows = np.empty((len(plan["snrs"]), len(plan["arms"]), len(hz)), DETAIL)
    calibration = []
    for j, snr in enumerate(plan["snrs"]):
        y = signal+10**(-snr/20.)*noise
        n = 512*scale
        estimate = acquisition_noise(x.ravel()[:n], y.ravel()[:n], 116*scale+1)
        calibration.append(dict(snr=snr, estimate=estimate, rx_hash=sha256(y.tobytes()).hexdigest()))
        outputs = {k: decode(rate, params, estimate, y[scale:], pilot) for k, params in plan["arms"].items()}
        truth = x[scale:, layout.data]>0
        baseline = outputs["online"][0]!=truth
        for k, (z, diag) in enumerate(outputs.values()):
            wrong = z!=truth
            diag["errors"] = wrong.sum(1)
            diag["first"] = wrong[:, first].sum(1)
            diag["online_only"] = (baseline & ~wrong).sum(1)
            diag["arm_only"] = (wrong & ~baseline).sum(1)
            rows[j, k] = diag
    info = dict(seed=seed, scene=scene, path=asdict(path), calibration=calibration,
                signal_power=float(np.mean(abs(signal[scale:])**2)), unit_power=float(np.mean(abs(noise[scale:])**2)))
    return rows, hz, info


def run_rate(plan, jobs, output, rate, pool):
    folder = output/f"r{rate}"
    folder.mkdir()
    batch = [(s, scene) for s, scene in jobs if scene[0]==rate]
    tasks = {pool.submit(one, plan, seed, scene): seed for seed, scene in batch}
    done = {}
    for i, task in enumerate(as_completed(tasks), 1):
        seed = tasks[task]
        data, hz, info = task.result()
        if seed!=info["seed"]:
            raise RuntimeError("会话编号异常")
        part = folder/f"{seed}.npz"
        with part.open("xb") as f:
            np.savez_compressed(f, data=data, offsets=hz)
        info["sha256"] = digest(part)
        done[seed] = info
        print(rate, i, len(tasks), seed, flush=True)
    if inputs()!=json.loads(LOCK.read_text(encoding="utf8")):
        raise RuntimeError("运行中输入变化")
    write_json(folder/"audit.json", dict(rate=rate, axes=["snr", "arm", "frame"],
                                          runs=[done[s] for s, _ in batch]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    jobs = assignments(plan)
    if args.seal:
        write_json(LOCK, inputs())
        return
    codes = json.loads(LOCK.read_text(encoding="utf8"))
    if inputs()!=codes:
        raise RuntimeError("输入与冻结版本不同")
    tracked = [*codes, LOCK.relative_to(ROOT).as_posix()]
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *tracked],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *tracked], cwd=ROOT, check=True)
    head, name = git_head(), plan["experiment"]
    output = ROOT/"docs/results"/name
    if output.exists():
        raise FileExistsError(output)
    registry = reserve_seeds(ROOT, experiment=name, seeds=plan["seeds"], purpose="confirmation",
                             details=dict(protocol=PLAN.name, lock=sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest(), commit=head))
    try:
        output.mkdir(parents=True)
        write_json(output/"run.json", dict(commit=head, protocol=plan, lock=sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()))
        with ProcessPoolExecutor(3) as pool:
            for rate in plan["rates"]:
                run_rate(plan, jobs, output, rate, pool)
        write_json(output/"complete.json", dict(status="completed", sessions=len(jobs)))
    except BaseException as error:
        finish(registry, name, "failed", str(error) or type(error).__name__)
        raise
    finish(registry, name, "completed", f"外部统计分层配对，共 {len(jobs)} 个独立随机场。")


if __name__=="__main__":
    main()
