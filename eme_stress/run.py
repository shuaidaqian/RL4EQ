"""先登记全新种子，再生成逐符号时变信号与配对接收记录。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from eme_bridge.receiver import build
from eme_bridge.replay import git_head, manifest, write_json
from evaluation.seed_registry import reserve_seeds
from measured_eme.blocks import Layout
from measured_eme.observations import ROOT, digest
from measured_eme.rates import acquisition_noise
from .wave import L, N, synthesize


DETAIL = np.dtype([
    ("errors", "<i2"), ("first", "<i2"), ("online_only", "<i2"), ("arm_only", "<i2"),
    ("hz", "<f8"), ("q2", "<f8"), ("ms", "<f4"), ("residual", "<f8"),
])


def decode(params, noise, y, pilots):
    """接收器仅取得观测、允许使用的已知符号和估噪。"""
    receiver = build(10, noise, params)
    data = np.zeros((len(y), 768), bool)
    diag = np.zeros(len(y), DETAIL)
    for i, (samples, known) in enumerate(zip(y, pilots, strict=True)):
        z, stat = receiver.step(samples, known)
        if z.shape != (768,) or not np.isfinite(z).all():
            raise ArithmeticError("均衡器输出无效")
        data[i] = z>0
        for key in ("hz", "q2", "ms", "residual"):
            diag[key][i] = stat[key]
    return data, diag


def record(plan, index):
    seed, scene = plan["seeds"][index], plan["scenes"][index]
    x, clean, unit, hz, path = synthesize(seed, scene, plan["frames"])
    layout = Layout.clusters(4)
    known = x[1:, layout.pilots].copy()
    first = np.flatnonzero(layout.data)<256
    rows = np.empty((len(plan["snrs"]), len(plan["arms"]), len(hz)), DETAIL)
    calibration = []
    for j, snr in enumerate(plan["snrs"]):
        y = clean + 10**(-snr/20.)*unit
        noise = acquisition_noise(x[0, :512], y[0, :512], L)
        calibration.append(dict(snr=snr, estimate=noise, rx_hash=sha256(y.tobytes()).hexdigest()))
        out = {k: decode(params, noise, y[1:], known) for k, params in plan["arms"].items()}
        truth = x[1:, layout.data]>0
        ref = out["online"][0] != truth
        for k, (decision, diag) in enumerate(out.values()):
            miss = decision != truth
            diag["errors"] = miss.sum(1)
            diag["first"] = miss[:, first].sum(1)
            diag["online_only"] = (ref & ~miss).sum(1)
            diag["arm_only"] = (miss & ~ref).sum(1)
            rows[j, k] = diag
    info = dict(seed=seed, scene=scene, path=asdict(path), calibration=calibration,
                signal_power=float(np.mean(abs(clean[1:])**2)), noise_power=float(np.mean(abs(unit[1:])**2)))
    return index, rows, hz, info


def verify(plan):
    expected = {"development": "dev", "confirmation": "confirm"}
    if (not re.fullmatch("eme_stress_"+expected[plan["purpose"]]+"[0-9]+", plan["experiment"])
            or plan["rates"] != [10] or plan["snrs"] != [0, 5, 10, 15] or plan["frames"] < 128
            or len(plan["scenes"]) != len(plan["seeds"]) or plan["arms"]["online"] != {}):
        raise ValueError("协议与本实验不一致")
    for obs, q, kind in plan["scenes"]:
        if obs not in (3, 4) or q not in (1, 2) or kind not in ("fixed", "ramp", "step", "repeat"):
            raise ValueError("模拟场景不在开发图与频移轨迹范围内")


def finish(registry, name, status, note):
    record = json.loads(registry.read_text(encoding="utf8"))
    entry = next(r for r in record["experiments"] if r["experiment"] == name)
    entry.update(status=status, completion_note=note)
    temp = registry.with_suffix(".tmp")
    temp.write_text(json.dumps(record, ensure_ascii=False, indent=2)+"\n", encoding="utf8")
    temp.replace(registry)


def execute(protocol, plan, output, codes, head):
    output.mkdir(parents=True)
    write_json(output/"run.json", dict(commit=head, protocol=plan, hashes=codes))
    count = len(plan["seeds"])
    data = np.empty((count, len(plan["snrs"]), len(plan["arms"]), plan["frames"]), DETAIL)
    offsets = np.empty((count, plan["frames"]))
    audit = [None]*count
    with ProcessPoolExecutor(3) as pool:
        jobs = [pool.submit(record, plan, i) for i in range(count)]
        try:
            for n, task in enumerate(as_completed(jobs), 1):
                i, data_i, hz, info = task.result()
                data[i], offsets[i], audit[i] = data_i, hz, info
                print(n, count, info["seed"], flush=True)
        except BaseException:
            for job in jobs:
                job.cancel()
            raise
    if manifest(protocol, "eme_stress") != codes:
        raise RuntimeError("运行期间输入变更")
    path = output/"frames.npz"
    np.savez_compressed(path, data=data, offsets=offsets)
    write_json(output/"audit.json", dict(status="completed", frames_sha256=digest(path),
                                         axes=["seed", "snr", "arm", "frame"], runs=audit))
    return f"已完成 {count} 个连续会话，共 {data.size} 个逐帧记录。"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    args = parser.parse_args()
    protocol = args.protocol.resolve()
    plan = json.loads(protocol.read_text(encoding="utf8"))
    verify(plan)
    name = plan["experiment"]
    output = ROOT/"docs/results"/name
    if output.exists():
        raise FileExistsError(output)
    codes = manifest(protocol, "eme_stress")
    head = git_head()
    registry = reserve_seeds(ROOT, experiment=name, seeds=plan["seeds"], purpose=plan["purpose"],
                             details=dict(protocol=protocol.name, hashes=codes, commit=head))
    try:
        note = execute(protocol, plan, output, codes, head)
    except BaseException as error:
        finish(registry, name, "failed", str(error) or type(error).__name__)
        raise
    finish(registry, name, "completed", note)


if __name__ == "__main__":
    main()
