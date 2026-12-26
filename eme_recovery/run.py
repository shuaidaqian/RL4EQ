"""同波形重启和未预告的频率阶跃。标签只在父进程评分时使用。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import os

import numpy as np

from eme_direct.run import pair
from eme_transition import benchmark as dev
from eme_transition.receiver import build, DTYPE
from eme_transition.train import (ROOT, RULE, LAYOUT, acquisition_noise, bank, digest, index,
                                  read, score, verify_git, write_json)
from .analysis import summarize, validate_trial

PLAN = ROOT/"docs/protocols/eme_recovery01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
STORE = ROOT/"artifacts"/PLAN.stem


def manifest():
    if dev.manifest() != read(dev.LOCK):
        raise ValueError("开发版本已变")
    paths = [PLAN, dev.LOCK, dev.POLICY, RULE, ROOT/"eme_validation/analysis.py",
             *sorted((ROOT/"eme_recovery").glob("*.py"))]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in paths}


def receive(arm, span, rule, noise, discount, waves, pilots):
    if waves.shape != (len(waves),1024) or pilots.shape != (len(waves),224):
        raise ValueError("波形与更新导频不配对")
    device = build("track", span, rule, noise, None if arm == "old" else discount)
    if arm == "without_prediction":
        device.prediction.beta = 0.
    elif arm not in ("joint", "old"):
        raise ValueError("未知配置")
    output = np.empty((len(waves),96), np.uint8)
    stats = np.zeros(len(waves), DTYPE)
    for i, (y, p) in enumerate(zip(waves, pilots, strict=True)):
        z, info = device.step(y, p)
        expected = 0. if arm == "without_prediction" else .5
        if info["pilot_beta"] != expected or z.shape != (768,) or not np.isfinite(z).all():
            raise ValueError("预测折扣或数据输出异常")
        output[i] = np.packbits(z > 0)
        for field in ("hz","q2","residual"):
            stats[field][i] = info[field]
        stats["beta"][i] = info["strength"]
        stats["reset"][i] = info["reset_probability"]
    return output, stats


def readout(rows, truth):
    return score([(np.unpackbits(b, axis=-1).astype(bool), d.copy()) for b,d in rows], truth)


def window(pool, plan, span, noise, discount, y, x):
    n = plan["event_frame"]
    pilots = x[:, LAYOUT.pilots].copy()
    config = dict(plan, acquisition=0, frames=len(y))
    signals = [y]+[pair(config, y.ravel(), hz)[1] for hz in plan["deltas"][1:]]
    def submit(arm, wave, p):
        return pool.submit(receive, arm, span, read(RULE), noise, discount, wave, p)
    jobs = [[submit(arm, wave, pilots) for arm in plan["arms"]] for wave in signals]
    extra = submit("joint", y[n:], pilots[n:])
    rows = [[job.result() for job in group] for group in jobs]
    restart = extra.result()
    for group in rows:
        for a, b in zip(rows[0], group, strict=True):
            if not np.array_equal(a[0][:n], b[0][:n]) or not np.array_equal(a[1][:n], b[1][:n]):
                raise ValueError("受扰前输出不一致")
            if not np.array_equal(group[0][0][0], b[0][0]):
                raise ValueError("同先验首次输出不同")
    truth = x[:, LAYOUT.data] > 0
    main = rows[0][0]
    paired = readout([(main[0][n:], main[1][n:]), restart], truth[n:])
    return np.stack([readout(group, truth) for group in rows]), paired


def collect(pool, name, item, plan, policy):
    path = STORE/(name+".npz")
    if digest(path) != item["sha256"]:
        raise ValueError("刺激摘要不符")
    with np.load(path,allow_pickle=False) as f:
        tx, clean, unit = f["tx"], f["signal"], f["noise"]
    start = plan["acquisition"]*1024
    shape = (plan["windows"], -1, 1024)
    data, reset, estimates = [], [], []
    for snr in plan["snrs"]:
        signal = clean+10**(-snr/20.)*unit
        n = acquisition_noise(tx[:2560], signal[:2560], 581)
        discount = policy["discount"]["shared"][index(n, policy["centers"])]
        records = [window(pool, plan, item["span"], n, discount, y, x)
                   for y,x in zip(signal[start:].reshape(shape), tx[start:].reshape(shape), strict=True)]
        data.append(np.stack([r[0] for r in records]))
        reset.append(np.stack([r[1] for r in records]))
        estimates.append(n)
        print(name, snr, "完成", flush=True)
    result = dict(data=np.stack(data), reset=np.stack(reset), noise=np.array(estimates))
    validate_trial(result, plan, policy)
    temp = OUT/(name+".pending")
    with temp.open("wb") as f:
        np.savez_compressed(f, **result)
    os.rename(temp, OUT/(name+".npz"))


def run(mode):
    plan, inputs = read(PLAN), manifest()
    if mode == "seal":
        write_json(LOCK, inputs)
        return
    if inputs != read(LOCK):
        raise ValueError("封存摘要不符")
    verify_git([*inputs, LOCK.relative_to(ROOT).as_posix()])
    sources = dev.sources(plan)
    if mode == "bank":
        bank(plan, inputs, OUT, STORE, sources)
        return
    saved = read(OUT/"bank.json")
    rows = saved["rows"]
    if saved["inputs"] != inputs or list(rows) != [s[0] for s in sources]:
        raise ValueError("刺激顺序或代码变化")
    for (name, _, expected, span), seed in zip(sources, plan["seeds"], strict=True):
        r = rows[name]
        if (r["source"], r["span"], r["seed"]) != (expected, span, seed):
            raise ValueError("刺激来源错误")
    policy = read(dev.POLICY)["policy"]
    if mode == "score":
        with ProcessPoolExecutor(4) as pool:
            for name, item in rows.items():
                if not (OUT/(name+".npz")).exists():
                    collect(pool, name, item, plan, policy)
    result = summarize(OUT, rows, plan, policy)
    if manifest() != inputs:
        raise ValueError("运行期版本变化")
    if mode == "audit":
        if read(OUT/"summary.json") != result:
            raise ValueError("逐帧复核失败")
    else:
        write_json(OUT/"summary.json", result)
    print([k for k,v in result["tests"].items() if v["supported"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["seal","bank","score","audit"])
    run(parser.parse_args().mode)
