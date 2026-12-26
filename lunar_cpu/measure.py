"""先核验原始回波上的误差和判决，再以长录波独立计时。"""
import argparse
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

from eme_stream.benchmark import environment, queue, summarize
from eme_transition.real import ROOT, load, capture, Front, source, FRAME, HEADER, LAYOUT, OUT as REAL
from eme_transition.train import digest, read, write_json, git_head, verify_git
from eme_transfer.run import BUNDLE
from lunar_transition import Offline
from .build import LIBRARY
from .receiver import CPU

PLAN = ROOT/"docs/protocols/eme_cpu01.json"
SCORES = ROOT/"docs/results/eme_cpu_dev01"
TIME = ROOT/"docs/results/eme_cpu_time01"


def manifest():
    paths = [PLAN, REAL/"summary.json", REAL/"run.json", BUNDLE, ROOT/"eme_native/kernel.cpp",
             ROOT/"lunar_fast/receiver.py", ROOT/"lunar_transition/model.py", ROOT/"eme_stream/benchmark.py",
             ROOT/"eme_transition/receiver.py", ROOT/"eme_transition/gaussian.py",
             *sorted((ROOT/"lunar_cpu").glob("*.py")), ROOT/"lunar_cpu/frame.cpp"]
    verify_git([v.relative_to(ROOT).as_posix() for v in paths])
    return {p.relative_to(ROOT).as_posix(): (digest(p) if p.suffix==".npz" else
            sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()) for p in paths}


def start(dest):
    inputs = manifest()
    env = environment()
    env["binaries"][LIBRARY.name] = digest(LIBRARY)
    desc = dict(environment=env, inputs=inputs, plan=read(PLAN))
    dest.mkdir(exist_ok=True)
    if not (dest/"run.json").exists():
        write_json(dest/"run.json", dict(commit=git_head(), **desc))
    if any(read(dest/"run.json")[k] != v for k, v in desc.items()):
        raise ValueError("配置或二进制环境已变化")
    return desc


def setup(config, noise, mode):
    return config.receiver(noise) if mode is None else CPU(config, noise, **mode)


def decisions(z):
    return sha256(np.packbits(z > 0).tobytes()).hexdigest()


def replay(d, waves, pilots):
    n = len(waves)
    soft = np.empty((n, 768))
    elapsed = np.empty(n)
    hz = np.empty(n)
    residual = np.empty(n)
    for i, (y, p) in enumerate(zip(waves, pilots, strict=True)):
        start_time = perf_counter_ns()
        z, info = d.step(y, p)
        elapsed[i] = (perf_counter_ns()-start_time)/1.e6
        soft[i], hz[i], residual[i] = z, info["hz"], info["residual"]
    if not np.isfinite(soft).all() or not np.isfinite(hz).all():
        raise ValueError("软值或频率未通过检查")
    return soft, hz, residual, elapsed


def recording(session):
    row = read(REAL/"summary.json")[session]
    front = Front(next(r for r in load() if r["id"]==session))
    waves, pilots, hashes = capture(front)
    if any(row[k] != v for k, v in hashes.items()) or front.frames != row["frames"]:
        raise ValueError("录波输入变动")
    config = Offline.load(BUNDLE).project(read(REAL/"run.json")["span"])
    return front, waves, pilots, hashes, config


def score():
    run = start(SCORES)
    rows = {}
    for name, row in read(REAL/"summary.json").items():
        path = SCORES/(name+".json")
        if not path.exists():
            front, waves, pilots, hashes, config = recording(name)
            logs = {}
            for arm, mode in run["plan"]["cases"].items():
                device = setup(config, hashes["noise"], mode)
                soft, hz, residual, _ = replay(device, waves, pilots)
                logs[arm] = (soft, hz, residual, device.message.mean.copy())
            # 先完成所有判决，再读取遮蔽位置。
            truth = np.stack([source(front.tx, i, i+FRAME)[LAYOUT.data]>0
                              for i in range(HEADER, HEADER+FRAME*len(waves), FRAME)])
            ref, h0, _, last = logs["reference"]
            old = REAL/(name+".npz")
            if digest(old) != row["sha256"]:
                raise ValueError("旧存档变动")
            with np.load(old, allow_pickle=False) as f:
                if not np.array_equal(f["data"]["errors"][0], ((ref>0)!=truth).sum(1)):
                    raise ValueError("旧参考逐帧错误未复现")
            cases = {}
            for arm, (z, h, residual, mean) in logs.items():
                mismatch = (z>0) != (ref>0)
                counts = ((z>0) != truth).sum(1)
                cases[arm] = dict(errors=counts.tolist(), total=int(counts.sum()),
                    disagreements=int(mismatch.sum()), max_soft=float(np.max(abs(z-ref))),
                    max_hz=float(np.max(abs(h-h0))), max_final_mean=float(np.max(abs(mean-last))),
                    residual=float(residual.max()), decisions=decisions(z))
            write_json(path, dict(inputs=hashes, frames=len(waves), results=cases))
        rows[name] = read(path)
        print(name, [(k, v["total"]) for k,v in rows[name]["results"].items()], flush=True)
    if manifest()!=run["inputs"]:
        raise ValueError("计算中版本变化")
    total = {k: sum(v["results"][k]["total"] for v in rows.values()) for k in run["plan"]["cases"]}
    write_json(SCORES/"summary.json", dict(frames=sum(v["frames"] for v in rows.values()), errors=total))


def timed():
    run = start(TIME)
    plan = run["plan"]
    past = read(SCORES/"run.json")
    if any(past[k] != v for k, v in run.items()):
        raise ValueError("计时配置与评分环境不符")
    name = plan["long"]
    _, waves, pilots, hashes, config = recording(name)
    expected = read(SCORES/(name+".json"))
    if hashes!=expected["inputs"]:
        raise ValueError("输入与归档不同")
    results = {}
    for i in range(plan["repeat"]):
        names = list(plan["cases"])
        offset = (2*i)%len(names)
        for arm in names[offset:]+names[:offset]:
            dest = TIME/f"{arm}_{i}.json"
            if not dest.exists():
                device = setup(config, hashes["noise"], plan["cases"][arm])
                k = plan["warmup"]
                replay(device, waves[:k], pilots[:k])
                device.reset()
                z, _, residual, elapsed = replay(device, waves, pilots)
                write_json(dest, dict(times=elapsed.tolist(), residual=float(residual.max()),
                                      decisions=decisions(z)))
            row = read(dest)
            if row["decisions"] != expected["results"][arm]["decisions"]:
                raise ValueError("复测判决与性能归档不同")
            times = row["times"]
            metrics = summarize(times, plan["rate"])
            delay = queue(times, FRAME/plan["rate"])
            metrics.update(queue_p99=float(np.percentile(delay, 99)))
            results.setdefault(arm, []).append(metrics)
            print(i, arm, round(metrics["mean"], 3), metrics["missed"], flush=True)
    if manifest()!=run["inputs"]:
        raise ValueError("计时中版本变化")
    write_json(TIME/"summary.json", results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("score", "timed"))
    if parser.parse_args().mode == "score":
        score()
    else:
        timed()
