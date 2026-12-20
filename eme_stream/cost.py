"""已有同一录波上的计算预算对照，输出逐帧耗时和与原模型的判决差异。"""
import argparse
from hashlib import sha256
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from eme_stream.benchmark import environment, samples, summarize
from eme_stream.replay import (Fitted, Front, FRAME, HEADER, LAYOUT, MODELS, ROOT, digest, git_head,
                               load, manifest, read, source, write_json)
from eme_stream.speed import make
from eme_tail.replay import development

PLAN = ROOT / "docs/protocols/eme_speed01.json"


def inputs():
    out = manifest()
    for path in [PLAN, *[Path(__file__).with_name(f"{s}.py") for s in ("cost", "speed", "benchmark")]]:
        out[path.relative_to(ROOT).as_posix()] = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return out


def truth(name):
    if name == "zenodo_40":
        item, = development(dict(rates=[40], sessions=[]))
        assert item[0] == name
        return np.stack([x[LAYOUT.data] > 0 for x, _ in item[-1]])
    session, = [x for x in load() if x["id"] == name]
    f = Front(session)
    return np.stack([source(f.tx, a, a + FRAME)[LAYOUT.data] > 0
                     for a in HEADER + np.arange(f.frames) * FRAME])


def capture(model, y, k, tol):
    output = []
    times = []
    residual = 0.
    model.reset()
    for frame, pilot in zip(y, k, strict=True):
        a = perf_counter_ns()
        z, d = model.step(frame, pilot)
        times.append((perf_counter_ns() - a) / 1e6)
        if not np.isfinite(z).all() or not 0 <= d["residual"] <= 1.05 * tol:
            raise ArithmeticError("软输出或求解误差异常")
        residual = max(residual, d["residual"])
        output.append(z > 0)
    bits = np.stack(output)
    return bits, dict(times=times, max_residual=float(residual),
                      decisions=sha256(np.packbits(bits).tobytes()).hexdigest())


def paired(outputs, labels):
    d = np.stack(outputs) != labels
    base = d[:1]
    return np.stack([x.sum(-1) for x in (d, base & ~d, ~base & d)], axis=-1).astype("<i2")


def settings(plan, rate):
    return {f"r{rank}_e{round(-np.log10(t))}":dict(rank=rank, tolerance=t)
            for rank in plan["ranks"][str(rate)] for t in plan["tolerances"]}


def analyze(info, data, rate):
    if data.shape != (len(info), len(info[0]["trials"][0]["times"]), 3):
        raise ValueError("归档尺寸不符")
    err, saved, lost = data.transpose(2, 0, 1)
    if (np.any(data < 0) or np.any(data > 768) or not np.array_equal(err-err[:1], lost-saved)
            or np.any(lost > err) or np.any(saved > err[:1]) or np.any(lost + saved > 768)):
        raise ValueError("配对计数不符")
    summary = {}
    for i, item in enumerate(info):
        trials = item["trials"]
        if len({t["decisions"] for t in trials}) != 1 or len(trials) != 3:
            raise ValueError("重置后的判决不一致")
        measures = [summarize(t["times"], rate) for t in trials]
        if any(x["frames"] != data.shape[1] for x in measures):
            raise ValueError("计时长度不符")
        summary[item["name"]] = dict(errors=int(err[i].sum()), bits=int(err.shape[1]*768),
                                      saved=int(saved[i].sum()), lost=int(lost[i].sum()),
                                      mean=float(np.mean([t["times"] for t in trials])),
                                      p95=float(np.percentile([t["times"] for t in trials], 95)),
                                      over=sum(x["over"] for x in measures),
                                      missed=sum(x["missed"] for x in measures),
                                      peak=max(x["peak_delay"] for x in measures), runs=measures)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    plan = read(PLAN)
    env = environment()
    out.mkdir(parents=True)
    write_json(out / "run.json", dict(plan=plan, env=env, commit=git_head(), inputs=inputs()))
    report = {}
    for name, rate, noise, y, k in samples():
        if name not in plan["sessions"]:
            continue
        fitted = Fitted.load(MODELS / f"r{rate}.npz")
        configs = settings(plan, rate)
        models = {key: make(fitted, noise, **opts) for key, opts in configs.items()}
        for key, model in models.items():
            capture(model, y[:5], k[:5], configs[key]["tolerance"])
        seq = list(configs)
        cache = {}
        raw = {key:dict(name=key, trials=[]) for key in seq}
        for order in (seq, seq[::-1], seq[1:]+seq[:1]):
            for key in order:
                bits, run = capture(models[key], y, k, configs[key]["tolerance"])
                raw[key]["trials"].append(run)
                if key in cache and not np.array_equal(bits, cache[key]):
                    raise ArithmeticError("重放结果不一致")
                cache[key] = bits
                print(name, key, round(float(np.mean(run["times"])), 2), flush=True)
        reference = read(ROOT / "docs/results/eme_stream_bench01" / f"{name}.json")[0]["decisions"]
        if raw[seq[0]]["trials"][0]["decisions"] != reference:
            raise ArithmeticError("原配置与已归档计时判决摘要不符")
        data = paired([cache[key] for key in seq], truth(name))
        path = out / f"{name}.npz"
        np.savez_compressed(path, data=data)
        info = list(raw.values())
        write_json(out / f"{name}.json", info)
        report[name] = dict(sha256=digest(path), rate=rate, arms=analyze(info, data, rate))
    if list(report) != plan["sessions"]:
        raise ValueError("未覆盖所有计时对象")
    write_json(out / "summary.json", report)


if __name__ == "__main__":
    main()
