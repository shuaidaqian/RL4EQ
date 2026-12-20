"""逐帧单线程测量已导出接收机的耗时和虚拟队列，不重叠不同会话。"""
import argparse
from hashlib import sha256
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np
import scipy

from eme_geometry.development import PLAN as ORIGINAL
from eme_stream.replay import (Front, Fitted, Receiver, LAYOUT, LIBRARY, MODELS, PLAN,
                               checked, digest, git_head, load, manifest, read, write_json)
from eme_tail.replay import development
from lunar_eq.build import SIX


def queue(elapsed, period):
    """每帧收齐即入队，先到先服务。返回相对入队时刻的完成时延。"""
    if not 0 < period < np.inf or len(elapsed) == 0 or not np.all(np.isfinite(elapsed)) or min(elapsed) <= 0:
        raise ValueError("帧长和耗时必须为有限正数")
    delay = []
    for ms in elapsed:
        delay.append(ms + max(delay[-1] - period, 0.) if delay else ms)
    return np.array(delay)


def summarize(times, rate):
    period = 1024 / rate
    d = queue(times, period)
    return dict(frames=len(times), period=period, mean=float(np.mean(times)),
                p50=float(np.percentile(times, 50)), p95=float(np.percentile(times, 95)),
                p99=float(np.percentile(times, 99)), maximum=float(max(times)),
                over=int((np.array(times)>period).sum()), missed=int((d>period).sum()),
                peak_delay=float(d.max()), final_delay=float(d[-1]))


def samples():
    plan = read(ORIGINAL)
    for name, rate, noise, stream in development(plan):
        y, k = [], []
        for x, frame in stream:
            y.append(frame)
            k.append(x[LAYOUT.pilots])
        yield name, rate, noise, np.stack(y), np.stack(k)
    split = read(PLAN)
    long = split["sessions"][0]
    session, = [x for x in load() if x["id"] == long]
    y, k, meta = checked(Front(session), long, split)
    yield long, 50, meta["noise"], y, k


def replay(model, y, k):
    output = sha256()
    times, residuals = [], []
    for frame, pilot in zip(y, k, strict=True):
        start = perf_counter_ns()
        z, d = model.step(frame, pilot)
        times.append((perf_counter_ns() - start) / 1e6)
        if z.shape != (768,) or not np.isfinite(z).all() or d["residual"] > 1.05e-5:
            raise ValueError("无效解码")
        residuals.append(d["residual"])
        output.update(np.packbits(z > 0).tobytes())
    return dict(times=times, maximum_residual=float(max(residuals)), decisions=output.hexdigest())


def environment():
    threads = {k:os.getenv(k) for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")}
    if set(threads.values()) != {"1"}:
        raise ValueError("需固定单线程")
    fft = Path(os.environ["EME_FFTW"])
    return dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
                os=platform.platform(), cpu=platform.processor(), threads=threads,
                binaries={p.name:digest(p) for p in (LIBRARY, SIX, fft)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    out = parser.parse_args().output
    env = environment()
    out.mkdir(parents=True)
    code = sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    write_json(out / "run.json", dict(commit=git_head(), env=env, inputs=manifest(), benchmark=code))
    summary = {}
    for name, rate, noise, y, k in samples():
        start = perf_counter_ns()
        fitted = Fitted.load(MODELS / f"r{rate}.npz")
        loaded = perf_counter_ns()
        model = Receiver(fitted, noise, native=True)
        built = perf_counter_ns()
        warm = replay(model, y[:5], k[:5])
        trials = []
        for _ in range(3):
            model.reset()
            trials.append(replay(model, y, k))
        hashes = {t["decisions"] for t in trials}
        if len(hashes) != 1:
            raise ArithmeticError("重置后三次重放判决不一致")
        performances = [summarize(t["times"], rate) for t in trials]
        summary[name] = dict(rate=rate, rank=fitted.rank, load_ms=(loaded-start)/1e6,
                             build_ms=(built-loaded)/1e6, warmup_ms=warm["times"], trials=performances)
        write_json(out / f"{name}.json", trials)
        print(name, [(round(d["mean"], 2), d["over"], d["missed"]) for d in performances], flush=True)
    write_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()
