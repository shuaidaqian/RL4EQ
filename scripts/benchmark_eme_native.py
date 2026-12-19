"""重放开发记录并保存逐帧数值差异、吞吐与虚拟队列。"""
from hashlib import sha256
import argparse
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_bridge.replay import git_head, manifest, write_json
from eme_native.build import LIBRARY, SOURCE
from eme_native.receiver import NativeReceiver, CompactReceiver
from eme_tail.replay import development


def inputs(protocol):
    paths = manifest(protocol, "eme_frequency", "eme_compact", "eme_native")
    for path in (SOURCE, Path(__file__)):
        paths[path.relative_to(ROOT).as_posix()] = sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return paths


def replay(model, frames):
    seq = []
    for x, y in frames:
        pilot = x[model.layout.pilots]
        start = perf_counter_ns()
        z, stats = model.step(y, pilot)
        ms = (perf_counter_ns()-start)*1e-6
        if not np.isfinite(z).all():
            raise ArithmeticError("出现无效软输出")
        seq.append((z, stats["hz"], stats["residual"], ms))
    return seq


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    protocol = ROOT/"docs/protocols/eme_native_dev01.json"
    plan = json.loads(protocol.read_text(encoding="utf8"))
    paths = inputs(protocol)
    fft = Path(os.environ["EME_FFTW"])
    threads = {key:os.getenv(key) for key in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS")}
    if set(threads.values()) != {"1"}:
        raise ValueError("单线程基准需固定三项线程数")
    env = dict(python=sys.version.split()[0], numpy=np.__version__, scipy=scipy.__version__,
               os=platform.platform(), cpu=platform.processor(), fft=fft.name, threads=threads,
               binaries={p.name: sha256(p.read_bytes()).hexdigest() for p in (LIBRARY, fft)})
    out.mkdir(parents=True)
    write_json(out/"run.json", dict(commit=git_head(), protocol=plan, inputs=paths, env=env))
    summary = []
    with (out/"frames.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for session, rate, noise, stream in development(plan):
            frames, cache = list(stream), {}
            for order, arms in enumerate(plan["orders"]):
                for arm in arms:
                    tol = plan["arms"][arm]
                    strength = plan["strength"][str(rate)]
                    m = (CompactReceiver(rate, noise, strength=strength) if tol is None else
                         NativeReceiver(rate, noise, strength=strength, tol=tol))
                    rows = replay(m, frames)
                    if arm in cache:
                        for prev, r in zip(cache[arm], rows, strict=True):
                            if not np.array_equal(prev[0], r[0]):
                                raise ArithmeticError("重复执行不一致")
                    else:
                        cache[arm] = rows
                    meta = dict(session=session, rate=rate, arm=arm, order=order)
                    queue, details = 0., []
                    for i, (z, hz, residual, ms) in enumerate(rows):
                        ref, ref_hz = cache["reference"][i][:2]
                        if residual > 1.05*(tol or 1e-5) or abs(hz-ref_hz) > 1e-7:
                            raise ArithmeticError("残差或慢变量不符")
                        queue = max(0., queue+ms-1024/rate)
                        err = int(np.count_nonzero((z>0) != (frames[i][0][m.layout.data]>0)))
                        row = dict(frame=i, errors=err, ms=ms, queue=queue, residual=residual,
                                   hz_diff=abs(hz-ref_hz), max_diff=float(np.max(abs(z-ref))),
                                   flips=int(np.count_nonzero((z>0) != (ref>0))))
                        details.append(row)
                        f.write(json.dumps(dict(**meta, **row), allow_nan=False)+"\n")
                    f.flush()
                    ms = [d["ms"] for d in details]
                    summary.append(dict(**meta, bits=768*len(ms), errors=sum(d["errors"] for d in details),
                                        flips=sum(d["flips"] for d in details),
                                        max_diff=max(d["max_diff"] for d in details),
                                        mean_ms=float(np.mean(ms)), p95_ms=float(np.percentile(ms,95)),
                                        over=sum(t>1024/rate for t in ms),
                                        max_queue=max(d["queue"] for d in details), end_queue=queue))
            print(session, [q["errors"] for q in summary if q["session"]==session and not q["order"]], flush=True)
    if paths != inputs(protocol):
        raise RuntimeError("输入或实现有变化")
    write_json(out/"summary.json", dict(status="completed", results=summary))


if __name__ == "__main__":
    main()
