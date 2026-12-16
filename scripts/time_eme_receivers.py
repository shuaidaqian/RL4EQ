"""单进程依次回放开发 IQ，计时不含预处理、初始化与事后评分。"""
import argparse
import json
import platform
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np
import scipy

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_bridge.replay import git_head, write_json
from eme_bridge.receiver import build
from eme_tail.replay import development


def main():
    from threadpoolctl import threadpool_info
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    archive = ROOT/"docs/results/eme_bridge_dev01"
    plan = json.loads((archive/"run.json").read_text(encoding="utf8"))["protocol"]
    archived = [json.loads(s) for s in (archive/"frames.jsonl").read_text(encoding="utf8").splitlines()]
    expected = {(r["session"], r["arm"], r["frame"]): r["errors"] for r in archived}
    libs = [dict(api=p["internal_api"], threads=p["num_threads"]) for p in threadpool_info()
            if p["user_api"]=="blas"]
    if not libs or any(p["threads"]!=1 for p in libs):
        raise ValueError("请先设置 BLAS 单线程")
    measured = []
    for session, rate, noise, stream in development(plan):
        frames = list(stream)
        for arm in ("online", "half"):
            t = perf_counter_ns()
            receiver = build(rate, noise, plan["arms"][arm])
            setup = (perf_counter_ns()-t)*1e-6
            results = []
            for i, (x, y) in enumerate(frames):
                pilot = x[receiver.layout.pilots]
                t = perf_counter_ns()
                z, _ = receiver.step(y, pilot)
                elapsed = (perf_counter_ns()-t)*1e-6
                errors = int(((z>0)!=(x[receiver.layout.data]>0)).sum())
                if errors!=expected[session, arm, i]:
                    raise ValueError("与开发回放的逐帧计数不一致")
                results.append(dict(frame=i, ms=elapsed, errors=errors))
            print(session, arm, len(results), flush=True)
            measured.append(dict(session=session, rate=rate, arm=arm, setup_ms=setup, steps=results))
    write_json(output, dict(commit=git_head(), processor=platform.processor(), blas=libs,
                            numpy=np.__version__, scipy=scipy.__version__, measured=measured))


if __name__=="__main__":
    main()
