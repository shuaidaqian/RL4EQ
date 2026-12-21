"""在已评分的长录波上比较检测增益近似与不同迭代预算。"""
from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_stream.benchmark import environment, summarize
from eme_stream.replay import Front, HEADER, LAYOUT, PLAN, checked, load, source
from eme_validation.receiver import training
from eme_validation.run import RULE, check, digest, git_head, read, verify_git, write_json
from lunar_fast import Fast

CASES = {"spectral": [1e-5, 3, 2], "two_two": [.01, 2, 2],
         "one_two": [.01, 1, 2], "one_one": [.01, 1, 1]}


def run(device, y, pilots):
    out, times, residuals = [], [], []
    for frame, pilot in zip(y, pilots, strict=True):
        t = perf_counter_ns()
        z, info = device.step(frame, pilot)
        times.append((perf_counter_ns()-t)/1e6)
        residuals.append(info["residual"])
        out.append(z > 0)
    return np.stack(out), times, float(max(residuals))


def main(dest):
    paths = [Path(__file__).resolve(), *sorted((ROOT / "lunar_fast").glob("*.py"))]
    inputs = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    verify_git(list(inputs))
    check()
    env = environment()
    run_info = read(ROOT / "docs/results/eme_calibrated_real01/run.json")
    name = "11_30_02"
    front = Front(next(s for s in load() if s["id"] == name))
    y, pilots, meta = checked(front, name, read(PLAN))
    rule, model = read(RULE), training("track", run_info["span"])
    dest.mkdir(parents=True)
    write_json(dest / "run.json", dict(commit=git_head(), inputs=inputs, session=name, input=meta,
               environment=env, rule=rule, span=run_info["span"], warmup=8, cases=CASES))
    reference, rows = {}, {}
    for i in range(3):
        for arm in list(CASES)[i:]+list(CASES)[:i]:
            tol, steps, rounds = CASES[arm]
            device = Fast(model, rule, meta["noise"], tol=tol, steps=steps, rounds=rounds)
            run(device, y[:8], pilots[:8])
            device.reset()
            bits, times, residual = run(device, y, pilots)
            if not np.array_equal(reference.setdefault(arm, bits), bits):
                raise ArithmeticError("重复计时判决改变")
            summary = summarize(times, 50)
            rows.setdefault(arm, []).append(summary)
            write_json(dest / f"{arm}_{i}.json", dict(times=times, residual=residual,
                       decisions=sha256(np.packbits(bits).tobytes()).hexdigest()))
            print(i, arm, round(summary["mean"], 3), summary["missed"], flush=True)
    # 完成全部判决后再读取标签。
    truth = np.stack([source(front.tx, t, t+1024)[LAYOUT.data] > 0
                      for t in range(HEADER, HEADER+1024*len(y), 1024)])
    errors = {arm: np.sum(bits != truth, axis=1).tolist() for arm, bits in reference.items()}
    write_json(dest / "summary.json", dict(metrics=rows, errors=errors))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/results/eme_fast01")
    main(parser.parse_args().output)
