"""按固定接收预算回放实测 10 ksymbol/s 记录，不生成随机标签。"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from .observations import DATA, ROOT, digest
from .predictive import MODES, Predictor
from .receiver import A, B, N, Receiver
from .recording import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    protocol = ROOT/"docs/protocols/eme_zenodo_dev01.json"
    plan = json.loads(protocol.read_text(encoding="utf8"))
    if args.output.exists():
        raise FileExistsError(args.output)
    sync, acq, noise, wave, ref = prepare()
    results, rows = [], []
    with np.load(DATA/"maps.npz") as maps:
        for q in plan["weights"]:
            prior = maps[f"train_q{q}"]
            for mode in plan["arms"]:
                model = (Predictor if mode in MODES else Receiver)(mode, prior, acq, noise)
                decisions, trace = [], []
                for index, frame in enumerate(wave):
                    pilot = ref[index, :A].copy()
                    start = time.perf_counter()
                    z, residual = model.step(frame.copy(), pilot)
                    ms = (time.perf_counter()-start)*1000
                    decisions.append(z > 0)
                    item = dict(q=q, mode=mode, frame=index, ms=ms, residual=residual)
                    if mode.startswith("bank"):
                        item["weights"] = model.weights.tolist()
                    trace.append(item)
                # 整段结束后才接触数据区真值，评分无反馈路径。
                errors = np.count_nonzero(np.stack(decisions) != (ref[:, B:] > 0), axis=1)
                for item, e in zip(trace, errors, strict=True):
                    rows.append(dict(item, errors=int(e), bits=N-B))
                half = len(errors)//2
                results.append(dict(q=q, mode=mode, errors=int(errors.sum()),
                                    bits=len(errors)*(N-B), ber=float(errors.mean()/(N-B)),
                                    early=float(errors[:half].mean()/(N-B)),
                                    late=float(errors[half:].mean()/(N-B)),
                                    median_ms=float(np.median([r["ms"] for r in trace]))))
                print(q, mode, results[-1]["errors"], flush=True)
    inputs = [protocol, DATA/"maps.npz", DATA/"sources.json", *sorted(Path(__file__).parent.glob("*.py"))]
    out = dict(status="completed", purpose="development", protocol=plan,
               hashes={x.relative_to(ROOT).as_posix():digest(x) for x in inputs},
               sync=sync, results=results, rows=rows)
    args.output.mkdir(parents=True)
    (args.output/"result.json").write_text(json.dumps(out, ensure_ascii=False,
                                                     indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
