"""在开发集对照整帧初始化、历史状态、时间基和迭代轮数。"""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_bridge.replay import git_head, manifest, write_json
from eme_compact.receiver import CompactReceiver
from eme_soft.online import Setting
from eme_tail.replay import development


def inputs(protocol):
    paths = manifest(protocol, "eme_frequency", "eme_compact")
    paths["scripts/replay_eme_compact.py"] = sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return paths


def build(rate, noise, options):
    cfg = dict(options)
    strength = cfg.pop("strength")
    cfg.setdefault("rank", 4 if rate == 10 else 2)
    return CompactReceiver(rate, noise, Setting(**cfg), strength=strength)


def replay(frames, m):
    out = []
    for i, (x, y) in enumerate(frames):
        pilot = x[m.layout.pilots]
        start = perf_counter_ns()
        z, d = m.step(y, pilot)
        ms = (perf_counter_ns()-start)*1e-6
        if not np.isfinite(z).all() or d["residual"] > 1.05e-5:
            raise ArithmeticError("均衡或数值求解异常")
        errors = int(np.count_nonzero((z>0) != (x[m.layout.data]>0)))
        out.append(dict(frame=i, errors=errors, ms=ms, hz=d["hz"], q2=d["q2"],
                        residual=d["residual"], iterations=d["iterations"]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    out = parser.parse_args().output
    protocol = ROOT/"docs/protocols/eme_compact_dev01.json"
    plan = json.loads(protocol.read_text(encoding="utf8"))
    codes = inputs(protocol)
    out.mkdir(parents=True)
    write_json(out/"run.json", dict(commit=git_head(), protocol=plan, inputs=codes))
    rows = []
    with (out/"frames.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for session, rate, noise, stream in development(plan):
            frames = list(stream)
            for arm, options in plan["arms"].items():
                model = build(rate, noise, options)
                rec = replay(frames, model)
                ms = [r["ms"] for r in rec]
                for row in rec:
                    f.write(json.dumps(dict(session=session, rate=rate, arm=arm, **row), allow_nan=False)+"\n")
                f.flush()
                rows.append(dict(session=session, rate=rate, arm=arm, errors=sum(r["errors"] for r in rec),
                                 bits=len(rec)*768, median_ms=float(np.median(ms)),
                                 p95_ms=float(np.percentile(ms, 95))))
            print(session, [x["errors"] for x in rows if x["session"] == session], flush=True)
    if inputs(protocol) != codes:
        raise RuntimeError("运行期间输入变化")
    write_json(out/"summary.json", dict(status="completed", results=rows))


if __name__ == "__main__":
    main()
