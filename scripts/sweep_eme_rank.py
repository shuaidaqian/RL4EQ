"""在原开发集全因子对照时间基、迭代次数与端点信息权重。"""
import argparse
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_bridge.replay import git_head, manifest, write_json
from eme_frequency.grid import GridReceiver
from eme_soft.online import Setting
from eme_tail.replay import development


def inputs(protocol):
    paths = manifest(protocol, "eme_frequency")
    paths["scripts/sweep_eme_rank.py"] = sha256(Path(__file__).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    protocol = ROOT/"docs/protocols/eme_rank_dev01.json"
    plan = json.loads(protocol.read_text(encoding="utf8"))
    codes = inputs(protocol)
    output.mkdir(parents=True)
    write_json(output/"run.json", dict(commit=git_head(), protocol=plan, inputs=codes))
    rows = []
    for session, rate, noise, stream in development(plan):
        frames = list(stream)
        records = []
        for rank, steps, strength in product(plan["ranks"], plan["steps"], plan["strengths"]):
            setting = Setting(rank=rank, steps=steps)
            model = GridReceiver(rate, noise, setting, factor=rate//10, strength=strength)
            errors, ms, residual = [], [], []
            for x, y in frames:
                pilot = x[model.layout.pilots]
                start = perf_counter_ns()
                z, d = model.step(y, pilot)
                ms.append((perf_counter_ns()-start)*1e-6)
                if not np.isfinite(z).all():
                    raise ArithmeticError("均衡输出无效")
                errors.append(int(np.count_nonzero((z>0)!=(x[model.layout.data]>0))))
                residual.append(d["residual"])
            if max(residual)>1.05e-5:
                raise ArithmeticError("数值检查失败")
            result = dict(session=session, rate=rate, rank=rank, steps=steps, strength=strength,
                          errors=sum(errors), bits=len(errors)*768, median_ms=float(np.median(ms)),
                          p95_ms=float(np.percentile(ms, 95)), max_residual=max(residual))
            rows.append(result)
            records.append(dict(**result, per_frame=errors, ms=ms))
        write_json(output/f"{session}.json", records)
        print(session, len(rows), flush=True)
    if inputs(protocol)!=codes:
        raise RuntimeError("运行期间输入变化")
    write_json(output/"summary.json", dict(status="completed", results=rows))


if __name__=="__main__":
    main()
