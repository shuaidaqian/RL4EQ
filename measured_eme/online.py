"""实测先验与导频联合接收机。同步和捕获完成后每次处理一整帧。"""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from .blocks import Layout
from .calibrate import CalibratedReceiver
from .observations import DATA, digest, files
from .onset import aligned
from .receiver import A, N


class OnlineReceiver:
    """每个录音或独立会话新建一次。样本功率单位与捕获段的估噪一致。"""

    def __init__(self, rate, noise):
        if rate not in (10,20,40):
            raise ValueError("可用符号率为 10、20、40 ksymbol/s")
        self.layout = Layout.clusters(4)
        with np.load(DATA/("maps.npz" if rate==10 else "fast.npz")) as maps:
            priors = [maps[f"train_q{q}" if rate==10 else f"train_{rate}_q{q}"] for q in (1,2)]
        self.model = CalibratedReceiver(self.layout,priors,"joint",noise,rate)

    def step(self, rx, pilot):
        """输入同步归一化复波形和按时间排列的已知双极性符号，返回数据软值及诊断。"""
        rx, pilot = np.asarray(rx), np.asarray(pilot)
        if rx.shape != (N,) or not np.isfinite(rx).all():
            raise ValueError("只允许当前帧的 1024 个有限接收值")
        if pilot.shape != (A,) or not np.isin(pilot,(-1,1)).all():
            raise ValueError("只允许 224 个已知 BPSK 符号")
        evidence = self.model.evidence(rx,pilot)
        z,res = self.model.decode(rx,evidence,hazard=.02)
        return z[self.layout.data],dict(residual=res,**self.model.diagnostic())


def replay(rate,paths):
    hit,x,y = aligned(paths,rate,remove_sidelobe=True)
    receiver = OnlineReceiver(rate,hit["noise"])
    pilots, data = receiver.layout.pilots, receiver.layout.data
    frames = []
    for i,rx in enumerate(y["early"]):
        pilot = x[i,pilots]
        t = time.perf_counter()
        z,diag = receiver.step(rx,pilot)
        ms = 1000*(time.perf_counter()-t)
        # 未知数据符号仅在解码后用于评分，判决结果不参与下一帧更新。
        errors = np.count_nonzero((z>0)!=(x[i,data]>0))
        frames.append(dict(frame=i,errors=int(errors),bits=len(z),ms=ms,**diag))
    times = np.array([row["ms"] for row in frames])
    errors = sum(row["errors"] for row in frames)
    bits = sum(row["bits"] for row in frames)
    return dict(rate=rate,sync=hit,errors=errors,bits=bits,ber=errors/bits,ms_budget=N/rate,
                median_ms=float(np.median(times)),p95_ms=float(np.percentile(times,95)),
                max_ms=float(times.max()),over_budget=int((times>N/rate).sum()),frames=frames)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--rates",nargs="+",choices=(10,20,40),type=int,default=[10,20,40])
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    paths = {entry["name"]:p for entry,p in files("zenodo")}
    result = []
    for rate in args.rates:
        row = replay(rate,paths)
        print(rate, row["errors"], row["bits"], row["p95_ms"],flush=True)
        result.append(row)
    sources = [DATA/"sources.json",DATA/"maps.npz",DATA/"fast.npz",
               *sorted(Path(__file__).parent.glob("*.py"))]
    out = dict(purpose="development",status="completed",sources={p.name:digest(p) for p in sources},
               source="10.5281/zenodo.5918529",results=result)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open("x",encoding="utf8") as f:
        json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
