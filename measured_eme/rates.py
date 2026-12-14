"""用相同物理时延范围和三组原生符号率的实测波形做开发回放。"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import lstsq
from numpy.lib.stride_tricks import sliding_window_view

from .blocks import BlockReceiver, Layout
from .block_eval import score, finish
from .observations import DATA, ROOT, digest, files
from .receiver import N
from .recording import read_pair, synchronize, matched


def acquisition_noise(x, y, length):
    mat = sliding_window_view(x, length)[:, ::-1]
    obs = y[length-1:]
    fit, _, rank, _ = lstsq(mat, obs)
    if rank < length or len(obs) <= rank:
        raise ValueError("捕获帧对估噪的自由度不足")
    return max(float(np.sum(abs(obs-mat@fit)**2)/(len(obs)-rank)), 1e-10)


def stream(paths, rate):
    x, s, k = read_pair(rate, paths)
    hit = synchronize(s, k, x[:N])
    n = len(x)//N*N
    y = matched(s, k, hit["echo_sample"], hit["cfo_hz"], n)
    scale = float(np.sqrt(np.mean(abs(y[:N])**2)))
    y /= scale
    length = round(11.6*rate)+1
    count = 512 if rate == 10 else N
    hit.update(rms=scale, noise=acquisition_noise(x[:count], y[:count], length),
               length=length, frames=n//N-1, unused_symbols=len(x)-n)
    return hit, x[N:n].reshape(-1,N), y[N:].reshape(-1,N)


def detectors(plan, prior, noise, q, rate):
    for c in plan["clusters"]:
        layout = Layout.clusters(c)
        for m in plan["modes"]:
            if m in ("flat","exp") and q != 1:
                continue
            for h in plan["history"]:
                if m == "flat" and h:
                    continue
                yield (c,m,h), (layout, BlockReceiver(layout, prior, m, h, noise, rate=rate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = ROOT/"docs/protocols/eme_rates_dev01.json"
    plan = json.loads(protocol.read_text(encoding="utf8"))
    paths = {entry["name"]: path for entry, path in files("zenodo")}
    sync, rows = {}, []
    for rate in plan["rates"]:
        hit, x, y = stream(paths, rate)
        sync[str(rate)] = hit
        print(rate,hit,flush=True)
        with np.load(DATA/("maps.npz" if rate == 10 else "fast.npz")) as maps:
            for q in plan["weights"]:
                w = maps[f"train_q{q}" if rate == 10 else f"train_{rate}_q{q}"]
                methods = dict(detectors(plan, w, hit["noise"], q, rate))
                rows += score(methods, zip(x, y, strict=True), q, f"{rate}k")
                print(rate,q,len(rows),flush=True)
    finish(plan, rows, protocol, args.output, sync=sync, fast_sha256=digest(DATA/"fast.npz"))


if __name__ == "__main__":
    main()
