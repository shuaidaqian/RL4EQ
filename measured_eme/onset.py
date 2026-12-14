"""仅从已知捕获段选择对齐时刻，避免将明显前游回波留在因果卷积窗之外。"""
import argparse
import json
from pathlib import Path

import numpy as np

from .block_eval import finish, score
from .blocks import BlockReceiver, Layout
from .observations import DATA, ROOT, digest, files
from .rates import acquisition_noise
from .receiver import N
from .recording import BASE, matched, read_pair, synchronize


def advance(header, received, span):
    """用主峰起始的一段接收波形，查找早到的显著相关。span 为一毫秒的符号数。"""
    if header.shape != (N,) or not 0 < span < N//4 or len(received) != 3*N//4:
        raise ValueError("捕获段形状不符")
    n = len(received)
    ix = np.arange(n)[None, :] + np.arange(span+1)[:, None]
    rho = abs(header[ix] @ received)**2 / max(n*np.vdot(received, received).real, 1e-20)
    threshold = np.log(span/.01)/n
    shift = int(np.flatnonzero(np.r_[True, rho[1:] > threshold])[-1])
    return shift, threshold, rho.tolist()


def aligned(paths, rate, *, remove_sidelobe=False):
    tx, s, k = read_pair(rate, paths)
    hit = synchronize(s, k, tx[:N])
    origin, freq = hit["echo_sample"], hit["cfo_hz"]
    head = matched(s, k, origin, freq, 3*N//4)
    shift, threshold, rho = advance(tx[:N], head, rate)
    if remove_sidelobe:
        from .precursor import projected
        hit["raw_shift"] = shift
        shift, scores = projected(tx[:N],head,rate)
        hit["projected_scores"] = scores
    start = origin-shift*k
    # 保守上界覆盖同步中的粗搜索、细搜索和前游相关检测。
    used = max(round(2.87*BASE)+(N//2+2)*k, origin+(3*N//4+8)*k)
    if used > start+N*k:
        raise ValueError("定时选择超出修正后的已知捕获区间")
    n = len(tx)//N*N
    early = matched(s, k, start, freq, n)
    scale = float(np.sqrt(np.mean(abs(early[:N])**2)))
    length = round(11.6*rate)+1
    count = 512 if rate == 10 else N
    noise = acquisition_noise(tx[:count], early[:count]/scale, length)
    hit.update(shift=shift, threshold=threshold, rho=rho, aligned_sample=start,
               rms=scale, noise=noise, frames=n//N-1)
    data = {"early": early}
    if shift:
        data["peak"] = matched(s, k, origin, freq, n)
    return hit, tx[N:n].reshape(-1,N), {m:(y[N:]/scale).reshape(-1,N) for m,y in data.items()}


def replay(plan, rate, paths):
    hit, x, data = aligned(paths,rate)
    layout = Layout.clusters(4)
    rows = []
    with np.load(DATA/("maps.npz" if rate == 10 else "fast.npz")) as maps:
        for timing, y in data.items():
            for q in plan["weights"]:
                w = maps[f"train_q{q}" if rate == 10 else f"train_{rate}_q{q}"]
                arms = plan["arms"] if timing == "early" else plan["controls"]
                detectors = {(4,m,h):(layout,BlockReceiver(layout,w,m,h,hit["noise"],rate=rate))
                             for m,h in arms if m != "exp" or q==1}
                rows += score(detectors, zip(x,y,strict=True), q, f"{rate}k_{timing}")
                print(rate,timing,q,len(rows),flush=True)
    return hit, rows


def main():
    from concurrent.futures import ProcessPoolExecutor
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protocol = ROOT/"docs/protocols/eme_onset_dev01.json"
    plan = json.loads(protocol.read_text(encoding="utf8"))
    paths = {entry["name"]: path for entry, path in files("zenodo")}
    rows, sync = [], {}
    with ProcessPoolExecutor(3) as pool:
        jobs = {rate:pool.submit(replay,plan,rate,paths) for rate in plan["rates"]}
        for rate, job in jobs.items():
            hit, part = job.result()
            sync[str(rate)] = hit
            rows.extend(part)
    finish(plan, rows, protocol, args.output, sync=sync, fast_sha256=digest(DATA/"fast.npz"))


if __name__ == "__main__":
    main()
