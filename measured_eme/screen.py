"""实测散射权重约束的仿真，当前仅作开发实验。"""
import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy.linalg import lstsq

from evaluation.seed_registry import reserve_seeds
from .observations import DATA, ROOT, digest
from .receiver import A, ARMS, B, GRID, HZ, L, N, RATE, Receiver, design, interpolate


def replay(w, seed, snr, frames):
    """各格内加入连续频移，避免 0.5 Hz 网格导致两秒周期回放。"""
    rng = np.random.default_rng(seed)
    f = HZ + rng.uniform(-.25, .25, w.shape)
    a = (rng.standard_normal(w.shape)+1j*rng.standard_normal(w.shape))*np.sqrt(w/2)
    phases = np.exp((2j*np.pi/RATE)*GRID[:, None, None]*f)
    tail = np.zeros(L-1)
    for _ in range(frames+1):
        x = rng.choice([-1., 1.], N)
        taps = interpolate(np.einsum("tij,ij->ti", phases, a))
        y = np.sum(design(np.r_[tail, x])*taps, axis=1)
        y += (rng.standard_normal(N)+1j*rng.standard_normal(N))*np.sqrt(10**(-snr/10)/2)
        yield x, y
        a *= phases[-1]
        tail = x[-(L-1):]


def session(w, prior, seed, snr, frames):
    rng = replay(w, seed, snr, frames)
    x, y = next(rng)
    # 用全已知捕获帧的前 512 个符号估计噪声，末 224 个建立共同时间基准。
    mat = design(x[:512])
    obs = y[L-1:512]
    fit, _, rank, _ = lstsq(mat, obs)
    noise = max(float(np.sum(abs(obs-mat@fit)**2)/(len(obs)-rank)), 1e-10)
    receivers = {k: Receiver(k, prior, (x[-A:], y[-A:]), noise) for k in ARMS}
    for frame, (tx, rx) in enumerate(rng):
        pilot = tx[:A].copy()
        for name, model in receivers.items():
            t = time.perf_counter()
            z, residual = model.step(rx, pilot)
            elapsed = time.perf_counter()-t
            yield dict(seed=seed, snr=snr, frame=frame, arm=name, noise=noise,
                       errors=int(((z>0) != (tx[B:]>0)).sum()), bits=N-B,
                       ms=elapsed*1000, cg_residual=residual)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("protocol", type=Path)
    args = parser.parse_args()
    plan = json.loads(args.protocol.read_text(encoding="utf8"))
    name = plan["experiment"]
    target = ROOT / "docs/results" / name
    if target.exists():
        raise FileExistsError(target)
    sources = [args.protocol, DATA / "maps.npz", *sorted(Path(__file__).parent.glob("*.py"))]
    hashes = {p.resolve().relative_to(ROOT).as_posix():digest(p) for p in sources}
    seeds = plan["seeds"]
    reserve_seeds(ROOT, experiment=name, seeds=seeds, purpose="development",
                  details=dict(protocol=args.protocol.name, hashes=hashes))
    target.mkdir()
    rows = []
    with np.load(DATA / "maps.npz") as maps, (
            target/"frames.jsonl").open("x", encoding="utf8") as stream:
        for q in (1, 2):
            for i, seed in enumerate(seeds):
                key = f"obs{3+i%2}_q{q}"
                for db in [0, 5, 10, 15]:
                    run = session(maps[key], maps[f"train_q{q}"], seed, db, plan["frames"])
                    for row in run:
                        row.update(q=q, profile=key)
                        rows.append(row)
                        stream.write(json.dumps(row, allow_nan=False)+"\n")
                print(q, seed, flush=True)
    assert len(rows) == 8*len(seeds)*len(ARMS)*plan["frames"]
    summary = []
    for q in (1,2):
        for db in [0,5,10,15]:
            for k in ARMS:
                part = [r for r in rows if r["q"]==q and r["snr"]==db and r["arm"]==k]
                def ber(group):
                    return sum(r["errors"] for r in group)/sum(r["bits"] for r in group)
                summary.append(dict(q=q,snr=db,arm=k,ber=ber(part),
                    per_seed=[ber([r for r in part if r["seed"]==s]) for s in seeds],
                    first=ber([r for r in part if r["frame"]==0]),
                    last_half=ber([r for r in part if r["frame"]>=plan["frames"]//2]),
                    median_ms=float(np.median([r["ms"] for r in part])),
                    max_residual=max(r["cg_residual"] for r in part)))
    out = dict(status="completed", purpose="development", protocol=plan,
               row_count=len(rows), hashes=hashes, summary=summary)
    (target/"summary.json").write_text(json.dumps(out, indent=2)+"\n",encoding="utf8")


if __name__ == "__main__":
    main()
