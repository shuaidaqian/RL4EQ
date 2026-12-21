"""按数据归属隔离接收与误差分析。在训练日统计端点均值、方差和迭代软值的偏差。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from eme_chirp.replay import HOP, OFFSETS, WEIGHTS
from eme_tracks.develop import receiver
from .inputs import (PLAN, FOLDER, STORE, LAYOUT, ROOT, assignment, digest, git_head,
                     read, verify_git, waveform, write_json)

BINS = [0, 8, 25, 50, 100, 200, 350, 500, 581]
ARMS = ("track", "hand")


class Probe:
    """旁路记录原生检测器接到的系数，不改动求解和在线递推。"""

    def __init__(self, inner, end):
        self.inner = inner
        self.end = end
        self.channel = []
        self.soft = []

    def __getattr__(self, key):
        return getattr(self.inner, key)

    def detect(self, basis, h, y, inv, known):
        z, diagnostics = self.inner.detect(basis, h, y, inv, known)
        self.channel.append(h @ self.end)
        self.soft.append(z[LAYOUT.data])
        return z, diagnostics


def observe(kind, span, noise, y, pilots):
    device = receiver(kind, span, noise)
    view = Probe(device.kernel, device.refiner.end)
    device.kernel = view
    n = len(y)
    first = np.empty((n, 581), complex)
    final = np.empty_like(first)
    variance = np.empty((n, 581))
    reference = np.empty_like(variance)
    gap = 0.
    for i, (rx, pilot) in enumerate(zip(y, pilots, strict=True)):
        view.channel.clear()
        soft, info = device.step(rx, pilot)
        if (info["residual"] > 1.05e-5 or not np.array_equal(soft, view.soft[-1])
                or len(view.channel) != 4):
            raise ArithmeticError("诊断路径不一致或求解失败")
        phase = np.exp(2j*np.pi*info["hz"]*1024/50000.)
        edge = device.refiner.edge
        first[i] = phase*view.channel[0]
        final[i], variance[i], reference[i] = edge.mean, edge.variance, edge.reference
        gap = max(gap, float(np.max(abs(phase*view.channel[-1]-edge.mean))))
    z = np.array(view.soft).reshape(n, 4, 768)
    if gap > 1e-10 or not np.isfinite(z).all():
        raise ArithmeticError("端点相位或软值异常")
    return first, final, variance, reference, z


def targets(h, plan):
    """回放生成器中时刻 n=N 的同一归一化复轨迹，包含前置捕获的偏移。"""
    times = plan["first"]+(np.arange(1, plan["frames"]+1)+plan["acquisition"])*1024
    knot, sub = divmod(times, HOP)
    if min(knot)+OFFSETS[0] < 0 or max(knot)+OFFSETS[-1] >= len(h):
        raise ValueError("端点超出可用轨迹")
    scale = np.sqrt(np.mean(np.sum(abs(h)**2, axis=1)))
    out = np.zeros((len(times), 581), complex)
    for off, w in zip(OFFSETS, WEIGHTS, strict=True):
        out += w[sub, None]*h[knot+off]
    return out/scale


def summarize(result, truth, tx):
    first, final, variance, reference, z = result
    prev = np.vstack((np.zeros_like(final[:1]), final[:-1]))
    # 排除首八帧的启动过渡。统计按延迟段聚合的充分量，可审计线性校正的留段误差。
    stable = slice(8, None)
    m = np.stack([prev, first, final, truth], axis=-1)[stable]
    grams, power = [], []
    for i, j in zip(BINS[:-1], BINS[1:], strict=True):
        v = m[:, i:j].reshape(-1, 4)
        grams.append((v.conj().T @ v)/len(m))
        power.append([a[stable, i:j].sum()/len(m) for a in (variance, reference)])
    x = tx[:, LAYOUT.data][:, None, :]
    offset = z-x
    data = dict(gram=np.array(grams), power=np.array(power), mse=np.mean(offset**2, axis=(0, 2)),
                xz=np.mean(z*x, axis=(0, 2)), zz=np.mean(z*z, axis=(0, 2)),
                errors=np.sum((z > 0) != (x > 0), axis=(0, 2)))
    if not all(np.isfinite(a).all() for a in data.values()):
        raise ValueError("训练统计含非有限值")
    return data


def main(folder):
    inputs = [Path(__file__).resolve(), PLAN, FOLDER / "summary.json", ROOT / "eme_confidence/inputs.py",
              ROOT / "eme_tracks/train.py", ROOT / "eme_tracks/develop.py"]
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in inputs}
    verify_git(list(hashes))
    plan, audit = read(PLAN), read(FOLDER / "summary.json")
    folder.mkdir(parents=True)
    write_json(folder / "run.json", dict(arms=ARMS, commit=git_head(), bin_edges=BINS, inputs=hashes,
               snrs=plan["snrs"], columns=["previous", "pilot", "last", "target"], omit=8))
    records = {}
    with ProcessPoolExecutor(1) as pool:
        for stamp, seed, span, path in assignment():
            ref = audit[stamp]
            if ref["seed"] != seed or ref["source"] != digest(path):
                raise ValueError("波形与轨迹不对应")
            target = targets(np.load(path, allow_pickle=False), plan)
            rows, noise = [], []
            for db, rx, pilots, estimate, x in waveform(STORE / f"{seed}.npz", ref):
                noise.append(estimate)
                for arm in ARMS:
                    result = pool.submit(observe, arm, span, estimate, rx, pilots).result()
                    row = summarize(result, target, x)
                    rows.append(row)
                    print(stamp, db, arm, row["errors"], flush=True)
                    del result
            arrays = {k: np.stack([r[k] for r in rows]).reshape(len(noise), len(ARMS), *rows[0][k].shape)
                      for k in rows[0]}
            dest = folder / f"{seed}.npz"
            with dest.open("xb") as f:
                np.savez_compressed(f, **arrays)
            records[stamp] = dict(seed=seed, noise=noise, sha256=digest(dest))
    if any(digest(ROOT / k) != v for k, v in hashes.items()):
        raise ValueError("训练测量期间输入变化")
    write_json(folder / "summary.json", records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "docs/results/eme_confidence_diag01")
    main(parser.parse_args().output)
