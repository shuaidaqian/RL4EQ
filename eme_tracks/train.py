"""用单日复探测记录估计归一化的时延与有符号多普勒联合分布。"""
import argparse
from functools import lru_cache
from pathlib import Path

import numpy as np

from eme_bridge.replay import git_head, write_json
from eme_chirp.extract import key
from eme_external.run import verify_git
from eme_geometry.law import Law, learn
from eme_moments.experiment import ROOT, digest, read
from eme_predict.receiver import lag_table
from lunar_eq import Fitted
from lunar_stream import Model
from measured_eme.blocks import Layout
from measured_eme.receiver import GRID, HZ
from .prepare import groups

TRAIN = "eme_tracks_train01"
EXPORT = ROOT / "docs/results" / TRAIN / "spectrum.npz"
REFERENCE = 16.  # 归一化频率坐标的参考全宽，单位 Hz
WINDOW = 800


def periodogram(h, width):
    """8 秒 Hann 窗，50% 重叠。各延迟保留相对频差，仅扣除整段共同的频率质心。"""
    if (h.shape != (2400, 581) or not np.isfinite(h).all() or not np.iscomplexobj(h)
            or not 0 < width < np.inf):
        raise ValueError("输入复轨迹或几何全宽无效")
    w = np.hanning(WINDOW)[:, None]
    a = np.zeros((WINDOW, 581))
    for i in range(0, len(h)-WINDOW+1, WINDOW//2):
        a += abs(np.fft.fft(w*h[i:i+WINDOW], axis=0))**2
    if not 0 < a.sum() < np.inf:
        raise ValueError("实测轨迹能量无效")
    a /= a.sum()
    hz = np.fft.fftfreq(WINDOW, .01)
    p = a.sum(1)
    center = float(hz @ p)
    v = (hz-center)*REFERENCE/width
    outside = float(p[abs(v) > HZ[-1]].sum())
    if outside > 1e-5:
        raise ArithmeticError("参考频格截断能量过高")
    # 相邻两格线性分摊，保存总质量和格内一阶矩。
    grid = np.clip((v-HZ[0])/(HZ[1]-HZ[0]), 0, len(HZ)-1)
    j = np.minimum(grid.astype(int), len(HZ)-2)
    out = np.zeros((len(HZ), a.shape[1]))
    np.add.at(out, j, (1.-(grid-j))[:, None]*a)
    np.add.at(out, j+1, (grid-j)[:, None]*a)
    power = np.vdot(h, h).real
    cross = [np.vdot(h[:, :-k], h[:, k:])/power for k in (1, 2, 3)]
    return out.T, dict(center_hz=center, sigma_hz=float(np.sqrt((hz-center)**2 @ p)),
                       early=float(a[:, :50].sum()), outside=outside, span_hz=width,
                       tap_cross=[[float(c.real), float(c.imag)] for c in cross])


def train(folder, storage):
    meta = read(folder / "summary.json")
    stamps = groups()["training"]
    if meta["failures"] or set(meta["records"]) != set(stamps):
        raise ValueError("只允许完整的预定训练记录")
    params, logs = [], {}
    for stamp in stamps:
        row = meta["records"][stamp]
        path = storage / (key(stamp)+".npy")
        if digest(path) != row["trajectory_sha256"] or row["stamp"] != stamp:
            raise ValueError("训练轨迹来源不匹配")
        table, diag = periodogram(np.load(path, allow_pickle=False), row["geo"]["span_hz"])
        params.append(table)
        logs[stamp] = diag
    mean = np.mean(params, axis=0)
    with (folder / "spectrum.npz").open("xb") as f:
        np.savez_compressed(f, mass=mean, reference=REFERENCE, hz=HZ)
    write_json(folder / "training.json", dict(spectrum=digest(folder / "spectrum.npz"),
               observations=digest(folder / "summary.json"), commit=git_head(), records=logs,
               normalization="逐次归一，再对 11 次观测等权平均", window=WINDOW,
               early=float(mean[:50].sum()), mean_ms=float(mean.sum(1) @ np.arange(581)/50),
               sigma_ref_hz=float(np.sqrt(mean.sum(0) @ HZ**2))))


def law(span, kind="track"):
    if not 0 < span < np.inf:
        raise ValueError("目标几何全宽应为有限正数")
    if kind in ("q1", "q2"):
        source = learn(50, span)
        return Law(50, source.freq, np.stack([source.mass[int(kind[1])-1]]*2))
    if kind not in ("track", "product", "delay"):
        raise ValueError("未知统计方案")
    if digest(EXPORT) != read(EXPORT.with_name("training.json"))["spectrum"]:
        raise ValueError("训练表摘要不匹配")
    with np.load(EXPORT, allow_pickle=False) as model:
        a = model["mass"]
        if model["reference"] != REFERENCE or not np.array_equal(model["hz"], HZ):
            raise ValueError("频率坐标不匹配")
    freq = HZ*(span/REFERENCE)
    if kind == "product":
        a = np.outer(a.sum(1), a.sum(0))
    if kind == "delay":
        freq = HZ
        g = np.exp(-.5*(freq/2.)**2)
        a = np.outer(a.sum(1), g/g.sum())
    # 两个槽共用同一实测统计，以兼容原接口。这时 q2 权重没有物理意义。
    return Law(50, freq, np.stack([a]*2))


@lru_cache(maxsize=16)
def fit(span, kind="track"):
    spec = law(span, kind)
    t = Layout.clusters(4).pilots.reshape(4, -1).mean(1)
    indices = np.arange(581)
    mask = np.min(abs(indices[:, None]-np.arange(4)*256), axis=1) <= 55
    basis, cov = spec.projection(2)

    def pilots(lags):
        return np.stack([x[:, :, mask] for x in spec.correlation(lags)])

    obs = pilots(t[:, None]-t)
    pred = pilots(GRID[:, None]-t)
    return Model(Fitted(50, float(span), spec.mass, obs, pred, basis, cov), lag_table(spec))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="用指定复现目录及其 local 子目录")
    args = parser.parse_args()
    verify_git(["eme_tracks/train.py", "eme_tracks/prepare.py", "docs/protocols/eme_tracks01.json"])
    train(args.output or EXPORT.parent, args.output / "local" if args.output else ROOT / "artifacts" / TRAIN)
