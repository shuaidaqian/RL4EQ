"""在线工作进程只接收观测、估噪、几何参数与更新导频。"""
from functools import lru_cache

import numpy as np

from eme_geometry.law import Law, width
from eme_high.receiver import create
from eme_predict.receiver import Receiver, lag_table
from eme_moments.experiment import decode
from lunar_eq import Fitted
from measured_eme.blocks import Layout, statistics
from measured_eme.receiver import GRID, HZ


@lru_cache(maxsize=1)
def manual():
    # 解析分布不用任何观测表。两档观测解释在这里相同。
    rows = np.stack([statistics(np.empty(581), "exp")]*2)
    law = Law(50, HZ, rows)
    t = Layout.clusters(4).pilots.reshape(4, -1).mean(1)
    visible = np.flatnonzero(np.min(abs(np.arange(581)[:, None] - np.arange(4)*256), axis=1) <= 55)
    b, c = law.projection(2)
    obs = law.correlation(t[:, None]-t)[..., visible]
    pred = law.correlation(GRID[:, None]-t)[..., visible]
    # 手设模型在元数据中记录离散频率支撑宽度，不做观测几何缩放。
    fitted = Fitted(50, float(np.ptp(HZ)), rows, obs, pred, b, c)
    return fitted, lag_table(law)


def build(span, noise, cfg, *, native=True):
    kw = dict(cfg)
    if kw.pop("hand", False):
        fitted, lag = manual()
        return Receiver(fitted, noise, moments=lag, native=native)
    # 50 档只有一个训练来源，用该来源本身的频率宽度就能关闭缩放。
    if kw.pop("unscaled", False):
        span = width("obs2")
    return create(span, noise, kw, native=native)


def submit(arms, span, noise, frames, pilots):
    if frames.shape != (len(frames), 1024) or pilots.shape != (len(frames), 224):
        raise ValueError("已知导频或观测长度错误")
    out, stats = [], []
    for name, cfg in arms.items():
        model = build(span, noise, cfg)
        z, d = decode(model, frames, pilots)
        if name in ("local", "online", "post") and not np.array_equal(z[0], out[0][0]):
            raise ValueError("同配置首帧判决不一致")
        out.append(z)
        stats.append(d)
    return np.packbits(out, axis=-1), np.stack(stats)
