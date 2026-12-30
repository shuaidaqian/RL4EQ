"""用独立捕获头估计时延功率。分类器、接收机和真值均不参与特征构造。"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.ndimage import uniform_filter1d
from scipy.special import softmax

from eme_projection.prior import CELL
from .common import check


def prefix(tx, y):
    """只接受 2,560 个已知符号，利用完全已知的 1,980 行做复最小二乘。"""
    x = np.asarray(tx, dtype=float)
    y = np.asarray(y)
    check(x.shape == (2560,) and np.isin(x, [-1, 1]).all(), "捕获序列不合法")
    check(y.ndim == 2 and y.shape[1] == len(x) and np.isfinite(y).all(), "捕获样本不合法")
    design = np.ascontiguousarray(np.lib.stride_tricks.sliding_window_view(x, 581)[:, ::-1])
    gram = design.T @ design
    fit = cho_solve(cho_factor(gram), design.T @ y[:, 580:].T)
    residual = y[:, 580:].T - design @ fit
    var = np.maximum(1.e-12, (np.abs(residual)**2).sum(0) / (len(design)-581))
    return features(np.abs(fit.T)**2, var)


def features(power, noise):
    # 各格刻度和局部对比。输入不含时段、文件名、真实噪声或信道实现。
    p = np.stack([np.bincount(CELL, weights=v)[:100] for v in power])
    size = np.bincount(CELL)[:100].astype(float)
    e = p / size
    width = np.maximum(1.e-12, noise[:, None] / (1980-581))
    index = np.arange(100.)
    local = np.log(np.maximum(e, 1.e-12))
    wide = np.log(np.maximum(uniform_filter1d(e, 9, axis=-1, mode="nearest"), 1.e-12))
    narrow = np.log(np.maximum(uniform_filter1d(e, 3, axis=-1, mode="nearest"), 1.e-12))
    first = np.log(np.maximum(p[:, :4].sum(1, keepdims=True), 1.e-12))
    z = np.stack(np.broadcast_arrays(
        np.log1p(index) / 2 - 1, index / 50 - 1, np.exp(-index/4), (index == 0)*1.,
        (local + 8)/3, (narrow + 8)/3, (wide + 8)/3, local - wide,
        (local - np.log(width))/3, (wide - np.log(width))/3, (np.log(width)+9)/2,
        (first + 1), np.log(p.sum(1, keepdims=True).clip(1.e-12))), axis=-1)
    check(np.isfinite(z).all(), "特征非有限")
    return z.clip(-6., 6.)


def predict(x, weights, reference):
    """部署只做固定权重前向计算，三次初始化在概率空间等权混合。"""
    check(x.shape[-2:] == (100, 13) and np.isfinite(x).all(), "特征维数有误")
    z = np.broadcast_to(x, (weights["w0"].shape[0],) + x.shape)
    for i in range(len(weights)//2):
        z = np.einsum("s...i,sji->s...j", z, weights[f"w{i}"])
        z = z + weights[f"b{i}"].reshape((len(z),)+(1,)*(z.ndim-2)+(-1,))
        if i < len(weights)//2-1:
            z = z / (1 + np.exp(-np.clip(z, -80, 80)))
    q = softmax(z[..., 0] + np.log(reference), axis=-1).mean(0)
    check(np.isfinite(q).all() and np.min(q) > 0, "非正网络输出")
    return q
