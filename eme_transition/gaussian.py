"""按接收机频率坐标构造相邻帧联合矩。所有时间均按符号间隔计。"""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from eme_tracks.train import law
from eme_validation.receiver import training
from measured_eme.receiver import GRID, HZ, N


def adjoint(x):
    return x.conj().swapaxes(-2, -1)


def sym(x):
    return .5*(x+adjoint(x))


@dataclass(frozen=True)
class Message:
    mean: np.ndarray
    variance: np.ndarray
    base: np.ndarray
    hz: float


def solve2(a, b):
    """两维时间系数的小矩阵批量求解，调用者负责对退化方向加微小对角量。"""
    inv = np.empty_like(a)
    inv[..., 0, 0] = a[..., 1, 1]
    inv[..., 1, 1] = a[..., 0, 0]
    inv[..., 0, 1] = -a[..., 0, 1]
    inv[..., 1, 0] = -a[..., 1, 0]
    det = a[..., 0, 0]*a[..., 1, 1]-a[..., 1, 0]*a[..., 0, 1]
    if np.any(abs(det) == 0):
        raise ArithmeticError("两维信息矩阵退化")
    return (inv @ b)/det[..., None, None]


def conditional(current, previous, cross, state, discount):
    """对旧后验与旧边缘之比作幂折扣，再用本帧频率坐标下的联合高斯积分。"""
    if not 0 <= discount <= 1:
        raise ValueError("历史折扣越界")
    if discount == 0 or state is None:
        return np.zeros(current.shape[:-1], complex), current
    # V 为旧后验，P 为当时边缘。左乘 V 后无需显式求 V 的逆。
    base = sym(state.base)
    var = sym(state.variance)
    ridge = np.maximum(base.trace(axis1=1, axis2=2).real, 1.e-12)*1.e-10
    tiny = ridge[:, None, None]*np.eye(2)
    var = var+tiny
    delta = adjoint(solve2(base+tiny, base-sym(state.variance)))
    a = var+discount*(delta @ previous)
    gain = discount*adjoint(solve2(adjoint(a), adjoint(cross)))
    mean = (gain @ state.mean[..., None])[..., 0]
    cov = sym(current-gain @ delta @ adjoint(cross))
    if not (np.isfinite(mean).all() and np.isfinite(cov).all()):
        raise ArithmeticError("时域预测含非有限值")
    return mean, cov


@lru_cache(maxsize=32)
def moments(kind, span):
    """导出单个时延模型的 [-N,2N] 时滞表，两个兼容槽须完全相同。"""
    model = training(kind, span)
    rows = model.fitted.prior
    if not np.array_equal(rows[0], rows[1]) or model.fitted.rate != 50:
        raise ValueError("此版本只支持单一 50 千符号每秒先验")
    freq = HZ if kind == "hand" else law(span, kind).freq
    lag = np.arange(-N, 2*N+1, GRID[1]-GRID[0])
    table = np.ascontiguousarray(rows[0] @ np.exp((2j*np.pi/50000)*freq[:, None]*lag))
    if not np.allclose(table[:, :33], model.moments[0], rtol=1.e-10, atol=1.e-14):
        raise ValueError("相邻帧表与单帧短时滞不一致")
    return table


class Joint:
    """过去帧基向量按两次解调频率差旋转，当前帧仍用原基。"""

    def __init__(self, basis, table, freq):
        self.u = np.ascontiguousarray(np.vstack((basis[::64], 2*basis[-1]-basis[-2])))
        if self.u.shape != (17, 2) or table.shape != (581, 49):
            raise ValueError("时间基或相邻帧相关表形状错误")
        self.table = table
        self.dt = 2j*np.pi*np.arange(-N, 2*N+1, 64)/50000.
        self.rotation = np.exp(freq[:, None]*self.dt)
        self.mask = (GRID[:, None]-GRID == np.arange(-N, N+1, 64)[:, None, None]).astype(complex)

    def project(self, left, right):
        return (adjoint(left) @ (self.mask @ right)).reshape(33, 4)

    def pair(self, weight, hz, old_hz):
        # 频率不确定性与时延条件谱相乘，公共相位以当前帧起点为零。
        phi = (weight.sum(0) @ self.rotation)*np.exp(-hz*self.dt)
        v = self.u*np.exp((2j*np.pi/50000)*(old_hz*GRID-hz*(GRID-N)))[:, None]
        pred = phi[:33, None]*self.project(v, v)
        link = phi[16:, None]*self.project(self.u, v)
        previous = (self.table[:, :33] @ pred).reshape(-1, 2, 2)
        cross = (self.table[:, 16:] @ link).reshape(-1, 2, 2)
        return sym(previous), cross
