"""固定开销的多簇导频平滑与均衡，允许部分已知的卷积行。"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, cho_solve
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg

from .predictive import kernel
from .receiver import A, B, GRID, L, N, design, interpolate


@dataclass(frozen=True)
class Layout:
    starts: tuple

    @classmethod
    def clusters(cls, count):
        if count not in (1, 2, 4, 8):
            raise ValueError("簇数只支持 1、2、4 或 8")
        return cls(tuple(range(0, N, N//count)))

    @property
    def pilots(self):
        return np.concatenate([np.arange(t,t+A//len(self.starts)) for t in self.starts])

    @property
    def data(self):
        mask = np.ones(N, bool)
        for t in self.starts:
            mask[t:t+B//len(self.starts)] = False
        return mask


def statistics(prior, mode):
    if mode == "joint":
        return prior
    if mode == "product":
        return np.outer(prior.sum(1), prior.sum(0))
    if mode == "flat":
        # 取与历史 flat 接收机相同的手设功率和频率分布。
        from .receiver import HZ
        g = np.exp(-.5*(HZ/2)**2)
        return np.tile(g/g.sum()/L, (L,1))
    raise ValueError("未知离线统计")


def partial(values, positions):
    """填入已知符号，零表示未知项，未知区连同上一帧尾不会进入设计矩阵。"""
    if values.shape != (A,) or not np.all(abs(values) == 1):
        raise ValueError("仅允许 224 个已知双极性符号")
    x = np.zeros(N)
    x[positions] = values
    return x, design(np.r_[np.zeros(L-1),x])[positions]


def predict(blocks, noise, obs_cov, pred_cov):
    """分段常数近似。输入块含若干行观测，块间可有时间间隔。"""
    x = np.stack([b[0] for b in blocks])
    y = np.concatenate([b[1] for b in blocks])
    g, n, _ = x.shape
    power = obs_cov[0,0].real
    # E|Σ未知 h_l x_l|² ，仅在未知符号独立、零均值、抽头不相关时二阶匹配。
    missing = np.maximum(0., power.sum() - (abs(x)**2 @ power))
    c = np.empty((g,n,g,n),complex)
    for i in range(g):
        for j in range(i+1):
            v = (x[i]*obs_cov[i,j]) @ x[j].T
            c[i,:,j,:] = v
            if i != j:
                c[j,:,i,:] = v.conj().T
    c = c.reshape(g*n,g*n)
    c.flat[::len(c)+1] += noise + missing.ravel()
    # 仅对预测需要的同抽头项形成二阶统计。
    lower = cholesky(c, lower=True)
    inv = cho_solve((lower, True), np.eye(g*n))
    u = np.einsum("gil,gi->gl", x, (inv@y).reshape(g,n))
    mean = np.einsum("tgl,gl->tl", pred_cov, u)
    inv = inv.reshape(g,n,g,n)
    diag = np.empty((g,g,L),complex)
    for i in range(g):
        for j in range(i+1):
            d = (x[i] * (inv[i,:,j,:] @ x[j])).sum(axis=0)
            diag[i,j], diag[j,i] = d, d.conj()
    reduction = np.einsum("til,ijl,tjl->t",pred_cov,diag,pred_cov.conj()).real
    error = power.sum()-reduction
    if error.min() < -1e-7:
        raise ArithmeticError("负预测误差")
    return mean, error.clip(min=0)


def equalize(rx, known, taps, variance):
    """不把估计用的观测再次用于检测，保留未知验收符号，未知帧尾按方差处理。"""
    valid = known == 0
    rows = np.flatnonzero(valid)
    ids = rows[:,None]-np.arange(L)
    h = taps[rows]
    tail = ids < 0
    ix = ids.clip(min=0)
    target = rx[rows] - np.sum(h*np.where(tail,0.,known[ix]),axis=1)
    v = variance[rows] + np.sum(abs(h)**2*tail, axis=1)
    mask = (~tail) & valid[ix]
    mat = csr_matrix((h[mask], (valid.cumsum()-1)[ix[mask]],
                      np.r_[0,mask.sum(1).cumsum()]), shape=(len(rows),len(rows)))
    adj = mat.conj().T
    def op(a):
        return (adj @ ((mat@a)/v)).real + .5*a
    rhs = (adj @ (target/v)).real
    est, info = cg(LinearOperator(mat.shape, matvec=op, dtype=float), rhs,
                   maxiter=48, rtol=1e-5)
    if info < 0 or not np.isfinite(est).all():
        raise ArithmeticError("块均衡失败")
    out = np.zeros(N)
    out[rows] = est
    return out, float(np.linalg.norm(op(est)-rhs)/max(1e-12,np.linalg.norm(rhs)))


class BlockReceiver:
    def __init__(self, layout, prior, mode, history, noise):
        self.positions = layout.pilots
        if len(self.positions) != A or not 0 < noise < np.inf:
            raise ValueError("噪声或导频配置无效")
        self.history, self.noise = history, noise
        self.previous = []
        self.kernels = {}
        # 同一簇最长 56 符号，前缀也切为 4 段。
        self.groups = max(4, len(layout.starts))
        centers = self.positions.reshape(self.groups,-1).mean(axis=1)
        w = statistics(prior, mode)
        for two in (False, True):
            t = np.r_[centers-N, centers] if two else centers
            self.kernels[two] = (kernel(w,1.,0., t[:,None]-t),
                                 kernel(w,1.,0., GRID[:,None]-t))

    def step(self, rx, pilot):
        if rx.shape != (N,):
            raise ValueError("仅允许当前一帧波形")
        known, x = partial(pilot,self.positions)
        obs = list(zip(np.split(x,self.groups), np.split(rx[self.positions],self.groups)))
        mean, err = predict(self.previous+obs, self.noise, *self.kernels[bool(self.previous)])
        if self.history:
            self.previous = obs
        return equalize(rx, known, interpolate(mean), self.noise+np.interp(np.arange(N),GRID,err))
