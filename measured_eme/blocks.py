"""固定开销的多簇导频平滑与均衡，允许部分已知的卷积行。"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import cholesky, cho_solve, solve_triangular
from scipy.special import expit
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg

from .predictive import kernel
from .receiver import A, B, GRID, HZ, L, N, interpolate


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
    if mode in ("flat", "exp"):
        length = len(prior)
        # 取与历史 flat 接收机相同的手设功率和频率分布。
        g = np.exp(-.5*(HZ/2)**2)
        # 手工指数先验的时延常数取 1 ms，和均匀对照共用频谱。
        p = np.ones(length) if mode == "flat" else np.exp(-np.linspace(0., 11.6, length))
        return np.outer(p/p.sum(), g/g.sum())
    raise ValueError("未知离线统计")


def partial(values, positions, length=L):
    """填入已知符号，零表示未知项，未知区连同上一帧尾不会进入设计矩阵。"""
    if values.shape != (A,) or not np.all(abs(values) == 1):
        raise ValueError("仅允许 224 个已知双极性符号")
    x = np.zeros(N)
    x[positions] = values
    ids = positions[:, None]-np.arange(length)
    return x, np.where(ids < 0, 0., x[ids.clip(min=0)])


def predict(blocks, noise, obs_cov, pred_cov, *, per_tap=False, score_rows=0, rotations=None):
    """分段常数近似。输入块含若干行观测，块间可有时间间隔。"""
    x = np.stack([b[0] for b in blocks])
    y = np.concatenate([b[1] for b in blocks])
    g, n, length = x.shape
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
    if rotations is None:
        u = np.einsum("gil,gi->gl", x, (inv@y).reshape(g,n))
        mean = np.einsum("tgl,gl->tl", pred_cov, u)
    else:
        # 公共频移只改变观测相位。同一协方差分解可供整列候选复用。
        if rotations.ndim != 2 or rotations.shape[0] != len(y) or not score_rows:
            raise ValueError("频移假设与观测不匹配")
        y = y[:,None]*rotations
        u = np.einsum("gil,gif->glf", x, (inv@y).reshape(g,n,-1))
        mean = np.einsum("tgl,glf->tlf", pred_cov, u)
    inv = inv.reshape(g,n,g,n)
    diag = np.empty((g,g,length),complex)
    for i in range(g):
        for j in range(i+1):
            d = (x[i] * (inv[i,:,j,:] @ x[j])).sum(axis=0)
            diag[i,j], diag[j,i] = d, d.conj()
    reduction = np.einsum("til,ijl,tjl->tl",pred_cov,diag,pred_cov.conj()).real
    error = power-reduction
    if error.min() < -1e-7:
        raise ArithmeticError("负预测误差")
    error = error.clip(min=0)
    var = error if per_tap else error.sum(1)
    if score_rows:
        if score_rows > len(y) or score_rows < 1:
            raise ValueError("用于创新评分的行数无效")
        # 下三角白化后的末若干行给出以较早观测为条件的对数似然，略去常数项。
        white = solve_triangular(lower, y, lower=True)[-score_rows:]
        logdet = 2*np.log(lower.diagonal().real[-score_rows:]).sum()
        if rotations is not None:
            return mean, var, -np.sum(abs(white)**2, axis=0)-logdet
        return mean, var, float(-np.vdot(white, white).real-logdet)
    return mean, var


def mixture(current, history):
    m0, e0, s0 = current
    m1, e1, s1 = history
    weight = float(expit(np.log(9.)+s1-s0))
    mean = (1-weight)*m0 + weight*m1
    var = (1-weight)*e0 + weight*e1 + weight*(1-weight)*np.sum(abs(m0-m1)**2, axis=1)
    return mean, var, weight


def equalize(rx, known, taps, variance):
    """不把估计用的观测再次用于检测，保留未知验收符号，未知帧尾按方差处理。"""
    valid = known == 0
    rows = np.flatnonzero(valid)
    ids = rows[:,None]-np.arange(taps.shape[1])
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
    def __init__(self, layout, prior, mode, history, noise, *, rate=10):
        self.length = round(11.6*rate)+1
        if (rate not in (10, 20, 40) or prior.shape != (self.length, len(HZ))
                or not np.isfinite(prior).all() or prior.min() < 0 or not np.isclose(prior.sum(), 1.)):
            raise ValueError("先验与符号率不符")
        if history not in (True, False, "power", "gate"):
            raise ValueError("未知跨帧模式")
        self.positions = layout.pilots
        if len(self.positions) != A or not 0 < noise < np.inf:
            raise ValueError("噪声或导频配置无效")
        self.history, self.noise = history, noise
        self.previous = []
        self.weight = None
        self.kernels = {}
        # 同一簇最长 56 符号，前缀也切为 4 段。
        self.groups = max(4, len(layout.starts))
        centers = self.positions.reshape(self.groups,-1).mean(axis=1)
        w = statistics(prior, mode)
        self.anchor = w.sum(axis=1)
        self.power = self.anchor.copy()
        for two in (False, True):
            t = np.r_[centers-N, centers] if two else centers
            self.kernels[two] = (kernel(w,10/rate,0., t[:,None]-t),
                                 kernel(w,10/rate,0., GRID[:,None]-t))

    def step(self, rx, pilot):
        if rx.shape != (N,):
            raise ValueError("仅允许当前一帧波形")
        known, x = partial(pilot,self.positions,self.length)
        obs = list(zip(np.split(x,self.groups), np.split(rx[self.positions],self.groups)))
        cov, pred = self.kernels[bool(self.previous)]
        if self.history == "power":
            # 只跨帧传递慢变的抽头二阶矩。当前导频完成推断后才更新下帧先验。
            ratio = np.divide(self.power, self.anchor, where=self.anchor>0,
                              out=np.zeros_like(self.anchor))
            mean, var = predict(obs, self.noise, cov*ratio, pred*ratio, per_tap=True)
            err = var.sum(1)
            # 去掉右端点，避免相邻帧共用时间节点。
            moment = (abs(mean[:-1])**2+var[:-1]).mean(0)
            self.power = .05*self.anchor + .95*(.5*self.power + .5*moment)
        elif self.history == "gate" and self.previous:
            current = predict(obs, self.noise, *self.kernels[False], score_rows=A)
            history = predict(self.previous+obs, self.noise, cov, pred, score_rows=A)
            mean, err, self.weight = mixture(current, history)
            self.previous = obs
        else:
            mean, err = predict(self.previous+obs, self.noise, cov, pred)
            if self.history:
                self.previous = obs
        return equalize(rx, known, interpolate(mean), self.noise+np.interp(np.arange(N),GRID,err))
