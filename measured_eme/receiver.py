"""已完成公共同步的单载波块接收机。只接收已知导频、接收波形和离线统计。"""
import numpy as np
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, cg
from numpy.lib.stride_tricks import sliding_window_view

L, N, A, B = 117, 1024, 224, 256
RATE = 10_000
HZ = np.arange(-32, 33) / 2
GRID = np.arange(0, N + 1, 64)
REF = (L - 1 + A - 1) / 2
ARMS = ("fixed", "flat_reset", "flat_history", "product_history",
        "joint_reset", "joint_history")


def law(w, arm):
    """固定参考先验、相同边缘分布的乘积先验或分时延频谱。"""
    if arm not in ARMS:
        raise ValueError(arm)
    if arm.startswith("flat"):
        # 对照采用固定的 2 Hz 标准差高斯谱，时延均匀。
        g = np.exp(-0.5 * (HZ / 2)**2)
        w = np.tile(g / g.sum() / L, (L, 1))
    if arm.startswith("product"):
        w = np.outer(w.sum(1), w.sum(0))
    p = np.maximum(w.sum(1), 1e-12)
    conditional = w / p[:, None]
    def corr(samples):
        phase = np.exp(2j * np.pi * np.asarray(samples)[..., None] * HZ / RATE)
        return phase @ conditional.T
    return p, corr


def design(symbols):
    return sliding_window_view(symbols, L)[:, ::-1].copy()


def update(m, cov, x, y, noise):
    """正噪声下用创新协方差求解，允许导频观测少于抽头数。"""
    c = cov @ x.conj().T
    v = x @ c + noise * np.eye(len(y))
    gain = cho_solve(cho_factor(v), c.conj().T).conj().T
    out = cov - gain @ c.conj().T
    return m + gain @ (y - x @ m), (out + out.conj().T) * .5


def evolve(m, cov, p, r):
    return m*r, r[:, None] * cov * r.conj()[None, :] + np.diag(p * np.maximum(1-abs(r)**2, 0))


def interpolate(values):
    # 每 64 符号一个节点，复数分量分别线性内插。
    idx, a = np.divmod(np.arange(N), 64)
    return values[idx] + (values[idx+1] - values[idx]) * (a / 64)[:, None]


def detect(rx, pilot, taps, noise, error):
    """整帧内非因果、跨帧因果。已知导频移项，保留 32 个未知验收符号为干扰变量。"""
    rows = np.arange(A, N)
    cols = rows[:, None] - np.arange(L)
    known = np.r_[pilot, np.zeros(N-A)]
    y = rx[A:] - np.sum(taps[A:] * known[cols], axis=1)
    valid = cols >= A
    indptr = np.r_[0, np.cumsum(valid.sum(axis=1))]
    mat = csr_matrix((taps[A:][valid], cols[valid]-A, indptr), shape=(N-A, N-A))
    # 实 BPSK 正规方程，后验抽头误差迹用作独立等效噪声近似。
    var = noise + error[A:]
    adj = mat.conj().T
    def product(x):
        return (adj @ ((mat @ x) / var)).real + .5*x
    rhs = (adj @ (y / var)).real
    out, info = cg(LinearOperator(mat.shape, matvec=product, dtype=float),
                   rhs, maxiter=32, rtol=1e-5)
    if info < 0 or not np.isfinite(out).all():
        raise ArithmeticError("均衡求解失败")
    return out[B-A:], float(np.linalg.norm(product(out)-rhs) / max(np.linalg.norm(rhs), 1e-12))


class Receiver:
    def __init__(self, arm, prior, acquisition, noise):
        self.arm = arm
        self.power, corr = law(prior, arm)
        self.frame_r = corr(N)
        self.corr = corr
        self.seen = 0
        self.within = corr(GRID - REF)
        self.initial = update(np.zeros(L, complex), np.diag(self.power),
                              design(acquisition[0]), acquisition[1][L-1:A], noise)
        self.state = self.initial
        self.noise = noise

    def step(self, rx, pilot):
        if rx.shape != (N,) or pilot.shape != (A,):
            raise ValueError("需要一帧接收信号和 224 个已知符号")
        p = self.power
        if self.arm == "fixed":
            m, cov = self.initial
            r = np.ones_like(self.within)
        else:
            if self.arm.endswith("_reset"):
                m, cov = evolve(*self.initial, p, self.corr(A+self.seen*N))
            else:
                r_step = self.frame_r if self.seen else self.corr(A)
                m, cov = evolve(*self.state, p, r_step)
            m, cov = update(m, cov, design(pilot), rx[L-1:A], self.noise)
            self.seen += 1
            self.state = m, cov
            r = self.within
        taps = interpolate(r*m)
        errors = (p + abs(r)**2 * (cov.diagonal().real-p)).sum(axis=1)
        return detect(rx, pilot, taps, self.noise, np.interp(np.arange(N), GRID, errors))
