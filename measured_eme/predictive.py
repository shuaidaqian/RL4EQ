"""由离线时延－多普勒统计构造短窗高斯预测，在线只使用已知前缀。"""
import numpy as np
from scipy.linalg import cho_solve, cholesky, solve_triangular
from scipy.special import softmax

from .receiver import A, GRID, HZ, L, N, RATE, REF, design, detect, interpolate

MODES = ("gp_product", "gp_joint", "bank_product", "bank_joint")
BANK = tuple((width, offset) for width in (.35, 1., 2.5) for offset in (-3., 0., 3.))


def kernel(w, width, offset, lag):
    """每抽头的时间协方差。频散缩放保持各时延边缘权重不变。"""
    freq = width * HZ + offset
    return np.exp((2j*np.pi/RATE) * np.asarray(lag)[..., None] * freq) @ w.T


def forecast(previous, current, noise, cross, target, power):
    """两次导频块的局部恒定近似。对每个帧内节点做复高斯条件预测。"""
    x0, y0 = previous
    x1, y1 = current
    n = len(y0)
    c00 = (x0*power) @ x0.T
    c11 = (x1*power) @ x1.T
    c10 = (x1*cross) @ x0.T
    c = np.block([[c00, c10.conj().T], [c10, c11]])
    c.flat[::len(c)+1] += noise
    lower = cholesky(c, lower=True)
    white = solve_triangular(lower, np.r_[y0, y1], lower=True)
    # Cholesky 分块的后半段即给定过去后，当前观测的创新似然。
    score = -np.sum(abs(white[n:])**2) - 2*np.log(lower.diagonal()[n:].real).sum()
    alpha = solve_triangular(lower, white, lower=True, trans="C")
    coeff = np.stack([x0.T @ alpha[:n], x1.T @ alpha[n:]])
    mean = np.einsum("gil,il->gl", target, coeff)
    # 迹只需要同一抽头的对角项，无须为每个预测点形成 117 阶矩阵。
    scale = np.zeros((2, 2, L), complex)
    inv = cho_solve((lower, True), np.eye(2*n))
    for i, xi in enumerate((x0, x1)):
        for j, xj in enumerate((x0, x1)):
            sub = inv[i*n:(i+1)*n, j*n:(j+1)*n]
            scale[i, j] = np.sum(xi * (sub @ xj), axis=0)
    decrease = np.einsum("gil,ijl,gjl->g", target, scale, target.conj()).real
    var = power.sum() - decrease
    if var.min() < -1e-7:
        raise ArithmeticError("预测误差迹为负")
    return mean, var.clip(min=0), float(score)


def observation(pilot, received):
    return design(pilot), received[L-1:A].copy()


class Predictor:
    def __init__(self, mode, prior, acquisition, noise):
        if mode not in MODES or noise <= 0:
            raise ValueError("未知预测器或噪声不合法")
        self.p = prior.sum(axis=1)
        w = np.outer(self.p, prior.sum(axis=0)) if mode.endswith("product") else prior
        self.bank = BANK if mode.startswith("bank") else ((1., 0.),)
        self.cache = {}
        for interval in (A, N):
            lags = GRID[:, None] - REF + np.array([interval, 0])
            self.cache[interval] = [
                (kernel(w, width, offset, interval), kernel(w, width, offset, lags))
                for width, offset in self.bank
            ]
        self.previous = observation(*acquisition)
        self.interval = A
        self.noise = noise
        self.scores = np.zeros(len(self.bank))
        self.weights = softmax(self.scores)

    def step(self, rx, pilot):
        if rx.shape != (N,) or pilot.shape != (A,):
            raise ValueError("只能传入当前波形及已知导频")
        current = observation(pilot, rx)
        preds = [forecast(self.previous, current, self.noise, cross, target, self.p)
                 for cross, target in self.cache[self.interval]]
        means, var, score = map(np.array, zip(*preds))
        # 短窗重复、块内时变与噪声失配使似然不精确，采用温度化的遗忘评分。
        self.scores = .9*self.scores + (score - score.max()) / np.sqrt(A-L+1)
        self.weights = softmax(self.scores)
        estimate = np.einsum("i,ijk->jk", self.weights, means)
        uncertainty = self.weights @ (var + np.sum(abs(means-estimate)**2, axis=2))
        self.previous, self.interval = current, N
        return detect(rx, pilot, interpolate(estimate), self.noise,
                      np.interp(np.arange(N), GRID, uncertainty))
