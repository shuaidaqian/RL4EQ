"""对相邻帧交接的复抽头进行可靠性估计，绝不使用后续评分结果。"""
import numpy as np
from scipy.linalg import cholesky, solve_triangular
from scipy.special import softmax

from eme_bridge.receiver import BoundaryReceiver, Edge

GRID = (0., .5, .8, .95, .99, 1.)


def pilot_design(known, previous, length):
    """第一个导频簇内发射回归向量。负下标来自上一帧的符号均值。"""
    if previous is None:
        previous = np.zeros(length-1)
    history = np.r_[previous, known]
    return np.lib.stride_tricks.sliding_window_view(history, length)[:, ::-1]


def predict(edge, x, rx, noise, grid):
    """近似簇内常量。未知符号噪声按行保留，抽头不确定度构成整簇协方差。"""
    p = edge.reference
    reduction = (p-edge.variance).clip(0)
    missing = ((1.-x**2) @ p).clip(0)
    unknown = np.diag(noise+missing)
    full = (x*p) @ x.T + unknown
    info = (x*reduction) @ x.T
    expected = x @ edge.mean
    loglike = []
    for rho in grid:
        chol = cholesky(full-rho*info, lower=True)
        white = solve_triangular(chol, rx-np.sqrt(rho)*expected, lower=True)
        loglike.append(-np.vdot(white, white).real-2*np.log(np.diag(chol)).sum())
    return softmax(loglike)


def mix(edge, grid, weights):
    """按一、二阶矩合并各候选。复均值之间的差异也进入方差。"""
    power = float(weights @ grid)
    alpha = float(weights @ np.sqrt(grid))
    var = ((1.-power)*edge.reference+power*edge.variance
           + max(0., power-alpha**2)*abs(edge.mean)**2)
    return Edge(alpha*edge.mean, var, edge.reference), power


class GuardedReceiver(BoundaryReceiver):
    def __init__(self, *args, grid=GRID, **kwargs):
        super().__init__(*args, **kwargs)
        self.grid = np.array(grid, float)
        if (self.grid.ndim!=1 or not len(self.grid) or not np.isfinite(self.grid).all()
                or np.any((self.grid<0)|(self.grid>1))):
            raise ValueError("相关功率系数须在零与一之间")
        if not np.array_equal(self.layout.pilots[:56], np.arange(56)):
            raise ValueError("首个导频簇至少需要连续 56 个已知符号")

    def _estimate(self, rx, pilot):
        edge = self.refiner.edge
        if edge is None:
            out, stats = super()._estimate(rx, pilot)
            stats["continuity"] = None
            return out, stats
        if rx.shape!=(1024,) or pilot.shape!=(224,) or not np.isin(pilot, [-1., 1.]).all():
            raise ValueError("输入帧或已知符号形状无效")
        x = pilot_design(pilot[:56], self.previous, self.model.length)
        prob = predict(edge, x, rx[:56], self.model.noise, self.grid)
        safe, power = mix(edge, self.grid, prob)
        self.refiner.edge = safe
        try:
            out, stats = super()._estimate(rx, pilot)
            stats["continuity"] = power
            return out, stats
        finally:
            self.refiner.edge = edge
