"""只校正软迭代中的数据回归均值。已知导频、前帧和帧内保留位置不计入修正项。"""
import numpy as np
from scipy.fft import fft, ifft

from eme_direct.receiver import manual
from eme_native.receiver import posterior_blocks
from eme_predict.receiver import Receiver
from eme_tracks.train import fit
from measured_eme.receiver import N


def blocks(gram, weights, variance, length):
    """线性卷积对角块。variance[1024:] 为零，已知导频和保留位置也必须为零。"""
    spec = fft(gram*weights[:, None, None], len(variance), axis=0)
    return ifft(spec*fft(variance).conj()[:, None, None], axis=0)[:length]


def prepare(center, diag, post, penalty):
    """不显式求先验逆矩阵。允许投影协方差退化。"""
    regularized = posterior_blocks(post, penalty)
    prior = posterior_blocks(regularized, -diag)
    shift = (prior @ penalty @ center[..., None])[..., 0]
    return center-shift, regularized


class Corrected:
    """保持原始端点方差近似。符号不确定度只用于校正均值，不作为新增的独立观测。"""

    def __init__(self, inner, gram, data, alpha):
        if not 0 <= alpha <= 1:
            raise ValueError("修正强度越界")
        self.inner, self.gram, self.data, self.alpha = inner, gram, data, float(alpha)
        self.length, self.size = inner.length, inner.size
        self.round = 0

    def regress(self, basis, mu, y, inv, center, diag, post):
        if self.round and self.alpha:
            variance = np.zeros(self.size)
            # 只对本帧数据软判决使用二阶矩。首轮没有数据估计，保留原回归。
            variance[:N][self.data] = self.alpha*np.maximum(0., 1.-mu[:N][self.data]**2)
            penalty = blocks(self.gram, inv, variance, self.length)
            center, post = prepare(center, diag, post, penalty)
        self.round += 1
        return self.inner.regress(basis, mu, y, inv, center, diag, post)

    def detect(self, *args):
        return self.inner.detect(*args)


class Reliable(Receiver):
    def __init__(self, fitted, noise, moments, *, alpha, strength=.5, beta=.5):
        super().__init__(fitted, noise, native=True, strength=strength, beta=beta, moments=moments)
        self.kernel = Corrected(self.kernel, self.gram, self.layout.data, alpha)

    def _estimate(self, rx, pilot):
        self.kernel.round = 0
        z, info = super()._estimate(rx, pilot)
        info["alpha"] = self.kernel.alpha
        return z, info


def create(kind, span, noise, *, alpha=0., strength=.5, beta=.5):
    if kind == "hand":
        fitted, moments = manual()
    else:
        model = fit(span, kind)
        fitted, moments = model.fitted, model.moments
    return Reliable(fitted, noise, moments, alpha=alpha, strength=strength, beta=beta)
