"""利用四簇导频的有限平移支撑，加速相同的边缘似然。"""
import ctypes as ct
import numpy as np
from scipy.linalg import solve_triangular
from scipy.linalg.lapack import zpotrf

from eme_compact.receiver import Evidence, Frequency
from measured_eme.blocks import Layout
from measured_eme.calibrate import reset_update
from measured_eme.receiver import A, N
from .kernel import libraries


class ClusterFrequency(Frequency):
    def __init__(self, model):
        if not np.array_equal(model.positions, Layout.clusters(4).pilots):
            raise ValueError("此加速实现需要等距四簇导频")
        super().__init__(model)
        self.obs = np.zeros((len(model.w), 4, 4, model.length), complex)
        for q, (obs, _, _) in enumerate(model.spectra):
            self.obs[q][:, :, model.visible] = obs
        self.var = np.array([miss+model.noise for _, _, miss in model.spectra])
        self.form = libraries()[1].eme_pilot
        self.form.restype = None
        self.form.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]

    def update(self, rx, pilot):
        m = self.model
        if rx.shape != (N,) or not np.isfinite(rx).all() or pilot.shape != (A,) or not np.isin(pilot, (-1,1)).all():
            raise ValueError("需要 1024 个复样本和 224 个已知双极性符号")
        pilot = np.require(pilot.real, dtype=float, requirements=("C", "A"))
        known = np.zeros(N)
        known[m.positions] = pilot
        c = np.empty((len(self.obs), A, A), complex)
        self.form(self.obs.shape[-1], len(c), pilot.ctypes.data, self.obs.ctypes.data, c.ctypes.data)
        rotated = rx[m.positions, None]*self.time
        scores = []
        for a, var in zip(c, self.var, strict=True):
            a.flat[::A+1] += var
            lower, info = zpotrf(a.T, lower=1, clean=0, overwrite_a=1)
            if info:
                raise ArithmeticError("导频协方差分解失败")
            y = solve_triangular(lower, rotated, lower=True, check_finite=False)
            gram = y.conj().T @ y
            energy = np.sum((gram @ self.spectrum)*self.spectrum.conj(), axis=0).real
            scores.append(-energy-2*np.log(lower.diagonal().real).sum())
        weight = reset_update(m.weight, m.logprior, np.stack(scores), m.hazard)
        if not np.isfinite(weight).all():
            raise ArithmeticError("频率后验无效")
        m.weight = weight
        return Evidence(known, weight, float(weight.sum(0) @ m.freq))
