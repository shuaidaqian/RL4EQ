"""调用独立编译的双系数回归循环，不改变已有内核的接口。"""
import ctypes as ct
from functools import lru_cache
import os

import numpy as np

from eme_native.kernel import Kernel, Plan, _array
from .build import LIBRARY


@lru_cache(maxsize=1)
def native():
    if os.name == "nt":
        from numpy._core._multiarray_umath import __cpu_features__
        if not __cpu_features__.get("AVX2"):
            raise RuntimeError("此 Windows 优化库需要 AVX2")
    lib = ct.CDLL(str(LIBRARY))
    lib.pair_step.argtypes = ([ct.POINTER(Plan)]+[ct.c_void_p]*6+[ct.c_double]*3+
                              [ct.c_int]+[ct.c_void_p]*5+[ct.POINTER(ct.c_double)])
    lib.pair_step.restype = ct.c_int
    lib.pair_pilot.argtypes = [ct.c_int, ct.c_int]+[ct.c_void_p]*3
    lib.pair_pilot.restype = None
    lib.pair_predict.argtypes = [ct.c_void_p]*6+[ct.c_double, ct.c_void_p, ct.c_void_p]
    lib.pair_predict.restype = None
    lib.eme_detect.argtypes = [ct.POINTER(Plan)]+[ct.c_void_p]*6+[ct.POINTER(ct.c_double)]
    lib.eme_detect.restype = ct.c_int
    return lib


def predict(current, previous, cross, message, beta):
    inputs = [_array(x, (581, 2, 2), complex) for x in
              (current, previous, cross, message.variance, message.base)]
    inputs.insert(3, _array(message.mean, (581, 2), complex))
    center = np.empty((581, 2), complex)
    cov = np.empty((581, 2, 2), complex)
    native().pair_predict(*(a.ctypes.data for a in inputs), beta, center.ctypes.data, cov.ctypes.data)
    if not np.isfinite(center).all() or not np.isfinite(cov).all():
        raise ArithmeticError("跨帧高斯条件化异常")
    return center, cov


class Loop(Kernel):
    def __init__(self, tol):
        super().__init__(581, 2, tol)
        self.lib = native()

    def apply(self, basis, y, known, power, center, cov, noise, omitted, alpha, steps):
        if type(steps) is not int or steps not in (1, 2, 3):
            raise ValueError("软回代次数须在 1 至 3 之间")
        inputs = [_array(basis.T, (2, 1024), complex), _array(y, (1024,), complex),
                  _array(known, (self.size,), float), _array(power, (581,), float),
                  _array(center, (581, 2), complex), _array(cov, (581, 2, 2), complex)]
        out = [np.empty((581, 2), complex), np.empty((581, 2, 2), complex), np.empty(1024),
               np.empty(1024), np.empty((steps+1, 2), np.int32)]
        residual = ct.c_double()
        status = self.lib.pair_step(ct.byref(self._plan), *(a.ctypes.data for a in inputs),
                                    float(noise), float(omitted), float(alpha), steps,
                                    *(a.ctypes.data for a in out), ct.byref(residual))
        if (status or not np.isfinite(residual.value) or residual.value > 1.05*self._plan.tol or
                not all(np.isfinite(a).all() for a in out)):
            raise ArithmeticError(f"回归求解未通过检查，状态码 {status}")
        return (*out, residual.value)
