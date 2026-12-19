"""以 FFTW3 的双精度复数原位接口调用卷积求解器。"""
import ctypes as ct
from ctypes.util import find_library
from functools import lru_cache
import os
from pathlib import Path
import threading
import weakref

import numpy as np

from .build import LIBRARY


class Plan(ct.Structure):
    _fields_ = [(s, ct.c_int) for s in ("size", "length", "rank", "limit")] + [
        ("tol", ct.c_double), ("forward", ct.c_void_p), ("inverse", ct.c_void_p),
        ("execute", ct.c_void_p)]


_PLANNER_LOCK = threading.Lock()


@lru_cache(maxsize=1)
def libraries():
    source = os.getenv("EME_FFTW") or find_library("fftw3")
    if not source:
        raise RuntimeError("请用 EME_FFTW 指定提供 FFTW3 接口的动态库路径")
    if os.name == "nt" and Path(source).is_absolute():
        directory = os.add_dll_directory(str(Path(source).parent))
    else:
        directory = None
    fft = ct.CDLL(source)
    fft.directory = directory
    fft.fftw_plan_dft_1d.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_uint]
    fft.fftw_plan_dft_1d.restype = ct.c_void_p
    fft.fftw_destroy_plan.argtypes = [ct.c_void_p]
    fft.fftw_destroy_plan.restype = None
    module = ct.CDLL(str(LIBRARY))
    for func, count in [(module.eme_regress, 8), (module.eme_detect, 6)]:
        func.restype = ct.c_int
        func.argtypes = [ct.POINTER(Plan)]+[ct.c_void_p]*count+[ct.POINTER(ct.c_double)]
    return fft, module


def _destroy(fft, forward, inverse):
    with _PLANNER_LOCK:
        for ptr in (forward, inverse):
            if ptr:
                fft.fftw_destroy_plan(ptr)


def _array(value, shape, dtype):
    if value.shape != shape or (dtype is float and np.iscomplexobj(value)):
        raise ValueError("原生求解器的数组形状或类型无效")
    return np.require(value, dtype=dtype, requirements=("C", "A"))


class Kernel:
    def __init__(self, length, rank, tol=1e-5):
        if length not in (117, 233, 465, 581) or rank not in (2, 4) or not 0 < tol <= .1:
            raise ValueError("原生内核支持四档符号率及二、四维时间基")
        self.length, self.rank = int(length), int(rank)
        self.size = {117: 1152, 233: 1280, 465: 1536, 581: 1620}[length]
        fft, self.lib = libraries()
        dummy = np.zeros(self.size, complex)
        addr = dummy.ctypes.data
        # FFTW_ESTIMATE | FFTW_UNALIGNED。规划时与执行时均使用原位数组。
        with _PLANNER_LOCK:
            a, b = [fft.fftw_plan_dft_1d(self.size, addr, addr, sign, 64 | 2) for sign in (-1, 1)]
        if not a or not b:
            _destroy(fft, a, b)
            raise RuntimeError("FFT 规划失败")
        self._free = weakref.finalize(self, _destroy, fft, a, b)
        self._plan = Plan(self.size, self.length, self.rank, 128, tol, a, b,
                          ct.cast(fft.fftw_execute_dft, ct.c_void_p))

    def _solve(self, func, out, *inputs):
        residual = ct.c_double()
        it = func(ct.byref(self._plan), *(a.ctypes.data for a in inputs),
                  out.ctypes.data, ct.byref(residual))
        if it < 0 or not np.isfinite(residual.value) or not np.isfinite(out).all():
            raise ArithmeticError(f"原生求解失败，状态 {it}，残差 {residual.value}")
        return out, dict(it=it, residual=residual.value)

    def regress(self, basis, mu, y, inv, prior, diag, post):
        lr = (self.length, self.rank)
        lrr = (*lr, self.rank)
        return self._solve(self.lib.eme_regress, np.empty(lr, complex),
                           _array(basis.T, (self.rank, 1024), complex),
                           _array(mu, (self.size,), float), _array(y, (1024,), complex),
                           _array(inv, (1024,), float), _array(prior, lr, complex),
                           _array(diag, lrr, complex), _array(post, lrr, complex))

    def detect(self, basis, h, y, inv, known):
        return self._solve(self.lib.eme_detect, np.empty(1024),
                           _array(basis.T, (self.rank, 1024), complex),
                           _array(h, (self.length, self.rank), complex),
                           _array(y, (1024,), complex), _array(inv, (1024,), float),
                           _array(known, (self.size,), float))
