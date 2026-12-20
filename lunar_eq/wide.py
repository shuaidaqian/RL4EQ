"""复用相同的双精度 FFT 计划和任意维数检测，仅切换回归的模板实例。"""
import ctypes as ct
from types import SimpleNamespace

from eme_native.kernel import Kernel
from .build import SIX


class KernelSix(Kernel):
    def __init__(self, length):
        super().__init__(length,4)
        lib = ct.CDLL(str(SIX))
        self.rank = self._plan.rank = 6
        lib.eme_regress_six.argtypes = self.lib.eme_regress.argtypes
        lib.eme_regress_six.restype = ct.c_int
        self.lib = SimpleNamespace(eme_regress=lib.eme_regress_six,eme_detect=self.lib.eme_detect)
