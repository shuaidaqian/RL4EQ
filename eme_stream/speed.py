"""在已有的导出模型上压缩时间维数，单列容差变化。"""
from dataclasses import replace

import numpy as np

from eme_native.kernel import Kernel
from lunar_eq import Receiver


def truncate(fitted, rank):
    """离线模型按特征值从小到大排列。选最后若干列，保留对应的完整协方差。"""
    if type(rank) is not int or not 1 <= rank <= fitted.rank:
        raise ValueError("目标维数超出模型范围")
    if rank == fitted.rank:
        return fitted
    return replace(fitted, basis=np.ascontiguousarray(fitted.basis[:, -rank:]),
                   cov=np.ascontiguousarray(fitted.cov[:, :, -rank:, -rank:]))


def make(fitted, noise, *, rank=2, tolerance=.001, strength=.5):
    """可选计算预算，使用本地编译的二、四维内核。保留三轮整帧软迭代。"""
    if rank not in (2, 4) or not 0 < tolerance <= .01:
        raise ValueError("请使用二或四维及可用的容差")
    model = Receiver(truncate(fitted, rank), noise, strength=strength, native=True)
    if tolerance != 1e-5:
        model.kernel = Kernel(model.model.length, rank, tol=tolerance)
    return model
