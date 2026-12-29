"""只读离线参数，接收已同步的 50 千符号每秒 BPSK 流。"""
from pathlib import Path

import numpy as np

from eme_innovation.receiver import Responsive
from eme_stockert.front import calibration
from lunar_transition.model import Offline
from measured_eme.blocks import Layout
from measured_eme.rates import acquisition_noise


MODES = ("joint", "switch", "evidence")


def default_weights():
    local = Path(__file__).with_name("PR.npz")
    if local.is_file():
        return local
    return Path(__file__).resolve().parents[1]/"docs/results/eme_projection_fit01/PR.npz"


def _samples(y, size=None):
    y = np.asarray(y)
    if (y.ndim!=1 or not y.size or (size is not None and len(y)!=size)
            or y.dtype.kind!="c" or not np.isfinite(y).all()):
        raise ValueError("请提供指定长度的一维有限复样本")
    return np.ascontiguousarray(y, dtype=np.complex128)


def _known(x, size):
    x = np.asarray(x)
    if x.shape!=(size,) or x.dtype.kind not in "ifu" or not np.all((x==1)|(x==-1)):
        raise ValueError(f"需要 {size} 个已知的实 BPSK 符号，每个为 −1 或 +1")
    return np.ascontiguousarray(x, dtype=np.float64)


def noise_from_prefix(known, received):
    """轨迹回放的已知前缀，已按信号功率归一化。返回复噪声线性功率。"""
    return acquisition_noise(_known(known,2560), _samples(received,2560), 581)


def scale_from_quiet(quiet, active):
    """合并后的静默段和捕获段。返回后续复样本的除数及归一化噪声功率。"""
    return calibration(_samples(quiet), _samples(active))


def _positive(v):
    a = np.asarray(v)
    if a.ndim or a.dtype.kind not in "ifu" or not 0<float(a)<np.inf:
        raise ValueError("几何全宽和噪声功率均须为正有限实标量")
    return float(a)


class Stream:
    """每个实例用于一个连续会话，帧内利用全部更新导频，帧间只向前传递状态。"""
    def __init__(self, span_hz, noise, *, mode="joint", weights=None):
        if mode not in MODES:
            raise ValueError("没有此跟踪配置")
        span, noise = _positive(span_hz), _positive(noise)
        prior = Offline.load(default_weights() if weights is None else weights)
        projected = prior.project(span)
        if mode=="joint":
            self._rx = projected.receiver(noise)
        else:
            self._rx = Responsive(projected,noise,"switch","test" if mode=="evidence" else "keep")
        self._frames = 0

    @staticmethod
    def positions():
        """零起始，分别返回 224 个已知更新导频和 768 个输出位置。"""
        layout = Layout.clusters(4)
        return layout.pilots.copy(), np.flatnonzero(layout.data)

    @property
    def frames(self):
        return self._frames

    def reset(self):
        """清除跨帧状态，保留先验、展宽和噪声配置。"""
        self._rx.reset()
        self._frames = 0

    def step(self, samples, pilots):
        """输入一帧已归一化的复样本和更新导频。输出有符号软值及诊断量。"""
        y = _samples(samples,1024)
        x = _known(pilots,224)
        z, diag = self._rx.step(y,x)
        self._frames += 1
        return z, diag
