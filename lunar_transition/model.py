"""离线参数随接收程序携带，按会话几何投影。投影和在线处理均无需原始观测。"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from eme_geometry.law import Law
from eme_learned.calibrate import index
from eme_predict.receiver import lag_table
from eme_transition.receiver import Transition
from lunar_eq import Fitted
from lunar_stream import Model
from measured_eme.blocks import Layout
from measured_eme.receiver import GRID, HZ, N

REFERENCE = 16.
RATE = 50000
FORMAT = "lunar_transition_v1"


@dataclass(frozen=True)
class Projected:
    """在同一观测配置下可复用参数，各独立发射分别创建会话。"""
    model: Model
    adjacent: np.ndarray
    centers: tuple
    alpha: tuple
    discount: tuple

    def __post_init__(self):
        if (self.adjacent.shape != (581, 49) or not np.isfinite(self.adjacent).all() or
                not np.allclose(self.adjacent[:, :33], self.model.moments[0], rtol=1.e-10, atol=1.e-14)):
            raise ValueError("相邻帧统计与单帧时滞表不符")
        self.adjacent.flags.writeable = False

    def parameters(self, noise):
        if np.ndim(noise) != 0 or not np.isrealobj(noise):
            raise ValueError("请输入捕获段归一化复噪声功率标量")
        slot = index(noise, self.centers)
        rule = dict(centers=self.centers, alpha=self.alpha, rounds=2, damping=.5)
        return rule, self.discount[slot]

    def receiver(self, noise):
        rule, beta = self.parameters(noise)
        return Transition(self.model, self.adjacent, rule, noise, beta)


@dataclass(frozen=True)
class Offline:
    """一个功率质量表和两条四档校准曲线，无相位轨迹和载荷。"""
    mass: np.ndarray
    centers: tuple
    alpha: tuple
    discount: tuple

    def __post_init__(self):
        if (self.mass.shape != (581, 65) or self.mass.dtype != np.float64 or
                not np.isfinite(self.mass).all() or np.any(self.mass < 0) or
                abs(self.mass.sum()-1.) > 1.e-10):
            raise ValueError("联合谱必须是 581 × 65 的非负归一化双精度表")
        if any(not isinstance(a, tuple) or len(a) != 4 for a in (self.centers, self.alpha, self.discount)):
            raise ValueError("估噪分档和两条曲线必须各有四项")
        index(1., self.centers)
        if any(not 0. <= v <= 1. for v in self.alpha+self.discount):
            raise ValueError("校准强度超出零到一范围")
        self.mass.flags.writeable = False

    def save(self, path):
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("xb") as f:
            np.savez_compressed(f, format=FORMAT, rate=RATE, reference=REFERENCE, hz=HZ,
                                mass=self.mass, centers=self.centers, alpha=self.alpha,
                                discount=self.discount, rounds=2, damping=.5)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            if (str(f["format"].item()) != FORMAT or f["rate"].item() != RATE or
                    f["reference"].item() != REFERENCE or not np.array_equal(f["hz"], HZ)
                    or f["rounds"].item() != 2 or f["damping"].item() != .5):
                raise ValueError("不兼容的离线参数版本、采样率、频率坐标或检测配置")
            return cls(f["mass"], *(tuple(f[name].tolist()) for name in ("centers","alpha","discount")))

    def project(self, span_hz):
        """按当前观测月盘的外部几何多普勒全宽投影。宽度用 Hz，符号率固定。"""
        if np.ndim(span_hz) or not np.isrealobj(span_hz) or not 0 < span_hz < np.inf:
            raise ValueError("几何多普勒全宽必须为正标量")
        span = float(span_hz)
        law = Law(50, HZ*(span/REFERENCE), np.stack([self.mass, self.mass]))
        t = Layout.clusters(4).pilots.reshape(4, -1).mean(1)
        mask = np.min(abs(np.arange(581)[:, None]-np.arange(4)*256), axis=1) <= 55
        basis, cov = law.projection(2)

        def pilot(lags):
            return np.stack([x[:, :, mask] for x in law.correlation(lags)])

        obs, pred = pilot(t[:, None]-t), pilot(GRID[:, None]-t)
        model = Model(Fitted(50, span, law.mass, obs, pred, basis, cov), lag_table(law))
        lag = np.arange(-N, 2*N+1, 64)
        adjacent = np.ascontiguousarray(self.mass @ np.exp((2j*np.pi/RATE)*law.freq[:, None]*lag))
        return Projected(model, adjacent, self.centers, self.alpha, self.discount)
