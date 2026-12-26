"""比较物理环带、解析可分谱和保留时延条件二阶矩的接收先验。"""
from functools import lru_cache
import numpy as np

from eme_geometry.law import Law
from eme_predict.receiver import lag_table
from eme_tracks.train import law, REFERENCE
from eme_transition.benchmark import work, options
from eme_transition.receiver import Transition, DTYPE
from lunar_eq import Fitted
from lunar_stream import Model
from measured_eme.blocks import Layout
from measured_eme.receiver import GRID, HZ, N

TAPS = 581
RATE = 50000
RADIUS = 1737.4
C = 299792.458
EXTRA = ("scaled", "sphere", "measured_sphere", "spread")


def rings():
    """用 512 个均匀方位点近似每个等时延环带的多普勒分布。"""
    # 同步保留一个前游位置。首两格用半符号时延表示近镜面环，避免两维投影退化。
    delay = np.maximum(.5, np.arange(TAPS)-1.)/RATE
    u = np.clip(delay/(2*RADIUS/C), 0., 1.)
    radius = np.sqrt(u*(2-u))
    azimuth = (2*np.pi/512)*np.arange(512)
    doppler = REFERENCE*.5*radius[:, None]*np.cos(azimuth)
    x = (doppler-HZ[0])/(HZ[1]-HZ[0])
    i = np.floor(x).astype(int)
    f = x-i
    a = np.zeros((TAPS, len(HZ)))
    rows = np.arange(TAPS)[:, None]
    np.add.at(a, (rows, i), (1.-f)/512)
    np.add.at(a, (rows, i+1), f/512)
    return a


def spread_only(empirical):
    """在同一频率格上解矩匹配方程，只保留各时延处的原点二阶矩。"""
    power = empirical.sum(1)
    target = np.divide(empirical @ HZ**2, power, out=np.zeros_like(power), where=power>0)
    if np.any(target > np.mean(HZ**2)):
        raise ValueError("目标矩超出递减高斯族的可达范围")
    low, high = np.zeros_like(power), np.full_like(power, 160.)
    for _ in range(54):
        mid = (low+high)*.5
        mass = np.exp(-mid[:, None]*HZ**2)
        above = (mass @ HZ**2)/mass.sum(1) > target
        low, high = np.where(above, mid, low), np.where(above, high, mid)
    out = power[:, None]*mass/mass.sum(1, keepdims=True)
    if not np.allclose(out @ HZ**2, empirical @ HZ**2, rtol=1e-9, atol=1e-14):
        raise ArithmeticError("离散矩匹配未收敛")
    return out


@lru_cache(maxsize=4)
def weights(kind):
    power = np.exp(-np.arange(TAPS)/50.)
    power /= power.sum()
    if kind == "scaled":
        freq = np.exp(-.5*(HZ/2.)**2)
        return np.outer(power, freq/freq.sum())
    if kind == "sphere":
        return power[:, None]*rings()
    measured = law(REFERENCE).mass[0]
    if kind == "measured_sphere":
        return measured.sum(1, keepdims=True)*rings()
    if kind == "spread":
        return spread_only(measured)
    raise ValueError("未知对照")


@lru_cache(maxsize=20)
def prepare(kind, span):
    if kind not in EXTRA or not 0 < span < np.inf:
        raise ValueError("无效的先验类型或几何全宽")
    table = weights(kind)
    spec = Law(50, HZ*(span/REFERENCE), np.stack([table, table]))
    knots = Layout.clusters(4).pilots.reshape(4, -1).mean(1)
    visible = np.min(abs(np.arange(TAPS)[:, None]-np.arange(4)*256), axis=1) <= 55
    basis, cov = spec.projection(2)
    obs = spec.correlation(knots[:, None]-knots)[..., visible]
    pred = spec.correlation(GRID[:, None]-knots)[..., visible]
    fitted = Fitted(50, float(span), spec.mass, obs, pred, basis, cov)
    model = Model(fitted, lag_table(spec))
    lag = np.arange(-N, 2*N+1, GRID[1]-GRID[0])
    adjacent = np.ascontiguousarray(spec.correlation(lag)[0].T)
    return model, adjacent


def worker(kind, span, rule, noise, setting, waves, pilots):
    if kind not in EXTRA:
        return work(kind, span, rule, noise, setting, waves, pilots)
    method, policy = setting
    if method != "shared" or waves.shape != (len(waves), N) or pilots.shape != (len(waves), 224):
        raise ValueError("对照输入不合法")
    discount = options(method, kind, noise, policy)
    device = Transition(*prepare(kind, span), rule, noise, discount)
    stats = np.zeros(len(waves), DTYPE)
    bits = np.empty((len(waves), 96), np.uint8)
    for i, (rx, pilot) in enumerate(zip(waves, pilots, strict=True)):
        z, d = device.step(rx, pilot)
        if z.shape != (768,) or not np.isfinite(z).all() or d["residual"] > 1.05e-5:
            raise ArithmeticError("对照求解失败")
        bits[i] = np.packbits(z > 0)
        for field in ("hz", "q2", "residual"):
            stats[field][i] = d[field]
        stats["beta"][i], stats["reset"][i] = d["strength"], d["reset_probability"]
    return bits, stats
