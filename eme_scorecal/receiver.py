"""冻结跟踪和读出，只将当前帧的两份检测软值按捕获估噪进行非负组合。"""
import numpy as np

from eme_age.receiver import receive as reference
from eme_calibrated_prior.receiver import param, selection
from eme_neural.receiver import Stream
from .common import FIT, PLAN, PR, check, methods, read


def basis(noise, knots):
    x = np.asarray(noise, float)
    k = np.asarray(knots, float)
    check((x > 0.).all() and np.isfinite(x).all() and k.shape == (4,)
          and k[0] > 0 and np.isfinite(k).all() and (np.diff(k) > 0).all(), "估噪或插值节点非法")
    eye = np.eye(len(k))
    return np.stack([np.interp(np.log(x), np.log(k), row) for row in eye], axis=-1)


def coefficients(fit, noise):
    v = basis(noise, fit["centers"])
    one = {k: float(np.asarray(d["weights"])[0] @ v) for k, d in fit["single"].items()}
    two = {k: np.asarray(d["weights"]) @ v for k, d in fit["pair"].items()}
    check(all(np.isfinite(u) and u > 0. for u in one.values()) and
          all(np.isfinite(u).all() and u.shape == (2,) and (u >= 0.).all() and u.sum() > 0.
              for u in two.values()), "非负组合系数不合格")
    return one, two


def combine(a, b, w):
    c = w[0]*a+w[1]*b
    check(not np.any(((a > 0) == (b > 0)) & ((c > 0) != (a > 0))), "组合改变了两路一致的判决")
    return c


def adjust(z, fit, noise, p):
    """输入为冻结物理前端给出的末级软值。正单路标定不改变硬判决。"""
    one, two = coefficients(fit, noise)
    on = selection(noise)[1]
    raw = dict(zip(p["base"], z, strict=True))
    out = {k: v*one[k] for k, v in raw.items()}
    check(all(np.array_equal(v > 0, out[k] > 0) for k, v in raw.items()), "单路判决有变")
    for name in p["mix"]:
        k = name[1:]
        out[name] = combine(raw["A"], raw[k], two[k])
    for name in p["protect"]:
        out[name] = out[name[1:] if on else "A"]
    check(list(out) == methods(p), "组合顺序错误")
    return np.stack(list(out.values()))


def stream(span, noise, arms):
    s = Stream(span, noise, ("A",))
    s.params = {k: param(k) for k in arms[1:]}
    return s


class Calibrated:
    """单个在线接收器。每一会话创建一次，每帧只交付本帧软值。"""
    def __init__(self, span, noise, method="TC"):
        p = read(PLAN)
        check(method in methods(p), "未登记读出")
        fit = read(FIT)
        self.name = method
        self.one, self.two = coefficients(fit, noise)
        self.mixed = method in p["mix"]
        self.k = method[1:] if self.mixed else method
        if method in p["protect"]:
            self.k = method[1:] if selection(noise)[1] else "A"
        self.device = stream(span, noise, ["A"] if self.k == "A" else ["A", self.k])

    def step(self, wave, pilots):
        z, _, hz, residual = self.device.step(wave, pilots)
        out = (combine(z[0], z[-1], self.two[self.k]) if self.mixed
               else z[-1]*self.one[self.k])
        return out, dict(method=self.name, hz=hz, residual=residual)


def receive(span, noise, wave, pilots, p, fit):
    """独立接收进程没有发送数据或真值。经验评估另用原程序复算 A 的每帧判决与频率。"""
    n = len(wave)
    check(wave.shape == (n, 1024) and pilots.shape == (n, 224) and n > 0, "输入帧尺寸不合法")
    s = stream(span, noise, p["base"])
    z = np.empty((len(p["base"]), n, 768), np.float64)
    hz = np.empty(n)
    worst = 0.
    for i, (y, k) in enumerate(zip(wave, pilots, strict=True)):
        z[:, i], _, hz[i], r = s.step(y, k)
        worst = max(worst, r)
    old, f, _ = reference(PR, span, noise, "joint", wave, pilots)
    check(np.array_equal(old, np.packbits(z[0] > 0, axis=-1)) and np.array_equal(f, hz),
          "持续更新基线逐位或频率核验失败")
    scores = z if fit is None else adjust(z, fit, noise, p)
    check(np.isfinite(scores).all() and worst <= 1.05e-5, "软值或残差异常")
    return scores, hz, worst
