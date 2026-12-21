"""接收进程只接收已知配置、估噪、同步波形和当前帧导频。"""
from functools import lru_cache

import numpy as np

from eme_direct.receiver import manual
from eme_learned.calibrate import index
from eme_moments.experiment import DTYPE
from eme_reliability.mean import Reliable
from eme_reliability.readout import Readout
from eme_tracks.train import fit
from lunar_stream import Model, fit as maps


@lru_cache(maxsize=12)
def training(kind, span):
    if kind == "hand":
        return Model(*manual())
    if kind == "maps":
        return maps(50, span)
    return fit(span, kind)


def online(model, rule, noise, *, correction="fit", history="both"):
    """在线端只需数值模型与冻结的校准表。"""
    alpha = rule["alpha"][index(noise, rule["centers"])]
    strength, beta = {"both": (.5, .5), "tail": (0., 0.), "post": (.5, 0.)}[history]
    scale = {"zero": 0., "one": 1., "base": 0., "fit": alpha}[correction]
    kwargs = dict(alpha=scale, strength=strength, beta=beta)
    rounds = rule["rounds"] if correction != "base" else 0
    args = (model.fitted, noise, model.moments)
    if rounds:
        return Readout(*args, **kwargs, rounds=rounds, damping=rule["damping"])
    return Reliable(*args, **kwargs)


def submit(device, rule, span, noise, rx, pilots, linear=False):
    if rx.shape != (len(rx), 1024) or pilots.shape != (len(rx), 224):
        raise ValueError("接收波形或更新导频形状异常")
    kind, correction, history = device
    clear = history == "reset"
    session = online(training(kind, span), rule, noise, correction=correction,
                     history="both" if clear else history)
    data = np.empty((1+int(linear), len(rx), 96), np.uint8)
    stats = np.zeros(len(rx), DTYPE)
    extra = np.zeros((len(rx), 3), dtype=float)
    for i, (y, p) in enumerate(zip(rx, pilots, strict=True)):
        if clear:
            session.reset()
        z, info = session.step(y, p)
        if z.shape != (768,) or not np.isfinite(z).all() or info["residual"] > 1.05e-5:
            raise ArithmeticError("检测或回归异常")
        data[0, i] = np.packbits(z > 0)
        if linear:
            ref = session.outputs[0] if isinstance(session, Readout) else z
            data[1, i] = np.packbits(ref > 0)
        for k in ("hz", "q2", "residual"):
            stats[k][i] = info[k]
        stats["beta"][i] = info["strength"]
        stats["reset"][i] = info["reset_probability"]
        extra[i] = (info["alpha"], len(info.get("gains", [0]))-1, info.get("gains", [0.])[0])
    return data, stats, extra
