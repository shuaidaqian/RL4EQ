"""仅从归档数据计算九个预先指定的场间配对差。"""
import numpy as np

from eme_frequency.confirmation import paired
from eme_predict.experiment import analyze as metrics, load_rate, windows, span


def analyze(plan, folder):
    data, _, sessions = load_rate(plan, folder, 50)
    if any(x["span"] != span(x["scene"][1]) or x["rank"] != 2 for x in sessions):
        raise ValueError("几何或时间维数不符")
    names = list(plan["arms"])
    ix = names.index
    e = data["errors"]/768.
    b = ix("combine")
    for key in ("post", "online", "local"):
        if not np.array_equal(e[:, :, ix(key), 0], e[:, :, b, 0]):
            raise ValueError("相同首帧设置的错误数不符")
    events = windows(50, e, sessions)[..., 0]
    count = len(plan["contrasts"]) + len(plan["snrs"])
    alpha = plan["alpha"]/count
    primary = {}
    for a, c, period in plan["contrasts"]:
        part = {"all":e.mean(-1), "early_switch":events}[period]
        delta = part[:, :, ix(a)] - part[:, :, ix(c)]
        primary[f"{a}-{c}-{period}"] = dict(**paired(delta.mean(1), alpha), snr=delta.mean(0).tolist())
    k, n = plan["early_window"], plan["late_window"]
    summary = {}
    for i, db in enumerate(plan["snrs"]):
        z = e[:, i, b]
        delta = z[:, :k].mean(1) - z[:, -n:].mean(1)
        primary[f"own-{db}"] = paired(delta, alpha)
        summary[str(db)] = dict(
            first=float(z[:, :k].mean()), last=float(z[:, -n:].mean()),
            startup=z[:, :80].reshape(len(z), 16, 5).mean((0, 2)).tolist(),
            history=(e[:, i, ix("local")] - z).reshape(len(z), 8, -1).mean((0, 2)).tolist(),
            history_first=float((e[:, i, ix("local"), :k] - z[:, :k]).mean()),
            history_last=float((e[:, i, ix("local"), -n:] - z[:, -n:]).mean()))
    by_motion = {m:dict(zip(names, e[[s["scene"][3] == m for s in sessions]].mean((0, 1, 3)).tolist(),
                            strict=True)) for m in plan["motions"]}
    return dict(alpha=alpha, primary=primary, time=summary, by_motion=by_motion,
                arms=metrics(plan, folder, 50))
