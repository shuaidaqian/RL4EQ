"""以预定复轨迹为条件，合并同一记录的两次合成刺激。"""
import numpy as np
from scipy.stats import binom

from eme_chirp.extract import key
from eme_moments.experiment import digest, read, validate
from eme_tracks.prepare import groups


def labels(plan):
    return list(plan["devices"])+list(plan["linear"].values())


def holm(values):
    p = np.array(values)
    order = np.argsort(p, kind="stable")
    adj = np.empty_like(p, dtype=float)
    adj[order] = np.minimum(1., np.maximum.accumulate(p[order]*np.arange(len(p), 0, -1)))
    return adj


def inference(contrasts):
    days = np.array([s[:10] for s in groups()["evaluation"]])
    rows = {}
    if len(contrasts) != 9:
        raise ValueError("方向检验家族不完整")
    for name, values in contrasts.items():
        if values.shape != (12,) or not np.isfinite(values).all():
            raise ValueError("需要 12 个逐轨迹差值")
        wins = int(np.sum(values > 0))
        daily = {day: float(values[days == day].mean()) for day in sorted(set(days.tolist()))}
        rows[name] = dict(mean=float(values.mean()), wins=wins, ties=int(np.sum(values == 0)),
                          days=daily, paired=values.tolist(), bound=float(binom.sf(wins-1, 12, .5)))
    adjusted = holm([r["bound"] for r in rows.values()])
    for r, p in zip(rows.values(), adjusted, strict=True):
        r["holm"] = float(p)
        r["supported"] = bool(r["mean"] > 0 and min(r["days"].values()) > 0 and p < .05)
    return rows


def load(folder, plan):
    meta = read(folder / "audit.json")
    a, b = [], []
    for stamp in groups()["evaluation"]:
        path = folder / (key(stamp)+".npz")
        if digest(path) != meta[stamp]["sha256"]:
            raise ValueError("逐帧归档摘要改变")
        with np.load(path, allow_pickle=False) as z:
            x, y = z["natural"], z["shock"]
            if (x.shape != (2, 4, len(labels(plan)), 1000) or y.shape != (2, 4, 2, 580)
                    or not np.isfinite(z["extra"]).all()):
                raise ValueError("判决记录维度或诊断无效")
            validate(x)
            validate(y)
            for i, name in enumerate(plan["shock"]):
                ref = x[:, :, labels(plan).index(name)]
                if not np.array_equal(ref["errors"][..., :499], y[:, :, i]["errors"][..., :499]):
                    raise ValueError("人工阶跃前的错误数不同")
            a.append(x["errors"])
            b.append(y["errors"])
    return np.stack(a), np.stack(b)


def analyze(folder, plan):
    x, y = load(folder, plan)
    arms = labels(plan)
    v, w = x.mean(axis=1)/7.68, y.mean(axis=1)/7.68
    first = plan["event_frame"] + 1
    tests = {}
    for label, left, right, metric in plan["comparisons"]:
        data, names = (v, arms) if metric == "all" else (w[..., first:first+15], plan["shock"])
        tests[label] = (data[:, :, names.index(left)]-data[:, :, names.index(right)]).mean((1, 2))
    for i, db in enumerate(plan["snrs"]):
        a = v[:, i, arms.index("calibrated")]
        tests[f"startup_{db}"] = a[:, :5].mean(-1)-a[:, -80:].mean(-1)
    results = {}
    for j, name in enumerate(arms):
        a = v[:, :, j]
        results[name] = dict(errors=int(x[:, :, :, j].sum()), ber=float(a.mean()),
            snrs=a.mean((0, 2)).tolist(), records=a.mean((1, 2)).tolist(),
            first=a[:, :, :5].mean((0, 2)).tolist(), late=a[:, :, -80:].mean((0, 2)).tolist(),
            windows=a.mean(0).reshape(4, 200, 5).mean(2).tolist())
    shock = {}
    for i, name in enumerate(plan["shock"]):
        a, b = w[:, :, i, first:], v[:, :, arms.index(name), first:first+80]
        shock[name] = dict(shock=float(a[:, :, :15].mean()), natural=float(b[:, :, :15].mean()),
                           excess=(a-b).mean((0, 1)).tolist(),
                           last=float((a-b)[:, :, -30:].mean()))
    return dict(arms=results, shock=shock, comparisons=inference(tests),
                bits_per_arm=int(x.size//len(arms)*768), records=groups()["evaluation"])
