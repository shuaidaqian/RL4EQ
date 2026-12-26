"""固定轨迹条件下的成对检验。按日期、档位和启动时间窗分别报告。"""
from collections import Counter

import numpy as np
from scipy.stats import binom

from eme_validation.analysis import holm
from eme_moments.experiment import validate, digest, read
from eme_learned.calibrate import index

WINDOWS = [(0, 1), (1, 8), (8, 100), (100, 500), (500, 1000)]


def checks(a, noise, plan, policy):
    if a.shape != (len(plan["snrs"]), len(plan["arms"]), plan["frames"]):
        raise ValueError("缺少档位、接收机或帧")
    validate(a)
    if noise.shape != (len(plan["snrs"]),):
        raise ValueError("捕获噪声缺失")
    slots = index(noise, policy["centers"])
    for j, (kind, method) in enumerate(plan["arms"]):
        if method in ("edge", "reset", "half"):
            expected = np.full(len(noise), .5)
        else:
            rule = kind if method == "individual" else "shared"
            expected = np.asarray(policy["discount"][rule])[slots]
        if not np.all(a["beta"][:, j] == expected[:, None]):
            raise ValueError("折扣分档不一致")
        if kind == "track" and any(a[field][:, j, 0].any() for field in ("arm_only", "ref_only")):
            raise ValueError("同先验首帧不一致")
    for i, j in ((0, 3), (1, 2), (4, 5)):
        same = a["beta"][:, i, 0] == a["beta"][:, j, 0]
        if not np.array_equal(a[same, i], a[same, j]):
            raise ValueError("相同配置重复运行不一致")


def contrast(errors, dates, tests, frames):
    scale = frames*768
    results = {}
    for name, (left, right) in tests.items():
        d = errors[:, :, left]-errors[:, :, right]
        per = d.sum(1)
        n = len(per)
        wins = int((per > 0).sum())
        daily = {s: float(d[dates==s].mean()/scale) for s in sorted(set(dates.tolist()))}
        row = dict(positive=wins, negative=int((per < 0).sum()), ties=int((per == 0).sum()),
                   decrease=int(per.sum()), difference=float(d.mean()/scale),
                   day_equal=float(np.mean(list(daily.values()))), by_date=daily,
                   by_snr=(d.mean(0)/scale).tolist(), won_cells=int((d>0).sum()),
                   lost_cells=int((d<0).sum()), ties_cells=int((d==0).sum()),
                   p_bound=float(binom.sf(wins-1, n, .5)))
        results[name] = row
    adjusted = holm([r["p_bound"] for r in results.values()])
    for r, adj in zip(results.values(), adjusted, strict=True):
        r["holm"] = float(adj)
        r["supported"] = bool(adj < .05 and r["difference"] > 0 and min(r["by_date"].values()) > 0)
    return results


def summarize(folder, plan, policy):
    stored = read(folder/"bank.json")["rows"]
    dates = np.array([s[:8] for s in sorted(stored)])
    if dict(Counter(dates)) != plan["dates"] or len(plan["tests"]) != 12:
        raise ValueError("分组或方向未按预定方案完成")
    if [stored[n]["seed"] for n in sorted(stored)] != plan["seeds"]:
        raise ValueError("刺激编号不符")
    errors, windows, rows = [], [], {}
    for name in sorted(stored):
        path = folder/(name+".npz")
        with np.load(path, allow_pickle=False) as f:
            a, noise = f["data"], f["noise"]
        checks(a, noise, plan, policy)
        e = a["errors"].astype(np.int64)
        errors.append(e.sum(-1))
        windows.append(np.stack([e[..., lo:hi].mean(-1)/768 for lo, hi in WINDOWS]))
        rows[name] = dict(sha256=digest(path), noise=noise.tolist(), errors=errors[-1].tolist())
    err = np.stack(errors)
    rates = err/(768*plan["frames"])
    daily = {s: rates[dates == s].mean((0, 1)).tolist() for s in plan["dates"]}
    return dict(rows=rows, total_errors=err.sum((0, 1)).tolist(),
                bits=int(768*plan["frames"]*err.shape[0]*err.shape[1]),
                ber=rates.mean((0, 1)).tolist(), by_date=daily, by_snr=rates.mean(0).tolist(),
                day_equal=np.mean(list(daily.values()), axis=0).tolist(),
                windows=np.mean(windows, axis=0).tolist(),
                comparisons=contrast(err, dates, plan["tests"], plan["frames"]))
