"""先合并同一复轨迹内的重复干预，再计算八个方向的条件证据。"""
import numpy as np
from scipy.stats import binom

from eme_chirp.extract import key
from eme_moments.experiment import digest, read
from eme_tracks.prepare import groups
from eme_validation.analysis import holm


def score(running, restarted, truth):
    labels = np.packbits(truth, axis=-1)
    a, b = running ^ labels, restarted ^ labels
    fields = [a, b, a & ~b, b & ~a]
    return np.stack([np.unpackbits(x, axis=-1).sum(-1, dtype=np.int16) for x in fields], axis=-1)


def analyze(folder, plan):
    data = []
    days = []
    for stamp in groups()["evaluation"]:
        stem = key(stamp)
        meta = read(folder / (stem+".json"))
        p = folder / (stem+".npz")
        if digest(p) != meta["sha256"]:
            raise ValueError("重启配对文件摘要不符")
        with np.load(p, allow_pickle=False) as f:
            a = f["errors"]
            if (a.shape != (4, 4, 18, 50, 4) or a.dtype != np.int16 or a.min() < 0 or a.max() > 768
                    or not np.array_equal(a[..., 0]-a[..., 1], a[..., 2]-a[..., 3])
                    or np.any(a[..., :2] < a[..., 2:])):
                raise ValueError("配对评分不符")
            data.append(a)
            days.append(stamp[:10])
    records = np.stack(data)
    profile = records[..., :2].mean((1, 3))/7.68
    daily = np.array(days)
    tests, curves = {}, {}
    early = slice(*plan["windows"]["early"])
    late = slice(*plan["windows"]["late"])
    for j, db in enumerate(plan["snrs"]):
        warm, cold = profile[:, j].transpose(2, 0, 1)
        gap = cold-warm
        bins = gap.mean(0).reshape(10, 5).mean(1)
        below = abs(bins) <= .1
        hits = np.flatnonzero(below[1:] & below[:-1])
        curves[str(db)] = dict(continuous=warm.mean(0).tolist(), restart=cold.mean(0).tolist(),
              gap=gap.mean(0).tolist(), gaps_by_five=bins.tolist(),
              first_two_ms=102.4*int(hits[0]) if hits.size else None,
              early_gap=float(gap[:, early].mean()), late_gap=float(gap[:, late].mean()),
              self_early=float(cold[:, early].mean()), self_late=float(cold[:, late].mean()))
        for name, series in [("self", cold), ("matched", gap)]:
            delta = series[:, early].mean(1)-series[:, late].mean(1)
            positive = int((delta > 0).sum())
            tests[f"{name}_{db}"] = dict(mean=float(delta.mean()), wins=positive,
                ties=int((delta == 0).sum()), paired=delta.tolist(), bound=float(binom.sf(positive-1, 12, .5)),
                days={d: float(delta[daily == d].mean()) for d in sorted(set(days))})
    if len(tests) != 8:
        raise ValueError("检验项不全")
    for v, p in zip(tests.values(), holm([t["bound"] for t in tests.values()]), strict=True):
        v["holm"] = float(p)
        v["supported"] = bool(min(v["days"].values()) > 0 and v["mean"] > 0 and p < .05)
    return dict(tests=tests, curves=curves, bits_per_arm=int(records[..., 0].size*768),
                records=groups()["evaluation"])
