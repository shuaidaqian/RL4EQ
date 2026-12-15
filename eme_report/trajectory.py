"""不产生新数据。按物理会话配对汇总，保留四档噪声的共享随机场关系。"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.stats import t
from numpy.lib.stride_tricks import sliding_window_view

from eme_bridge.replay import write_json
from eme_stress.run import DETAIL, verify
from eme_stress.wave import N
from measured_eme.observations import digest

BITS = 768
WINDOWS = dict(first=(0, 1), early=(1, 8), settled=(8, 24), late=(-16, None))


def read(path):
    plan = json.loads((path/"run.json").read_text(encoding="utf8"))["protocol"]
    verify(plan)
    audit = json.loads((path/"audit.json").read_text(encoding="utf8"))
    if (audit["status"]!="completed" or audit["frames_sha256"]!=digest(path/"frames.npz")
            or [a["seed"] for a in audit["runs"]]!=plan["seeds"]
            or [a["scene"] for a in audit["runs"]]!=plan["scenes"]):
        raise ValueError("档案顺序或摘要不一致")
    with np.load(path/"frames.npz", allow_pickle=False) as fp:
        data, hz = fp["data"], fp["offsets"]
    ns, na, nf = len(plan["seeds"]), len(plan["arms"]), plan["frames"]
    if data.shape!=(ns, 4, na, nf) or data.dtype!=DETAIL or hz.shape!=(ns, nf):
        raise ValueError("记录几何不一致")
    idx = list(plan["arms"]).index("online")
    actual = data["errors"] - data["errors"][:, :, idx:idx+1]
    if not np.array_equal(actual, data["arm_only"] - data["online_only"]):
        raise ValueError("配对不一致")
    if not all(np.isfinite(data[k]).all() for k in data.dtype.names) or not np.isfinite(hz).all():
        raise ValueError("记录包含无效数值")
    if (np.any(data["first"]>192) or np.any(data["first"]>data["errors"])
            or np.any(data["errors"]>BITS) or np.any(data["residual"]>1.05e-5)):
        raise ValueError("记录存在越界")
    return plan, data, hz, audit["runs"]


def paired(delta):
    """会话间离散度。开发期区间仅用于估算后续样本量。"""
    sample = np.asarray(delta, float)
    std = float(sample.std(ddof=1))
    center = float(sample.mean())
    radius = float(t.ppf(.975, len(sample)-1)*std/np.sqrt(len(sample)))
    return dict(mean=center, sd=std, interval=[center-radius, center+radius],
                wins=int((sample>0).sum()), ties=int((sample==0).sum()), losses=int((sample<0).sum()))


def first_lock(error):
    """16 帧观察窗内首个连续三帧均达到门限的区段起点，0 表示首个完整帧即开始。"""
    if len(error)!=16:
        raise ValueError("恢复观察不足十六个完整帧")
    ok = np.flatnonzero(sliding_window_view(np.abs(error)<=1.5, 3).all(axis=-1))
    return int(ok[0]) if ok.size else None


def event_rows(rows, hz, runs):
    out = []
    for session, ref, run in zip(rows, hz, runs, strict=True):
        err = session["errors"]
        drift = session["hz"]-ref
        for t0 in run["path"]["events"]:
            j = t0//N
            # 事件所在帧单列。即使变化恰在首个符号也从下一帧计时。
            lock = first_lock(drift[j+1:j+17])
            out.append(dict(seed=run["seed"], frame=j, offset=t0%N, recovery=lock,
                            before=float(err[j-8:j].mean()/BITS), event=float(err[j]/BITS),
                            after3=float(err[j+1:j+4].mean()/BITS), next8=float(err[j+4:j+12].mean()/BITS),
                            first_mae=float(abs(drift[j+1])), later_mae=float(abs(drift[j+4:j+12]).mean())))
    return out


def summarize_events(events):
    delay = [x["recovery"] for x in events if x["recovery"] is not None]
    keys = ("before", "event", "after3", "next8", "first_mae", "later_mae")
    return dict(count=len(events), censored=len(events)-len(delay), immediate=delay.count(0),
                median_observed=float(np.median(delay)) if delay else None,
                **{k: float(np.mean([r[k] for r in events])) for k in keys})


def aggregate(plan, data, hz, runs):
    report = []
    names = list(plan["arms"])
    for j, snr in enumerate(plan["snrs"]):
        byarm = data[:, j]["errors"].mean(axis=-1)/BITS
        for k, name in enumerate(names):
            part = data[:, j, k]
            err = part["errors"]
            events = event_rows(part, hz, runs)
            if not events:
                raise ValueError("缺少事件")
            win = {s: float(err[:, a:b].mean()/BITS) for s, (a, b) in WINDOWS.items()}
            worst = sliding_window_view(err, 10, axis=1).mean(-1).max(axis=1)/BITS
            # 末窗与首帧的差会受到当前衰落与变化影响，保留逐会话配对。
            own = paired((err[:, 0]-err[:, -16:].mean(1))/BITS)
            groups = {}
            for col in (1, 2):
                for value in sorted(set(scene[col] for scene in plan["scenes"])):
                    mask = np.array([scene[col]==value for scene in plan["scenes"]])
                    groups[str(value)] = float(err[mask].mean()/BITS)
            primary = byarm[:, names.index("half")]
            report.append(dict(snr=snr, arm=name, errors=int(err.sum()), bits=err.size*BITS,
                               ber=float(err.mean()/BITS), per_seed=byarm[:, k].tolist(), windows=win,
                               worst10_mean=float(worst.mean()), worst10_max=float(worst.max()),
                               own=own, minus_half=paired(byarm[:, k]-primary), groups=groups,
                               hz_mae=float(abs(part["hz"]-hz).mean()), events=summarize_events(events)))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan, data, hz, runs = read(args.folder)
    result = aggregate(plan, data, hz, runs)
    write_json(args.output, dict(experiment=plan["experiment"], results=result))


if __name__=="__main__":
    main()
