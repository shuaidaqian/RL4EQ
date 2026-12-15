"""按预登记的四个主要对照和完整会话进行分析，原始统计只读。"""
import argparse
import json
from pathlib import Path

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.stats import t

from eme_report.trajectory import first_lock, paired, summarize_events
from eme_bridge.replay import write_json
from .experiment import PLAN, LOCK, DETAIL, N, assignments, digest


def read_rate(folder, plan, rate):
    here = folder/f"r{rate}"
    audit = json.loads((here/"audit.json").read_text(encoding="utf8"))
    jobs = [(seed, scene) for seed, scene in assignments(plan) if scene[0]==rate]
    runs = audit["runs"]
    data, hz = [], []
    for info, (seed, scene) in zip(runs, jobs, strict=True):
        file = here/f"{seed}.npz"
        if (info["seed"]!=seed or tuple(info["scene"])!=scene or digest(file)!=info["sha256"]
                or [row["snr"] for row in info["calibration"]]!=plan["snrs"]):
            raise ValueError("外部会话审计失败")
        with np.load(file, allow_pickle=False) as archive:
            data.append(archive["data"])
            hz.append(archive["offsets"])
    data, hz = np.stack(data), np.stack(hz)
    names = list(plan["arms"])
    if (data.dtype!=DETAIL or data.shape!=(len(jobs), 4, len(names), 128*(rate//10))
            or hz.shape!=(len(jobs), data.shape[-1])):
        raise ValueError("外部会话几何不一致")
    if (not all(np.isfinite(data[k]).all() for k in DETAIL.names) or not np.isfinite(hz).all()
            or np.any(data["residual"]>1.05e-5) or np.any(data["first"]>192)
            or np.any(data["errors"]>768) or np.any(data["first"]>data["errors"])):
        raise ValueError("逐帧统计越界")
    idx = names.index("online")
    actual = data["errors"]-data["errors"][:, :, idx:idx+1]
    if not np.array_equal(actual, data["arm_only"]-data["online_only"]):
        raise ValueError("误码差与不一致位计数不符")
    for k in ("local", "half"):
        part = data[:, :, names.index(k), 0]
        if np.any(part["arm_only"]+part["online_only"]):
            raise ValueError("首帧有无历史的分支应逐位一致")
    return data, hz, runs


def primary(plan, rate, data):
    """每个独立会话仅贡献一个四档均值。四个单侧比较共同控制名义错误率。"""
    names = list(plan["arms"])
    means = data["errors"].mean(axis=(1, 3))/768
    prob = plan["alpha"]/(len(plan["rates"])*len(plan["hypotheses"]))
    n = len(means)
    out = []
    for name in plan["hypotheses"]:
        delta = means[:, names.index(name)]-means[:, names.index("half")]
        lower = float(delta.mean()-t.ppf(1.-prob, n-1)*delta.std(ddof=1)/np.sqrt(n))
        out.append(dict(rate=rate, control=name, count=n, alpha=prob, lower=lower,
                        margin=plan["margin"], passed=bool(lower>plan["margin"]),
                        per_session=delta.tolist(), **paired(delta)))
    return out


def events(part, hz, runs, scale):
    records = []
    for session, reference, run in zip(part, hz, runs, strict=True):
        ber = session["errors"]/768.
        err = abs(session["hz"]-reference)
        for sample in run["path"]["events"]:
            i = sample//N
            start = i+1
            freq = err[start:start+16*scale].reshape(16, scale).mean(1)
            records.append(dict(before=float(ber[i-8*scale:i].mean()), event=float(ber[i]),
                                after3=float(ber[start:start+3*scale].mean()),
                                next8=float(ber[start+3*scale:start+11*scale].mean()),
                                first_mae=float(freq[0]), later_mae=float(freq[3:11].mean()),
                                recovery=first_lock(freq)))
    return summarize_events(records)


def describe(plan, rate, data, hz, runs):
    scale = rate//10
    labels = list(plan["arms"])
    table = []
    scenes = [r["scene"] for r in runs]
    for j, snr in enumerate(plan["snrs"]):
        ref = data["errors"][:, j, labels.index("half")].mean(1)/768
        for k, name in enumerate(labels):
            part = data[:, j, k]
            samples = part["errors"]/768.
            own = samples[:, 0]-samples[:, -16*scale:].mean(1)
            worst = sliding_window_view(samples, 10*scale, axis=1).mean(2).max(1)
            groups = {}
            for col in [1, 2, 3]:
                for label in sorted(set(r[col] for r in scenes)):
                    mask = [scene[col]==label for scene in scenes]
                    groups[str(label)] = float(samples[mask].mean())
            table.append(dict(rate=rate, snr=snr, arm=name, bits=part.size*768,
                errors=int(part["errors"].sum()), ber=float(samples.mean()),
                first=float(samples[:, 0].mean()), first102=float(samples[:, :scale].mean()),
                stable=float(samples[:, 8*scale:24*scale].mean()), late=float(samples[:, -16*scale:].mean()),
                own=paired(own), worst10_mean=float(worst.mean()), worst10_max=float(worst.max()),
                hz_mae=float(abs(part["hz"]-hz).mean()), minus_half=paired(samples.mean(1)-ref),
                events=events(part, hz, runs, scale), groups=groups))
    return table


def analyze(folder):
    run = json.loads((folder/"run.json").read_text(encoding="utf8"))
    done = json.loads((folder/"complete.json").read_text(encoding="utf8"))
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    if (run["protocol"]!=plan or done!={"status": "completed", "sessions": len(plan["seeds"])}
            or run["lock"]!=sha256_lock()):
        raise ValueError("实验未完成或登记不一致")
    tests, tables = [], []
    for rate in plan["rates"]:
        data, hz, records = read_rate(folder, plan, rate)
        tests.extend(primary(plan, rate, data))
        tables.extend(describe(plan, rate, data, hz, records))
    return dict(primary=tests, descriptive=tables)


def sha256_lock():
    from hashlib import sha256
    return sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    write_json(args.output, analyze(args.folder))
