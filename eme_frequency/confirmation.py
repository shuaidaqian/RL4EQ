"""保持既有外部统计分层，对两个固定搜索网格做新随机场验证。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from hashlib import sha256
import json
import subprocess

import numpy as np
from scipy.stats import t

from eme_bridge.replay import git_head, write_json
from eme_sep16.experiment import assignments, generate, inputs, ROOT, N, DETAIL, digest
from eme_stress.run import finish
from evaluation.seed_registry import reserve_seeds
from measured_eme.blocks import Layout
from measured_eme.rates import acquisition_noise
from .grid import GridReceiver
from .replay import decode

PLAN = ROOT/"docs/protocols/eme_grid_confirm01.json"
LOCK = PLAN.with_suffix(".lock.json")


def seal():
    codes = inputs()
    for p in [PLAN, *sorted((ROOT/"eme_frequency").glob("*.py"))]:
        codes[p.relative_to(ROOT).as_posix()] = sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    return codes


def one(plan, seed, scene):
    x, clean, unit, hz, path = generate(seed, scene)
    layout = Layout.clusters(4)
    pilot = x[5:, layout.pilots].copy()
    first = np.flatnonzero(layout.data)<256
    data = np.zeros((4, 2, plan["frames"]), DETAIL)
    audit = []
    for j, db in enumerate(plan["snrs"]):
        y = clean+10**(-db/20.)*unit
        noise = acquisition_noise(x.ravel()[:2560], y.ravel()[:2560], 581)
        audit.append(dict(snr=db, estimated=noise, rx_hash=sha256(y.tobytes()).hexdigest()))
        dec = {}
        for arm, factor in plan["arms"].items():
            receiver = GridReceiver(50, noise, factor=factor, strength=plan["strength"])
            dec[arm] = decode(receiver, y[5:], pilot)
        truth = x[5:, layout.data]>0
        old = dec["coarse"][0]!=truth
        for k, (bits, stats) in enumerate(dec.values()):
            wrong = bits!=truth
            row = data[j, k]
            row["errors"] = wrong.sum(1)
            row["first"] = wrong[:, first].sum(1)
            # 沿用既有存储结构，online_only 在此专指仅粗网格错的位。
            row["online_only"] = (old & ~wrong).sum(1)
            row["arm_only"] = (wrong & ~old).sum(1)
            for key in ("ms", "hz", "q2", "residual"):
                row[key] = [d[key] for d in stats]
    return data, hz, dict(seed=seed, scene=scene, path=asdict(path), calibration=audit)


def waiting(errors, threshold):
    """最后一个可完整判定的起点为 13，未达标时保留大于该上限的评分。"""
    windows = np.asarray(errors).reshape(16, 5).mean(1)
    ok = np.lib.stride_tricks.sliding_window_view(windows<=threshold, 3).all(-1)
    return int(np.argmax(ok)) if ok.any() else 14


def paired(x, alpha):
    x = np.asarray(x, float)
    m = float(x.mean())
    lower = float(m-t.isf(alpha, len(x)-1)*x.std(ddof=1)/np.sqrt(len(x)))
    return dict(n=len(x), mean=m, lower=lower, supported=lower>0, improved=int((x>0).sum()),
                ties=int((x==0).sum()), worse=int((x<0).sum()), per_session=x.tolist())


def analyze(plan, data, hz, runs):
    if data.shape!=(32, 4, 2, 640) or hz.shape!=(32, 640) or data.dtype!=DETAIL:
        raise ValueError("会话数量或记录格式错误")
    if (not np.isfinite(hz).all() or any(not np.isfinite(data[k]).all() for k in DETAIL.names)
            or np.any(data["errors"]>768) or np.any(data["residual"]>1.05e-5)
            or not np.array_equal(data["errors"]-data["errors"][:, :, :1],
                                  data["arm_only"]-data["online_only"])):
        raise ValueError("逐帧校验不通过")
    errors = data["errors"]/768.
    freq = abs(data["hz"]-hz[:, None, None, :])
    events, delays = [], []
    for i, (run, (seed, scene)) in enumerate(zip(runs, assignments(plan), strict=True)):
        if run["seed"]!=seed or tuple(run["scene"])!=scene:
            raise ValueError("会话顺序错误")
        switches = run["path"]["events"]
        if len(switches)!={"fixed":0, "ramp":0, "step":1, "repeat":3}[scene[-1]]:
            raise ValueError("变化时刻数量错误")
        current = []
        for sample in switches:
            a = sample//N+1
            event = np.empty((4, 2, 3))
            for j in range(4):
                for k in range(2):
                    e = errors[i, j, k]
                    event[j, k] = (waiting(freq[i, j, k, a:a+80], plan["threshold"]),
                                   e[a:a+15].mean(), e[a+15:a+55].mean())
            events.append(event)
            current.append(float(np.mean(event[:, 0, 0]-event[:, 1, 0])))
        if current:
            delays.append(float(np.mean(current)))
    events = np.stack(events)
    diff = (errors[:, :, 0]-errors[:, :, 1]).mean((1, 2))
    primary = dict(ber=paired(diff, plan["alpha"]/2), wait=paired(delays, plan["alpha"]/2))
    desc = []
    for j, db in enumerate(plan["snrs"]):
        for k, arm in enumerate(plan["arms"]):
            e = errors[:, j, k]
            w, early, late = events[:, j, k].T
            desc.append(dict(snr=db, arm=arm, bits=e.size*768, errors=int(data["errors"][:, j, k].sum()),
                             ber=float(e.mean()), mae=float(freq[:, j, k].mean()), censored=int((w==14).sum()),
                             immediate=int((w==0).sum()), wait=float(w.mean()), events=len(w),
                             after3=float(early.mean()), next8=float(late.mean()),
                             median_ms=float(np.median(data["ms"][:, j, k])),
                             motion={kind: float(e[[r["scene"][-1]==kind for r in runs]].mean())
                                     for kind in plan["motions"]}))
    return dict(primary=primary, descriptive=desc)


def check(folder):
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    run = json.loads((folder/"run.json").read_text(encoding="utf8"))
    audit = json.loads((folder/"audit.json").read_text(encoding="utf8"))
    if (run["plan"]!=plan or run["inputs"]!=json.loads(LOCK.read_text(encoding="utf8"))
            or audit["sha256"]!=digest(folder/"frames.npz")):
        raise ValueError("实验归档校验失败")
    with np.load(folder/"frames.npz", allow_pickle=False) as fp:
        return analyze(plan, fp["data"], fp["offsets"], audit["sessions"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    codes = seal()
    if args.seal:
        write_json(LOCK, codes)
        return
    if json.loads(LOCK.read_text(encoding="utf8"))!=codes:
        raise ValueError("运行输入不匹配")
    paths = [*codes, LOCK.relative_to(ROOT).as_posix()]
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *paths], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *paths], cwd=ROOT, check=True)
    jobs = assignments(plan)
    name = plan["experiment"]
    folder = ROOT/"docs/results"/name
    if folder.exists():
        raise FileExistsError(folder)
    commit = git_head()
    reg = reserve_seeds(ROOT, experiment=name, seeds=plan["seeds"], purpose="confirmation",
                        details=dict(commit=commit, protocol=PLAN.name, lock=digest(LOCK)))
    try:
        folder.mkdir(parents=True)
        write_json(folder/"run.json", dict(commit=commit, plan=plan, inputs=codes))
        results = [None]*len(jobs)
        with ProcessPoolExecutor(3) as pool:
            tasks = {pool.submit(one, plan, *job): i for i, job in enumerate(jobs)}
            for n, task in enumerate(as_completed(tasks), 1):
                i = tasks[task]
                results[i] = task.result()
                print(n, len(jobs), jobs[i][0], flush=True)
        if seal()!=codes:
            raise RuntimeError("输入变化")
        data, hz, runs = zip(*results, strict=True)
        archive = folder/"frames.npz"
        np.savez_compressed(archive, data=np.stack(data), offsets=np.stack(hz))
        write_json(folder/"audit.json", dict(sha256=digest(archive), sessions=runs))
        write_json(folder/"summary.json", check(folder))
    except BaseException as exc:
        finish(reg, name, "failed", str(exc) or type(exc).__name__)
        raise
    finish(reg, name, "completed", "50 k 两网格、四档噪声，32 个新随机场，已完成逐帧配对校验。")


if __name__=="__main__":
    main()
