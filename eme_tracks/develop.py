"""开发专用。回读相同的已归档刺激和真实 BPSK 录波，按采集记录配对。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_chirp.extract import key
from eme_chirp.geometry import OUTPUT
from eme_direct.receiver import build
from eme_geometry.law import width
from eme_moments.experiment import decode, validate
from eme_predict.experiment import LAYOUT, acquisition_noise, score
from eme_stockert.acquire import FRAME, HEADER, source
from eme_stockert.archive import load
from eme_stockert.front import Front
from eme_stream.replay import capture, checked
from .train import EXPORT, ROOT, digest, fit, git_head, read, verify_git, write_json

PLAN = ROOT / "docs/protocols/eme_tracks_dev01.json"


def receiver(name, span, noise):
    if name in ("combine", "hand"):
        return build(span, noise, dict(moment=True, hand=name == "hand"))
    return fit(span, name).receiver(noise, method="combine", native=True)


def submit(name, span, noise, rx, pilots):
    dev = receiver(name, span, noise)
    return decode(dev, rx, pilots)


def paired(pool, worker, arms, span, noise, rx, pilots):
    futures = [pool.submit(worker, name, span, noise, rx, pilots) for name in arms]
    return [f.result() for f in futures]


def real(pool, worker, plan):
    sessions = {s["id"]: s for s in load()}
    archive = read(ROOT / "docs/protocols/eme_stream01.json")
    for name in plan["recordings"]:
        front = Front(sessions[name])
        if name in archive["sessions"]:
            rx, pilots, audit = checked(front, name, archive)
        else:
            rx, pilots, audit = capture(front)
        span = width("stockert_bpsk")
        pred = paired(pool, worker, plan["arms"], span, audit["noise"], rx, pilots)
        truth = np.empty((len(rx), 768), bool)
        for i in range(len(rx)):
            t = HEADER+i*FRAME
            truth[i] = source(front.tx, t, t+FRAME)[LAYOUT.data] > 0
        yield name, score(pred, truth), dict(audit, span=span)


def old(pool, worker, plan):
    inputs = ROOT / "artifacts" / plan["replay"]
    archive = ROOT / "docs/results" / plan["replay"]
    cfg = read(ROOT / "docs/protocols" / (plan["replay"]+".json"))
    old_arms = list(cfg["arms"])
    for stamp, info in read(archive / "audit.json").items():
        span = read(OUTPUT)["configs"][stamp]["span_hz"]
        trial = info["trials"][0]
        path = inputs / (str(trial["seed"])+".npz")
        if digest(path) != trial["stimulus"]:
            raise ValueError("旧刺激摘要不同")
        with np.load(path, allow_pickle=False) as f:
            x, clean, noise = f["tx"], f["signal"], f["noise"]
        n = plan["frames"]
        block = cfg["acquisition"]
        frames = x.reshape(-1, FRAME)[block:block+n]
        pilots = frames[:, LAYOUT.pilots].copy()
        with np.load(archive / (key(stamp)+".npz"), allow_pickle=False) as f:
            former = f["data"][0]
        details = []
        for db in plan["snrs"]:
            i = cfg["snrs"].index(db)
            original = trial["snrs"][i]
            y = clean + 10**(-db/20.)*noise
            estimate = acquisition_noise(x[:2560], y[:2560], 581)
            rx = y.reshape(-1, FRAME)[block:]
            if (estimate != original["noise"] or sha256(rx.tobytes()).hexdigest() != original["hashes"][0]
                    or original["snr"] != db or len(rx) < n):
                raise ValueError("输入与原归档不一致")
            pred = paired(pool, worker, plan["arms"], span, estimate, rx[:n], pilots)
            result = score(pred, frames[:, LAYOUT.data] > 0)
            for arm in ("combine", "hand"):
                if arm in plan["arms"]:
                    a = result[plan["arms"].index(arm)]["errors"]
                    b = former[i, 0, old_arms.index(arm), :n]["errors"]
                    if not np.array_equal(a, b):
                        raise ArithmeticError("重算逐帧错误数与原归档不同")
            print(stamp, db, result["errors"].sum(-1), flush=True)
            details.append(result)
        yield key(stamp), np.stack(details), dict(span=span, source=trial["stimulus"])


def execute(protocol, worker, paths, workers, output=None):
    plan = read(protocol)
    paths = [protocol, EXPORT, EXPORT.with_name("training.json"), ROOT / "eme_tracks/train.py",
             ROOT / "eme_tracks/develop.py", *paths]
    inputs = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    verify_git(list(inputs))
    folder = output or ROOT / "docs/results" / plan["experiment"]
    folder.mkdir(parents=True)
    write_json(folder / "run.json", dict(commit=git_head(), plan=plan, inputs=inputs))
    summary = {}
    with ProcessPoolExecutor(workers) as pool:
        for dataset in (real, old):
            summary[dataset.__name__] = rows = {}
            for name, data, audit in dataset(pool, worker, plan):
                validate(data)
                path = folder / (name+".npz")
                with path.open("xb") as f:
                    np.savez_compressed(f, data=data)
                rows[name] = dict(audit, sha256=digest(path), errors=data["errors"].sum(-1).tolist(),
                                  frames=data.shape[-1])
                print(name, "完成", data["errors"].reshape(-1, len(plan["arms"]), data.shape[-1]).sum((0, 2)), flush=True)
    if any(digest(ROOT / k) != v for k, v in inputs.items()):
        raise ValueError("程序或参数变动")
    write_json(folder / "summary.json", summary)


if __name__ == "__main__":
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    execute(PLAN, submit, [], args.workers, args.output)
