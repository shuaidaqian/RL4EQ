"""长时间连续回放，工作进程只接受波形、估噪和已知导频。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from pathlib import Path

import numpy as np

from eme_bridge.replay import git_head, write_json
from eme_external.receiver import receiver
from eme_geometry.development import codes
from eme_moments.experiment import decode, digest, read, validate
from eme_native.build import LIBRARY
from eme_native.kernel import libraries
from eme_stockert.acquire import FRAME, HEADER, RATE, SPS, source
from eme_stockert.archive import ROOT, load
from eme_stockert.front import Front
from lunar_eq import Fitted, Receiver
from measured_eme.blocks import Layout


PLAN = ROOT / "docs/protocols/eme_stream01.json"
MODELS = ROOT / "docs/results/eme_export_dev01"
LAYOUT = Layout.clusters(4)


def manifest():
    out = codes(PLAN)
    paths = [Path(__file__), ROOT / "eme_external/receiver.py", ROOT / "lunar_eq/six.cpp"]
    for folder in ("lunar_eq", "eme_stockert"):
        paths.extend((ROOT / folder).glob("*.py"))
    for p in paths:
        out[p.relative_to(ROOT).as_posix()] = sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    for r in (10, 20, 40, 50):
        p = MODELS / f"r{r}.npz"
        out[p.relative_to(ROOT).as_posix()] = digest(p)
    return dict(sorted(out.items()))


def capture(front):
    y = np.empty((front.frames, FRAME), complex)
    pilots = np.empty((front.frames, 224), float)
    positions = LAYOUT.pilots
    for i in range(front.frames):
        t = HEADER + i * FRAME
        y[i] = front.block(t, FRAME) @ front.weights["both"] / front.scale["both"]
        pilots[i] = front.tx[SPS * (t + positions), 1].astype(float) / 32767.
    if not np.isin(pilots, [-1., 1.]).all() or not np.isfinite(y).all():
        raise ValueError("观测或导频无效")
    hashes = dict(receive_hash=sha256(y.tobytes()).hexdigest(),
                  pilot_hash=sha256(pilots.tobytes()).hexdigest(), noise=front.noise["both"])
    return y, pilots, hashes


def checked(front, session, plan):
    y, pilots, hashes = capture(front)
    old = read(ROOT / "docs/results" / plan["source"] / session / "capture.json")
    if any(old[key] != value for key, value in hashes.items()):
        raise ValueError("复用信号、导频或噪声与已归档的版本不符")
    return y, pilots, hashes


def worker(opts, y, pilots, noise):
    fitted = Fitted.load(MODELS / "r50.npz")
    if opts.get("export"):
        dev = Receiver(fitted, noise, native=True)
    else:
        dev = receiver(50, noise, fitted.span_hz, fitted.rank, opts)
    z, d = decode(dev, y, pilots)
    d["beta"] = dev.refiner.strength
    return z, d


def score(front, predictions):
    truth = np.empty((front.frames, 768), bool)
    for i in range(front.frames):
        t = HEADER + i * FRAME
        truth[i] = source(front.tx, t, t+FRAME)[LAYOUT.data] > 0
    base = predictions["geometry"][0] != truth
    for z, detail in predictions.values():
        wrong = z != truth
        detail["errors"] = wrong.sum(1)
        detail["first"] = wrong[:, :192].sum(1)
        detail["ref_only"] = (base & ~wrong).sum(1)
        detail["arm_only"] = (wrong & ~base).sum(1)
    data = np.stack([d for _, d in predictions.values()])
    validate(data)
    return data


def summarize(plan, data):
    validate(data)
    if len(data) != len(plan["arms"]):
        raise ValueError("对照数目异常")
    out = {}
    for d, (name, opts) in zip(data, plan["arms"].items(), strict=True):
        if not np.all(d["beta"] == opts.get("strength", .5)):
            raise ValueError("端点强度异常")
        diff = d["arm_only"] - d["ref_only"]
        if name in ("geometry", "matched") and (d["arm_only"].any() or d["ref_only"].any()):
            raise ArithmeticError("导出模型与开发实现的判决不符")
        if name in ("local", "online", "light", "full") and (d["arm_only"][0] or d["ref_only"][0]):
            raise ArithmeticError("首帧历史隔离异常")
        if name in ("post", "online", "light", "full", "matched"):
            np.testing.assert_allclose(d["hz"], data[0]["hz"], atol=1e-8, rtol=1e-9)
        e = d["errors"].astype(int)
        segment = np.arange(len(e)) * FRAME // (5 * RATE)
        roll = np.convolve(e, np.ones(50, int), "valid")
        out[name] = dict(bits=len(e)*768, errors=int(e.sum()), ber=float(e.mean()/768),
                         saved=int(diff.sum()), wins=int((diff > 0).sum()), losses=int((diff < 0).sum()),
                         ref_only=int(d["ref_only"].sum()), arm_only=int(d["arm_only"].sum()),
                         first=int(e[0]), early=float(e[:5].mean()/768), last=float(e[-5:].mean()/768),
                         worst=float(roll.max()/(50*768)), worst_start=int(roll.argmax()),
                         windows=[dict(frames=int((segment == i).sum()), errors=int(e[segment == i].sum()),
                                       saved=int(diff[segment == i].sum())) for i in np.unique(segment)])
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read(PLAN)
    archives = {x["id"]: x for x in load()}
    out = args.output
    out.mkdir(parents=True)
    inputs = manifest()
    fft = Path(libraries()[0]._name)
    write_json(out / "run.json", dict(inputs=inputs, plan=plan, commit=git_head(), workers=args.workers,
                                      binaries={p.name: digest(p) for p in (LIBRARY, fft)}))
    summary = {}
    with ProcessPoolExecutor(args.workers) as pool:
        for session, n in zip(plan["sessions"], plan["expected_frames"], strict=True):
            front = Front(archives[session])
            if front.frames != n:
                raise ValueError("记录长度变化")
            y, pilots, meta = checked(front, session, plan)
            jobs = {k: pool.submit(worker, opts, y, pilots, meta["noise"]) for k, opts in plan["arms"].items()}
            preds = {}
            for name, job in jobs.items():
                preds[name] = job.result()
                print(session, name, "判决完成", flush=True)
            data = score(front, preds)
            path = out / f"{session}.npz"
            np.savez_compressed(path, data=data)
            summary[session] = dict(capture=meta, sha256=digest(path), arms=summarize(plan, data))
    if manifest() != inputs:
        raise ValueError("输入已改变")
    write_json(out / "summary.json", summary)


if __name__ == "__main__":
    main()
