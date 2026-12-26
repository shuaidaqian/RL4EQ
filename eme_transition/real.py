"""把五日开发接收机原样用于六段真实 BPSK。仅在全部工作进程交卷后取数据位置计分。"""
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256

import numpy as np

from eme_geometry.law import width
from eme_stockert.acquire import FRAME, HEADER, source
from eme_stockert.archive import load
from eme_stockert.front import Front
from eme_stream.replay import capture, LAYOUT
from eme_validation.run import git_head
from .benchmark import ROOT, PLAN, POLICY, RULE, LOCK, work, manifest, verify_git, digest, read, write_json
from .train import paired, validate


OUT = ROOT/"docs/results/eme_transition_real01"
OLD = ROOT/"docs/results/eme_calibrated_real01"


def judge(front, outputs, arms):
    truth = np.empty((front.frames, 768))
    for i in range(front.frames):
        t = HEADER+i*FRAME
        truth[i] = source(front.tx, t, t+FRAME)[LAYOUT.data]
    return paired(outputs, [k for k, _ in arms], truth)


def replay(pool, front, span, arms, policy, past):
    waves, pilots, hashes = capture(front)
    if any(past[k] != v for k, v in hashes.items()) or len(waves) != past["frames"]:
        raise ValueError("原始录波、导频或估噪不一致")
    jobs = [pool.submit(work, kind, span, read(RULE), hashes["noise"], (method, policy), waves, pilots)
            for kind, method in arms]
    outputs = [j.result() for j in jobs]
    return judge(front, outputs, arms), hashes


def check_original(session, past, a):
    old = OLD/(session+".npz")
    if digest(old) != past["sha256"]:
        raise ValueError("旧逐帧记录摘要错")
    names = read(OLD/"run.json")["arms"]
    for i, k in [(1, "calibrated"), (7, "local")]:
        with np.load(old, allow_pickle=False) as f:
            ref = f["data"][names.index(k)]
        for field in ("errors", "first", "hz"):
            if not np.allclose(ref[field], a[i][field], rtol=0, atol=1.e-10):
                raise ArithmeticError("既有同波形对照未复现")


def main():
    inputs = manifest()
    if inputs != read(LOCK):
        raise ValueError("五日比较代码或权重已变")
    for p in (ROOT/"eme_transition/real.py", ROOT/"eme_stream/replay.py", OLD/"run.json",
              OLD/"summary.json", ROOT/"data/eme/camras/stockert.json"):
        inputs[p.relative_to(ROOT).as_posix()] = sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest()
    verify_git([*inputs, LOCK.relative_to(ROOT).as_posix()])
    arms = read(PLAN)["arms"]
    lookup = {r["id"]: r for r in load()}
    history = read(OLD/"summary.json")
    if set(lookup) != set(history) or len(lookup) != 6:
        raise ValueError("实录缺失")
    span = width("stockert_bpsk")
    policy = {k: read(POLICY)["policy"][k] for k in ("discount","centers")}
    run = dict(inputs=inputs, arms=arms, span=span, policy=policy, purpose="retrospective")
    OUT.mkdir(exist_ok=True)
    if not (OUT/"run.json").exists():
        write_json(OUT/"run.json", dict(**run, commit=git_head()))
    if any(read(OUT/"run.json")[k] != v for k,v in run.items()):
        raise ValueError("与启动时协议不符")
    rows = {}
    with ProcessPoolExecutor(4) as pool:
        for session, past in history.items():
            dest = OUT/(session+".npz")
            if not dest.exists():
                a, hashes = replay(pool, Front(lookup[session]), span, arms, policy, past)
                check_original(session, past, a)
                with dest.open("xb") as f:
                    np.savez_compressed(f, data=a)
            with np.load(dest, allow_pickle=False) as f:
                a = f["data"]
            validate(a)
            check_original(session, past, a)
            rows[session] = {k: past[k] for k in ("receive_hash", "pilot_hash", "noise", "frames")}
            rows[session].update(sha256=digest(dest), errors=a["errors"].sum(1).tolist())
            print(session, rows[session]["errors"], flush=True)
    write_json(OUT/"summary.json", rows)


if __name__ == "__main__":
    main()
