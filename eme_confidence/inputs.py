"""为训练集一次性生成虚拟数据，保存摘要并在评分前检查。"""
from hashlib import sha256
from pathlib import Path

import numpy as np

from eme_chirp.extract import key
from eme_direct.run import (ROOT, LAYOUT, acquisition_noise, digest, finish, generate, git_head,
                            read, reserve_seeds, verify_git, write_json)
from eme_tracks.prepare import groups

PLAN = ROOT / "docs/protocols/eme_confidence_train01.json"
LOCK = PLAN.with_suffix(".lock.json")
DATA = ROOT / "docs/results/eme_tracks_train01/summary.json"
NAME = PLAN.stem
FOLDER = ROOT / "docs/results" / NAME
STORE = ROOT / "artifacts" / NAME


def inputs():
    files = [PLAN, DATA, ROOT / "docs/protocols/eme_tracks01.json", Path(__file__).resolve(),
             ROOT / "eme_tracks/prepare.py", ROOT / "eme_direct/run.py", ROOT / "eme_chirp/replay.py",
             ROOT / "eme_chirp/source.py", ROOT / "measured_eme/rates.py"]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in files}


def assignment():
    plan, meta = read(PLAN), read(DATA)
    if plan["experiment"] != NAME or plan["trajectories"] != DATA.parent.name:
        raise ValueError("训练输入标识不一致")
    stamps = groups()["training"]
    if sorted(plan["fit_indexes"]+plan["check_indexes"]) != list(range(len(stamps))):
        raise ValueError("训练分组冲突")
    for t, seed in zip(stamps, plan["seeds"], strict=True):
        row = meta["records"][t]
        path = ROOT / "artifacts" / plan["trajectories"] / (key(t)+".npy")
        if digest(path) != row["trajectory_sha256"] or not t.startswith("2025-09-10T"):
            raise ValueError("训练轨迹与清单不符")
        yield t, seed, row["geo"]["span_hz"], path


def waveform(path, audit):
    if digest(path) != audit["sha256"]:
        raise ValueError("训练样本摘要不匹配")
    with np.load(path, allow_pickle=False) as f:
        tx, signal, noise = f["tx"], f["signal"], f["noise"]
    plan = read(PLAN)
    x = tx.reshape(-1, 1024)[plan["acquisition"]:]
    pilots = x[:, LAYOUT.pilots].copy()
    for db in plan["snrs"]:
        y = signal + 10**(-db/20.)*noise
        estimate = acquisition_noise(tx[:2560], y[:2560], 581)
        frames = y.reshape(-1, 1024)[plan["acquisition"]:]
        yield db, frames, pilots, estimate, x


def generate_bank():
    plan = read(PLAN)
    if inputs() != read(LOCK) or STORE.exists() or FOLDER.exists():
        raise RuntimeError("输入与封存不一致或输出已存在")
    pairs = list(assignment())
    verify_git([*inputs(), LOCK.relative_to(ROOT).as_posix()])
    registry = reserve_seeds(ROOT, experiment=NAME, seeds=plan["seeds"], purpose=plan["purpose"],
                             details=dict(commit=git_head(), protocol=PLAN.name, lock=digest(LOCK)))
    try:
        FOLDER.mkdir(parents=True)
        STORE.mkdir(parents=True)
        write_json(FOLDER / "run.json", dict(plan=plan, inputs=inputs(), commit=git_head()))
        records = {}
        for stamp, seed, span, path in pairs:
            tx, y, noise = generate(plan, seed, np.load(path, allow_pickle=False))
            dest = STORE / f"{seed}.npz"
            with dest.open("xb") as f:
                np.savez(f, tx=tx, signal=y, noise=noise)
            records[stamp] = dict(seed=seed, span=span, sha256=digest(dest), source=digest(path),
                                  signal_power=float(np.mean(abs(y)**2)))
            print(stamp, seed, flush=True)
        if inputs() != read(LOCK):
            raise RuntimeError("生成期间输入改变")
        write_json(FOLDER / "summary.json", records)
    except BaseException as exc:
        finish(registry, NAME, "failed", repr(exc))
        raise
    finish(registry, NAME, "completed", "11 份训练用 BPSK 刺激已保存，后续拟合读取固定样本。")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    if parser.parse_args().seal:
        write_json(LOCK, inputs())
    else:
        generate_bank()
