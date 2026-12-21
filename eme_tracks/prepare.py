"""按事先选定的 UTC 记录复用既有双站探测解调和重构规则。"""
import argparse
from pathlib import Path

import numpy as np

from eme_bridge.replay import git_head, write_json
from eme_chirp.estimate import extract, trajectory, validation
from eme_chirp.extract import describe, key, manifest as original
from eme_chirp.front import dechirp, sync
from eme_chirp.geometry import OUTPUT, configuration, receive
from eme_chirp.replay import closure
from eme_chirp.source import FS, RATE, TAPS, files, source, verify_reference
from eme_external.run import verify_git
from eme_geometry.horizons import PLAN as SITES
from eme_moments.experiment import ROOT, digest, read

PLAN = ROOT / "docs/protocols/eme_tracks01.json"
SKY = ROOT / "data/eme/chirp/extra_geometry.json"


def geometry():
    table = {s: {} for s in ("dwingeloo", "stockert")}
    requests = []
    for start, stop in read(PLAN)["ranges"]:
        for site in table:
            rows, log = receive(read(SITES), site, start, stop)
            table[site].update(rows)
            requests.append(log)
    write_json(SKY, dict(table=table, requests=requests))


def names(stamp):
    # 9 月 11 日凌晨的文件在前一天目录。文件名保留实际日期。
    return [x.replace("2025-09-11/", "2025-09-10/") for x in files(stamp)]


def groups():
    spec = read(PLAN)
    train, test = spec["training"], spec["evaluation"]
    old = read(ROOT / "docs/protocols/eme_chirp_sources01.json")
    if (len(train) != 11 or len(test) != 12 or len(set(train + test)) != 23
            or any(t[:10] != "2025-09-10" for t in train)
            or any(t[:10] == "2025-09-10" for t in test)
            or set(train + test).intersection(old["development"] + old["evaluation"])):
        raise ValueError("实测来源分组冲突")
    return spec


def inputs():
    return {**original(), **{p.relative_to(ROOT).as_posix(): digest(p)
                            for p in (PLAN, SKY, Path(__file__).resolve())}}


def process(stamp, storage, download):
    sky = SKY if stamp[:10] in ("2025-09-10", "2025-09-11") else OUTPUT
    geo = configuration(read(sky)["table"], stamp)
    raw, logs = zip(*(source(n, download) for n in names(stamp)), strict=True)
    if len(raw[0]) != len(raw[1]) or len(raw[0]) < 33*FS or logs[0]["capture"] != logs[1]["capture"]:
        raise ValueError("双路长度或起点无效")
    w, timing = sync(raw, geo)
    z = dechirp(raw, geo, w, timing["start"])
    width = geo["span_hz"]/2 + 1
    tests = validation(z, width)
    bands, coef, noise = extract(z, width)
    h = trajectory(coef, bands, 3*RATE)
    if h.shape != (2400, TAPS) or not np.isfinite(h).all() or not np.any(abs(h) > 0.):
        raise ArithmeticError("复轨迹无效")
    check = closure(h, coef, bands, 3*RATE)
    if check["relative_rms"] > 1e-5:
        raise ArithmeticError("复轨迹重构路径不一致")
    path = storage / (key(stamp)+".npy")
    with path.open("xb") as f:
        np.save(f, h, allow_pickle=False)
    return dict(stamp=stamp, files=list(logs), geo=geo, timing=timing, half_band=width,
                noise=noise, observed_power=float(np.mean(abs(z)**2)), estimated=describe(h),
                checks=tests, closure=check, trajectory_sha256=digest(path))


def execute(mode, output, download):
    selected = groups()[mode]
    checks = inputs()
    verify_git(list(checks))
    name = "eme_tracks_train01" if mode == "training" else "eme_tracks_eval01"
    folder = output or ROOT / "docs/results" / name
    storage = output / "local" if output else ROOT / "artifacts" / name
    folder.mkdir(parents=True)
    storage.mkdir(parents=True)
    tx = verify_reference(download)
    write_json(folder / "run.json", dict(mode=mode, selected=selected, inputs=checks, tx=tx, commit=git_head()))
    records, failures = {}, {}
    for stamp in selected:
        print(stamp, flush=True)
        try:
            row = process(stamp, storage, download)
        except (ValueError, ArithmeticError, OSError) as exc:
            failures[stamp] = repr(exc)
            print(exc, flush=True)
            continue
        records[stamp] = row
        print("skill", row["checks"]["gaps"]["skill"], flush=True)
    if checks != inputs():
        raise ValueError("提取期间程序变动")
    write_json(folder / "summary.json", dict(records=records, failures=failures))
    if failures:
        raise RuntimeError("存在未完成的预定记录，详见 summary.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("geometry", "training", "evaluation"))
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "geometry":
        geometry()
    else:
        execute(args.mode, args.output, args.download)
