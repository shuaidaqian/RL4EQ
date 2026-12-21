"""用原开发录波检查带频率矩的导出模型。全过程不读取评分位置的发射符号。"""
import argparse
from hashlib import sha256
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_bridge.replay import git_head, write_json
from eme_external.run import verify_git
from eme_geometry.law import width
from eme_moments.experiment import digest, read
from eme_stockert.archive import load
from eme_stockert.front import Front
from eme_stream.replay import capture
from eme_tracks.train import EXPORT, fit as tracks
from lunar_eq.build import LIBRARY
from lunar_stream import Model, fit


def compare(model, archived, y, pilots, noise):
    devices = [m.receiver(noise, method="combine", native=native)
               for m, native in ((model, True), (archived, True), (archived, False))]
    rows = []
    hashes = [sha256() for d in devices]
    for rx, pilot in zip(y, pilots, strict=True):
        outputs = [device.step(rx, pilot) for device in devices]
        z = np.stack([v for v, _ in outputs])
        if not np.isfinite(z).all() or z.shape != (3, 768):
            raise ArithmeticError("软输出异常")
        for v, s in zip(z, hashes, strict=True):
            s.update(np.packbits(v > 0).tobytes())
        rows.append(dict(max_abs=np.max(abs(z[1:]-z[0]), axis=1).tolist(),
                         differences=np.count_nonzero((z[1:] > 0) != (z[0] > 0), axis=1).tolist(),
                         residuals=[float(info["residual"]) for _, info in outputs]))
    return dict(frames=len(rows), decisions=[s.hexdigest() for s in hashes],
                differences=np.sum([r["differences"] for r in rows], axis=0).tolist(),
                max_abs=np.max([r["max_abs"] for r in rows], axis=0).tolist(),
                max_residual=float(np.max([r["residuals"] for r in rows])), details=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    dest = parser.parse_args().output
    split = ROOT / "docs/protocols/eme_stockert_split01.json"
    paths = [Path(__file__).resolve(), split, EXPORT, EXPORT.with_name("training.json"),
             ROOT / "eme_tracks/train.py", *sorted((ROOT / "lunar_stream").glob("*.py"))]
    inputs = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    verify_git(list(inputs))
    dest.mkdir(parents=True)
    span = width("stockert_bpsk")
    write_json(dest / "run.json", dict(inputs=inputs, commit=git_head(), library=digest(LIBRARY),
               mode="combine", order=["训练后直接使用原生实现", "重载原生实现", "重载 Python 实现"],
               span_hz=span, sessions=read(split)["development"]))
    sessions = {s["id"]: s for s in load()}
    streams = {name: capture(Front(sessions[name])) for name in read(split)["development"]}
    results = {}
    for variant, model in (("maps", fit(50, span)), ("track", tracks(span)), ("q2", tracks(span, "q2"))):
        path = dest / (variant+".npz")
        model.save(path)
        archived = Model.load(path)
        sessions_out = {}
        for name, (y, pilots, log) in streams.items():
            record = compare(model, archived, y, pilots, log["noise"])
            rows = record.pop("details")
            write_json(dest / f"{variant}_{name}.json", rows)
            sessions_out[name] = dict(log, **record)
            print(variant, name, record["differences"], record["max_abs"], flush=True)
        results[variant] = dict(sha256=digest(path), sessions=sessions_out)
    write_json(dest / "summary.json", results)
    if any(v["differences"][0] or v["max_abs"][0] != 0. or v["max_residual"] > 1.05e-5
           for row in results.values() for v in row["sessions"].values()):
        raise ArithmeticError("模型重载不一致或求解残差过大")


if __name__ == "__main__":
    main()
