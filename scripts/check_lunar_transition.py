"""在既有长实录上逐帧比较参数文件加载版和实验版，两个接收进程都不读取评分符号。"""
from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_geometry.law import width
from eme_stockert.archive import load
from eme_stockert.front import Front
from eme_stream.replay import capture
from eme_transition.benchmark import POLICY, RULE, read, digest, options, write_json
from eme_transition.receiver import build
from lunar_transition import Offline


BUNDLE = ROOT/"docs/results/eme_transition_train01/receiver.npz"
ARCHIVE = ROOT/"docs/results/eme_transition_real01"
SESSION = "11_30_02"


def collect(file, span, noise, waves, pilots):
    if file:
        session = Offline.load(file).project(span).receiver(noise)
    else:
        beta = options("shared", "track", noise, read(POLICY)["policy"])
        session = build("track", span, read(RULE), noise, beta)
    soft, freq = [], []
    for y, p in zip(waves, pilots, strict=True):
        z, d = session.step(y, p)
        if d["residual"] > 1.05e-5 or not np.isfinite(z).all():
            raise ArithmeticError("求解或软输出未通过检查")
        soft.append(z.copy())
        freq.append(d["hz"])
    return np.stack(soft), np.array(freq), session.message.mean


def main(dest):
    session = next(row for row in load() if row["id"] == SESSION)
    reference = read(ARCHIVE/"summary.json")[SESSION]
    waves, pilots, diag = capture(Front(session))
    if reference["frames"] != len(waves) or any(diag[k] != reference[k] for k in diag):
        raise ValueError("接收输入与旧档案不符")
    span = width("stockert_bpsk")
    with ProcessPoolExecutor(2) as pool:
        futures = [pool.submit(collect, file, span, diag["noise"], waves, pilots)
                   for file in (None, BUNDLE)]
        a, b = [job.result() for job in futures]
    diff = [float(np.max(abs(x-y))) for x, y in zip(a, b, strict=True)]
    disagree = int(np.sum((a[0] > 0) != (b[0] > 0)))
    path = ARCHIVE/(SESSION+".npz")
    if digest(path) != reference["sha256"]:
        raise ValueError("存档摘要不符")
    with np.load(path, allow_pickle=False) as f:
        gap = float(np.max(abs(f["data"]["hz"][0]-b[1])))
    if disagree or max(diff+[gap]) > 1.e-8:
        raise ArithmeticError("导出模型未复现存档频率或接收机输出")
    print(diff, disagree, gap)
    write_json(dest, dict(session=SESSION, frames=len(waves), bits=int(a[0].size), span_hz=span,
                          bundle=digest(BUNDLE), bytes=BUNDLE.stat().st_size, inputs=diag,
                          mismatches=disagree, max_soft=diff[0], max_frequency=diff[1],
                          max_last_mean=diff[2], archive_frequency_gap=gap))


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    main(parser.parse_args().output)
