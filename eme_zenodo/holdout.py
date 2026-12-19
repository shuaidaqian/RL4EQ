"""按登记流程回放同晚新录音，每次发射独立初始化并在接收结束后评分。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from eme_bridge.replay import git_head, manifest, write_json
from eme_frequency.grid import GridReceiver
from eme_soft.online import Setting, StreamingReceiver
from measured_eme.blocks import Layout
from measured_eme.observations import ROOT
from measured_eme.recording import matched, N
from .archive import SPLIT, CATALOG, items
from .front import transmitter, labels, observe, downsample, capture

PLAN = ROOT/"docs/protocols/eme_zenodo_holdout02.json"
LOCK = PLAN.with_suffix(".lock.json")


def text_hash(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def snapshot(plan):
    sources = manifest(PLAN, "eme_zenodo")
    # 仅这一个频率配置模块会被接收流程调用。
    for p in (ROOT/plan["preflight"], SPLIT, CATALOG, ROOT/"eme_frequency/grid.py"):
        sources[p.relative_to(ROOT).as_posix()] = text_hash(p)
    return sources


def validate(plan):
    groups = list(items())
    preflight = json.loads((ROOT/plan["preflight"]).read_text(encoding="utf8"))["results"]
    if [r["session"] for r in groups]!=[r["session"] for r in preflight]:
        raise ValueError("预检与发射清单不匹配")
    if [r["session"] for r in preflight if r["status"]!="captured"]!=plan["failed"]:
        raise ValueError("捕获失败清单不一致")
    for rate, spec in plan["rates"].items():
        all_rows = [r for r in preflight if r["rate"]==int(rate)]
        passed = [r["capture"] for r in all_rows if r["status"]=="captured"]
        if (len(all_rows)!=spec["registered"] or len(passed)!=spec["captured"]
                or any(r["frames"]!=spec["frames"] or r["last_search"]>r["header_stop"] for r in passed)):
            raise ValueError("捕获窗口不满足协议")
    return [(g, r["capture"]) for g, r in zip(groups, preflight, strict=True) if r["status"]=="captured"]


def receiver(rate, noise, factor, options):
    kw = dict(options)
    factor = kw.pop("factor", factor)
    strength = kw.pop("strength", None)
    conf = Setting(**kw)
    if strength is not None:
        return GridReceiver(rate, noise, conf, factor=factor, strength=strength)
    device = StreamingReceiver(rate, noise, conf)
    if factor!=1:
        # 原在线与仅导频分支也使用完全相同的频率假设和表。
        grid = GridReceiver(rate, noise, factor=factor).model
        for key in ("freq", "logprior", "rotate", "restore"):
            setattr(device.model, key, getattr(grid, key))
    return device


def decode(rate, noise, factor, options, y, pilot):
    device = receiver(rate, noise, factor, options)
    out = np.zeros((len(y), 768), bool)
    diag = []
    for i, (rx, known) in enumerate(zip(y, pilot, strict=True)):
        z, info = device.step(rx, known)
        if not np.isfinite(z).all() or z.shape!=(768,):
            raise ArithmeticError("无效均衡输出")
        out[i] = z>0
        diag.append(info)
    return out, diag


def process(plan, item, header, pool):
    name, rate = item["session"], item["rate"]
    x, size = transmitter(item)
    raw = observe(item)
    cap = capture(raw, rate, labels(x, size, np.arange(N)), len(x)//size)
    if cap.keys()!=header.keys() or not all(np.isclose(v, header[k], rtol=1e-10, atol=1e-12)
                                            for k, v in cap.items()):
        raise ValueError("预检定时或估噪已改变")
    n = (cap["frames"]+1)*N
    a = cap["origin"]
    band = downsample(raw, a, a+n*cap["k"])
    y = matched(band, cap["k"], 0, cap["common_hz"], n)[N:].reshape(-1, N)/cap["rms"]
    layout = Layout.clusters(4)
    ix = np.arange(N, n).reshape(-1, N)
    known = labels(x, size, ix[:, layout.pilots])
    factor = plan["rates"][str(rate)]["factor"]
    tasks = {arm:pool.submit(decode, rate, cap["noise"], factor, options, y, known)
             for arm, options in plan["arms"].items()}
    dec = {arm:task.result() for arm, task in tasks.items()}
    truth = labels(x, size, ix[:, layout.data])>0
    baseline = dec["dense"][0]!=truth
    rows = []
    for arm, (bits, diag) in dec.items():
        err = bits!=truth
        for i, info in enumerate(diag):
            rows.append(dict(session=name, rate=rate, frame=i, arm=arm, bits=768,
                             errors=int(err[i].sum()), dense_only=int((baseline[i] & ~err[i]).sum()),
                             arm_only=int((err[i] & ~baseline[i]).sum()), **info))
    return rows, dict(session=name, rate=rate, rx_hash=sha256(y.tobytes()).hexdigest(),
                      pilot_hash=sha256(known.tobytes()).hexdigest(), frames=len(y))


def summarize(plan, rows):
    files = {}
    for r in rows:
        files.setdefault((r["session"], r["rate"], r["arm"]), []).append(r)
    summary, per_file = [], []
    for (s, rate, arm), part in files.items():
        count = plan["rates"][str(rate)]["frames"]
        if [r["frame"] for r in part]!=list(range(count)):
            raise ValueError("发射帧数不匹配")
        error = np.array([r["errors"] for r in part])
        ref = np.array([r["errors"] for r in files[s, rate, "dense"]])
        only = sum(r["arm_only"] for r in part)
        other = sum(r["dense_only"] for r in part)
        if only-other!=int((error-ref).sum()):
            raise ValueError("误码对照不一致")
        per_file.append(dict(session=s, rate=rate, arm=arm, errors=int(error.sum()), bits=count*768,
                             first=int(error[0]), last5=int(error[-5:].sum()),
                             arm_only=only, dense_only=other, delta=only-other))
    for rate, spec in plan["rates"].items():
        for arm in plan["arms"]:
            group = [g for g in per_file if g["rate"]==int(rate) and g["arm"]==arm]
            if len(group)!=spec["captured"]:
                raise ValueError("缺少发射记录")
            totals = {k:sum(g[k] for g in group) for k in ("errors","bits","first","last5","arm_only","dense_only","delta")}
            summary.append(dict(rate=int(rate), arm=arm, **totals, ber=totals["errors"]/totals["bits"],
                                dense_wins=sum(g["delta"]>0 for g in group),
                                dense_losses=sum(g["delta"]<0 for g in group)))
    return dict(by_file=per_file, results=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seal", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    jobs = validate(plan)
    sources = snapshot(plan)
    if args.seal:
        write_json(LOCK, sources)
        return
    if args.output is None or sources!=json.loads(LOCK.read_text(encoding="utf8")):
        raise ValueError("必须指定新目录并使用冻结输入")
    paths = [*sources, LOCK.relative_to(ROOT).as_posix()]
    subprocess.run(["git", "ls-files", "--error-unmatch", "--", *paths], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--exit-code", "HEAD", "--", *paths], cwd=ROOT, check=True)
    folder = args.output
    folder.mkdir(parents=True)
    write_json(folder/"run.json", dict(commit=git_head(), lock=text_hash(LOCK), plan=plan))
    rows, audit = [], []
    with ProcessPoolExecutor(3) as pool, (folder/"frames.jsonl").open("x", encoding="utf8", newline="\n") as f:
        for item, header in jobs:
            part, record = process(plan, item, header, pool)
            audit.append(record)
            rows.extend(part)
            for row in part:
                f.write(json.dumps(row, allow_nan=False)+"\n")
            f.flush()
            print(item["session"], len(rows), flush=True)
    if snapshot(plan)!=sources:
        raise RuntimeError("评测输入发生变化")
    write_json(folder/"summary.json", dict(status="completed", audit=audit, **summarize(plan, rows)))


if __name__=="__main__":
    main()
