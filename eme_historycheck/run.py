"""逐流接收并保留完整断点。长期数据只读既有波形库，真实 BPSK 重新从原录波捕获。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic
import numpy as np

from eme_neural.data import LAYOUT, acquisition_noise
from eme_neural.run import archive, real
from .common import (ARCHIVE, CACHE, LOCK, LONG, OUT, PLAN, ROOT, binary_hash, channel, check,
                     code_hash, digest, head, manifest, output, paired, read, save, sources,
                     third, verify, write)
from .receiver import receive


def submit_checkpoint(path, tag, label, arms, span, noise, received, pilots):
    # 独立进程没有数据位或真实信道。两个内存映射分别仅含接收波形、更新导频。
    y = np.load(received, mmap_mode="r", allow_pickle=False)
    known = np.load(pilots, mmap_mode="r", allow_pickle=False)
    bits, hz, residual = receive(span, noise, arms, y, known, label)
    save(path, tag=tag, bits=bits, hz=hz, residual=residual, pilots=binary_hash(known))


def record(group, key, bits, hz, residual, x, noise, source, pilots):
    target = np.packbits(x[:, LAYOUT.data] > 0, axis=-1)
    errors = bits ^ target
    base = errors[:, 0]
    extra = {}
    if group == "long":
        with np.load(LONG/(key+".npz"), allow_pickle=False) as old:
            check(np.array_equal(old["wrong"][:, 1], base) and
                  np.array_equal(old["hz"][:, 1], hz), "原有 anchor 判决或频率未逐点复现")
    else:
        extra["base"] = base
    save(output(group, key), delta=errors[:, 1:] ^ base[:, None], hz=hz, residual=residual,
         noise=noise, hash=binary_hash(errors), input=source, pilots=pilots, **extra)
    paired(group, key)


def real_jobs(pool, p):
    before = archive.ARCHIVE
    try:
        archive.ARCHIVE = ARCHIVE/"stockert"
        catalog = {r["id"]: r for r in real.load()}
        span = read(real.OUT/"run.json")["span"]
        tasks = []
        for key, past in read(real.OUT/"summary.json").items():
            if output("real", key).exists():
                continue
            front = real.Front(catalog[key])
            y, pilots, meta = real.capture(front)
            check(len(y) == past["frames"] and all(past[k] == v for k, v in meta.items()),
                  "实发捕获与原始记录不同")
            job = pool.submit(receive, span, meta["noise"], p["arms"], y, pilots, key)
            tasks.append((job, key, front, meta))
        for job, key, front, meta in tasks:
            bits, hz, residual = job.result()
            x = np.stack([real.source(front.tx, i, i+1024) for i in
                          range(real.HEADER, real.HEADER+len(hz)*1024, 1024)])
            record("real", key, bits[None], hz[None], np.array([residual]), x, np.array([meta["noise"]]),
                   meta["receive_hash"], meta["pilot_hash"])
            print("实发已核验", key, flush=True)
    finally:
        archive.ARCHIVE = before


def prepare(pool, tmp, p, key, row):
    path = ARCHIVE/third.LONG.stem/(key+".npz")
    check(digest(path) == row["sha256"], "长期输入库摘要错误")
    start = p["long"]["acquisition"]*1024
    with np.load(path, allow_pickle=False) as file:
        x, sig, unit = [file[k] for k in ("tx", "signal", "noise")]
    pilots = tmp/(key+"_known.npy")
    k = x[start:].reshape(-1, 1024)[:, LAYOUT.pilots].copy()
    np.save(pilots, k, allow_pickle=False)
    jobs = []
    with np.load(LONG/path.name, allow_pickle=False) as f:
        estimates = f["noise"]
    for db, nv in zip(p["snrs"], estimates, strict=True):
        out = CACHE/key/f"{db}.npz"
        tag = sha256(f"{code_hash(LOCK)}/{row['sha256']}/{key}/{db}".encode()).hexdigest()
        job = None
        if not out.exists():
            y = sig + 10**(-db/20.)*unit
            check(acquisition_noise(x[:2560], y[:2560], 581) == nv, "长期捕获估噪出现偏差")
            wave = tmp/f"{key}_{db}.npy"
            np.save(wave, y[start:].reshape(-1, 1024), allow_pickle=False)
            del y
            job = pool.submit(submit_checkpoint, out, tag, f"{key}/{db}", p["arms"], row["span"],
                              float(nv), wave, pilots)
        jobs.append((job, out, tag))
    return path, row["sha256"], estimates, binary_hash(k), jobs


def finish(key, item, p):
    path, sha, estimates, pilots, jobs = item
    values = []
    for job, f, tag in jobs:
        if job is not None:
            job.result()
        with np.load(f, allow_pickle=False) as z:
            check(z["tag"].item() == tag and z["pilots"].item() == pilots, "接收断点来源变化")
            values.append((z["bits"], z["hz"], z["residual"]))
    bits, hz, residual = map(np.stack, zip(*values, strict=True))
    check(digest(path) == sha, "计分输入异常")
    with np.load(path, allow_pickle=False) as f:
        x = f["tx"][p["long"]["acquisition"]*1024:].reshape(-1, 1024)
    record("long", key, bits, hz, residual, x, estimates, sha, pilots)


def audit(group):
    p = read(PLAN)
    rows = {}
    levels = len(p["snrs"]) if group == "long" else 1
    for key in sources(group):
        full, anchor = paired(group, key)
        counts = [np.unpackbits(d, axis=-1).sum((-1, -2)).tolist() for d in (full, anchor)]
        rows[key] = dict(frames=full.shape[2], sha256=digest(output(group, key)), errors=counts)
    check(set((OUT/group).glob("*.npz")) == {output(group, k) for k in rows}, "文件数不符")
    n = sum(r["frames"] for r in rows.values())
    check(p[group]["frames"] * (len(rows) if group == "long" else 1) == n and
          p[group]["bits"] == n*768*levels, "总位数检查失败")
    return dict(rows=rows, lock=code_hash(LOCK), states=p["states"], arms=p["arms"])


def run(group, workers):
    verify()
    tracked = [*read(LOCK), LOCK.relative_to(ROOT).as_posix()]
    subprocess.run(["git", "ls-files", "--error-unmatch", *tracked], cwd=ROOT,
                   check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *tracked], cwd=ROOT, check=True)
    start = monotonic()
    rec = OUT/(group+".run.json")
    if not rec.exists():
        write(rec, dict(commit=head(), lock=code_hash(LOCK), workers=workers))
    check(read(rec)["lock"] == code_hash(LOCK), "执行期间锁定内容改变")
    p = read(PLAN)
    CACHE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=CACHE) as folder, ProcessPoolExecutor(
            workers, mp_context=get_context("spawn")) as pool:
        if group == "real":
            real_jobs(pool, p)
        else:
            pending = {}
            for key, row in channel().items():
                if not output(group, key).exists():
                    pending[key] = prepare(pool, Path(folder), p, key, row)
                    print("入队", key, round(monotonic()-start, 1), flush=True)
            for key, task in pending.items():
                finish(key, task, p)
                print("长流已核验", key, round(monotonic()-start, 1), flush=True)
    verify()
    write(OUT/(group+".json"), audit(group))
    print("完成", group, round(monotonic()-start, 1), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "real", "long", "audit"))
    parser.add_argument("--workers", type=int, default=7)
    arg = parser.parse_args()
    if arg.mode == "seal":
        write(LOCK, manifest())
    elif arg.mode == "audit":
        verify()
        for name in ("long", "real"):
            check(read(OUT/(name+".json")) == audit(name), "重算结果与归档不符")
        print("万帧连续回放与实发核验通过")
    else:
        run(arg.mode, arg.workers)
