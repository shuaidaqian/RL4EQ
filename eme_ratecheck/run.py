"""重放 17 份历史实录。每次发射所有方法交卷后，父进程才从参考中提取计分位。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import contextmanager
from hashlib import sha256
from multiprocessing import get_context
import subprocess
from time import monotonic
import numpy as np

from eme_calibrated_prior.receiver import selection
from eme_geometry.law import width
from eme_transfer.receiver import decode
from eme_zenodo import archive, front
from .common import (ARCHIVE, ROOT, PR, HIST, LOCK, OUT, PLAN, check, code_hash, digest, head,
                     inputs, locked, methods, old, read, save, write)
from .receiver import receive


@contextmanager
def recordings():
    """只改变本进程的只读目录。历史模块分别按值导入了同一目录。"""
    stores = archive.STORE, front.STORE, old.STORE
    try:
        archive.STORE = front.STORE = old.STORE = ARCHIVE / "zenodo"
        yield
    finally:
        archive.STORE, front.STORE, old.STORE = stores


def observations():
    history = read(HIST)
    with recordings():
        for item in old.inventory():
            raw = front.observe(item)
            tx, size = front.transmitter(item)
            for offset in [0, *read(old.REPEAT)["slots"].get(item["session"], [])]:
                key = item["session"] + f"_{offset:02d}"
                orig = history[key]
                info, waves = old.frontend(item, offset, raw, tx, size)
                check(orig["checksum"] == item["checksum"] and orig["rate"] == item["rate"]
                      and orig["status"] == info["status"], "捕获文件或状态有变")
                if waves is None:
                    check(orig["reason"] == info["reason"], "捕获失败原因有变")
                    yield key, None
                    continue
                idx = np.arange(1024, 1024*(1+len(waves))).reshape(-1, 1024)
                pilots = front.labels(tx, size, idx[:, old.LAYOUT.pilots])
                check(info["receive_hash"] == orig["receive_hash"] and
                      info["last_search"] <= info["header_stop"] and info["noise"] == orig["noise"]
                      and sha256(pilots.tobytes()).hexdigest() == orig["pilot_hash"]
                      and len(waves) == orig["frames"], "原始波形、估噪或导频有变")
                yield key, (waves, pilots, tx, size, idx)


def submit(pool, p, row, observation):
    w, k = observation[:2]
    r, n, s = row["rate"], row["noise"], width(p["span"])
    # 接收任务仅传递角宽、速率、估噪、方法名、本段观测与更新导频。
    return (pool.submit(receive, r, s, n, p["arms"], w, k),
            pool.submit(receive, r, s, n, p["reset"], w, k, True),
            pool.submit(decode, PR, "track", "shared", r, n, s, w, k),
            pool.submit(decode, old.BUNDLE, "track", "shared", r, n, s, w, k))


def score(key, p, row, jobs, observation):
    (b, hz, d), (r, hf, dr), (a, base), (oldbits, ref) = [job.result() for job in jobs]
    check(np.array_equal(b[0], a) and np.array_equal(hz, base["hz"]), "独立原程序基线不符")
    same = [p["arms"].index(k) for k in p["reset"]]
    check(np.array_equal(b[same, 0], r[:, 0]) and hz[0] == hf[0], "首帧不一致")
    _, _, tx, size, idx = observation
    truth = np.packbits(front.labels(tx, size, idx[:, old.LAYOUT.data]) > 0, axis=-1)
    prior = np.unpackbits(oldbits ^ truth, axis=-1).sum(-1)
    with np.load(old.OUT / (key+".npz"), allow_pickle=False) as z:
        check(np.array_equal(z["data"][0]["errors"], prior) and
              np.array_equal(z["data"][0]["hz"], ref["hz"]), "历史对照无法逐帧重现")
    wrong = np.concatenate((b, r)) ^ truth
    save(path(key), wrong=wrong, hz=np.stack((hz, hf)), residual=np.array([d, dr]),
         active=selection(row["noise"])[1], verified=True, history=prior,
         wave=row["receive_hash"], pilots=row["pilot_hash"], noise=row["noise"])


def path(key):
    return OUT / "trace" / (key+".npz")


def load_errors(key, row, p):
    with np.load(path(key), allow_pickle=False) as z:
        a = z["wrong"]
        n = row["frames"]
        on = selection(row["noise"])[1]
        check(a.dtype == np.uint8 and a.shape == (len(methods(p))-2, n, 96) and
              z["verified"].item() and z["noise"].item() == row["noise"] and
              z["wave"].item() == row["receive_hash"] and z["pilots"].item() == row["pilot_hash"]
              and z["active"].item() == on and z["residual"].shape == (2,)
              and np.all((z["residual"] >= 0.) & (z["residual"] <= 1.05e-5)) and
              z["hz"].shape == (2, n) and np.isfinite(z["hz"]).all() and
              z["hz"][0, 0] == z["hz"][1, 0], "归档观测或判决异常")
        with np.load(old.OUT / (key+".npz"), allow_pickle=False) as h:
            check(np.array_equal(h["data"][0]["errors"], z["history"]), "历史计分不一致")
        ix = [p["arms"].index(k) for k in p["reset"]]
        check(np.array_equal(a[ix, 0], a[len(p["arms"]):, 0]), "历史对照首帧失配")
        g = [p["arms"].index(k) if on else 0 for k in ("C", "CM")]
        return np.concatenate((a, a[g]))


def audit():
    p, rows, trace = read(PLAN), {}, []
    for key, row in read(HIST).items():
        record = {k: row[k] for k in ("session", "offset", "rate", "status", "checksum")}
        if row["status"] == "failed":
            check(not path(key).exists(), "失败段被计分")
            rows[key] = dict(record, reason=row["reason"])
            continue
        trace.append(path(key))
        a = load_errors(key, row, p)
        rows[key] = dict(record, frames=row["frames"], noise=row["noise"],
                         complete=row.get("complete", True), active=selection(row["noise"])[1],
                         sha256=digest(path(key)),
                         errors=np.unpackbits(a, axis=-1).sum((1, 2)).tolist())
    check(set(trace) == set((OUT/"trace").glob("*.npz")), "收录清单不符")
    return dict(arms=methods(p), rows=rows, lock=code_hash(LOCK), span=width(p["span"]))


def run(workers):
    locked()
    tracked = [*read(LOCK), LOCK.relative_to(ROOT).as_posix()]
    subprocess.run(["git", "ls-files", "--error-unmatch", *tracked], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *tracked], cwd=ROOT, check=True)
    p, rows, start = read(PLAN), read(HIST), monotonic()
    if not (OUT/"run.json").exists():
        write(OUT/"run.json", dict(commit=head(), lock=code_hash(LOCK), workers=workers))
    check(read(OUT/"run.json")["lock"] == code_hash(LOCK), "运行时协议变化")
    pending = []
    seen = []

    def finish():
        k, jobs, obs = pending.pop(0)
        score(k, p, rows[k], jobs, obs)
        print("已核验", k, round(monotonic()-start, 1), flush=True)

    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        for key, obs in observations():
            seen.append(key)
            if obs is None or path(key).exists():
                continue
            pending.append((key, submit(pool, p, rows[key], obs), obs))
            if len(pending) >= workers:
                finish()
        while pending:
            finish()
    check(seen == list(rows), "原始发射次序或数量不一致")
    locked()
    write(OUT/"summary.json", audit())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "run", "check"))
    parser.add_argument("--workers", type=int, default=5)
    arg = parser.parse_args()
    if arg.mode == "seal":
        write(LOCK, inputs())
    elif arg.mode == "run":
        run(arg.workers)
    else:
        locked()
        check(audit() == read(OUT/"summary.json"), "归档核验未通过")
        print("实录与版本归档核验通过")
