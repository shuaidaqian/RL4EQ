"""先生成训练日的独立监督并标定，再封存后评分。复用旧实发时须逐位核验原有读出。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import monotonic
import numpy as np

from eme_calibrated_prior.channel import payload, transmit
from eme_calibrated_prior.receiver import selection
from eme_neural.run import archive
from eme_stress.run import finish
from .common import (ARCHIVE, CACHE, EVAL, FIT, LAYOUT, LOCK, OUT, PLAN, REGISTRY, binary_hash,
                     check, code_hash, digest, fourth, head, manifest, methods, read, real, register,
                     require_commit, save, trajectory, verify, write)
from .fit import fit
from .receiver import coefficients, receive


def training_file(key):
    return CACHE/"training"/key/"record.json"


def result_file(group, key):
    return OUT/group/(key+".npz")


def target(group, key):
    return training_file(key) if group == "training" else result_file(group, key)


def prepare(row, p, training, model, pool):
    h = trajectory(row)
    n = (row["frames"]+p["acquisition"])*1024
    _, tx, unit = payload(row["stimulus"], n)
    snr = [p["snr"][i] for i in p["primary"]] if training else p["snr"]
    _, x, y, noise = transmit(h, row["first"], tx, unit, p["acquisition"], snr)
    k = x[:, LAYOUT.pilots].copy()
    jobs = [pool.submit(receive, row["span"], float(v), w.copy(), k.copy(), p, model)
            for w, v in zip(y, noise, strict=True)]
    return jobs, noise, x, binary_hash(y), binary_hash(k)


def store_training(p, key, signed, info):
    folder = training_file(key).parent
    folder.mkdir(exist_ok=True, parents=True)
    hashes = {}
    for k, value in zip(p["base"], signed.transpose(1, 0, 2, 3), strict=True):
        path = folder/(k+".npy")
        tmp = folder/(k+".part")
        with tmp.open("wb") as f:
            np.save(f, value.reshape(len(value), -1), allow_pickle=False)
        if path.exists():
            check(digest(tmp) == digest(path), "部分断点内容不一致")
            tmp.unlink()
        else:
            tmp.replace(path)
        hashes[k] = digest(path)
    write(training_file(key), dict(hashes=hashes, **info))


def store_evaluation(group, key, score, truth, hz, residual, noise, waveform, pilots, stimulus):
    # 判决符号采用严格大于零。交叉熵的单位是每个数据位的自然对数。
    wrong = np.packbits(score > 0., axis=-1) ^ np.packbits(truth > 0., axis=-1)
    data = np.empty(score.shape[:3])
    for i, v in enumerate(score):
        data[i] = np.logaddexp(0., -v*truth).mean(axis=-1)
    save(result_file(group, key), base=wrong[:, 0], delta=wrong[:, 1:] ^ wrong[:, :1],
         nll=data, hz=hz, residual=residual, noise=noise, wave=waveform, pilots=pilots,
         hash=binary_hash(wrong), verified=True, stimulus=stimulus)


def complete(row, p, group, pending):
    jobs, noise, x, wave, pilots = pending
    z, hz, residual = [np.stack(q) for q in zip(*(j.result() for j in jobs), strict=True)]
    # 每个波形的接收进程全部交卷后才提取数据位。
    truth = x[:, LAYOUT.data]
    if group == "training":
        info = dict(noise=noise.tolist(), wave=wave, pilots=pilots, tx=binary_hash(x),
                    hz=binary_hash(hz), worst=float(residual.max()), stimulus=row["stimulus"])
        store_training(p, row["id"], z*truth, info)
    else:
        store_evaluation(group, row["id"], z, truth, hz, residual, noise, wave, pilots, row["stimulus"])


def run_replay(group, p, pool):
    specs = read(LOCK)["items"][group]
    model = None if group == "training" else read(FIT)
    start = monotonic()
    queue = []

    def consume():
        i, item, task = queue.pop(0)
        complete(item, p, group, task)
        print(group, i, item["id"], round(monotonic()-start, 1), flush=True)

    for i, row in enumerate(specs, 1):
        if target(group, row["id"]).exists():
            continue
        queue.append((i, row, prepare(row, p, group == "training", model, pool)))
        if len(queue) == 2:
            consume()
    while queue:
        consume()


def run_real(p, pool):
    prev = archive.ARCHIVE
    try:
        archive.ARCHIVE = ARCHIVE/"stockert"
        catalog = {r["id"]: r for r in real.load()}
        span = read(real.OUT/"run.json")["span"]
        jobs = []
        for k, past in read(real.OUT/"summary.json").items():
            if result_file("real", k).exists():
                continue
            front = real.Front(catalog[k])
            y, pilots, meta = real.capture(front)
            check(all(past[q] == v for q, v in meta.items()) and len(y) == past["frames"],
                  "实发捕获信息不同")
            task = pool.submit(receive, span, meta["noise"], y, pilots, p, read(FIT))
            jobs.append((task, k, front, meta))
        for job, key, front, meta in jobs:
            z, hz, r = job.result()
            truth = np.stack([real.source(front.tx, i, i+1024)[LAYOUT.data]
                              for i in range(real.HEADER, real.HEADER+len(hz)*1024, 1024)])
            store_evaluation("real", key, z[None], truth, hz[None], np.array([r]), np.array([meta["noise"]]),
                             meta["receive_hash"], meta["pilot_hash"], -1)
            print("实发", key, flush=True)
    finally:
        archive.ARCHIVE = prev


def training_audit():
    rows = {}
    for item in read(LOCK)["items"]["training"]:
        key = item["id"]
        record = read(training_file(key))
        check(item["stimulus"] == record["stimulus"] and 0. <= record["worst"] <= 1.05e-5,
              "标定记录不匹配")
        for name, sha in record["hashes"].items():
            check(digest(training_file(key).parent/(name+".npy")) == sha, "标定输入已变")
        rows[key] = record
    return dict(rows=rows, lock=code_hash(LOCK))


def evaluation_lock():
    p, f = read(PLAN), read(FIT)
    check(f["training"] == code_hash(OUT/"training.json") and f["protocol"] == code_hash(LOCK)
          and list(f["single"]) == p["base"] and list(f["pair"]) == p["base"][1:],
          "标定权重版本不符")
    for d in [*f["single"].values(), *f["pair"].values()]:
        check(d["projected_gradient"] <= 1.e-6 and np.isfinite(d["nll"]), "拟合未达标")
    for n in f["centers"]:
        coefficients(f, n)
    return dict(protocol=code_hash(LOCK), coefficients=code_hash(FIT), training=f["training"])


def unpack(group, item, p):
    key = item["id"]
    with np.load(result_file(group, key), allow_pickle=False) as f:
        meta = dict(f)
    n = 1 if group == "real" else len(p["snr"])
    shape = (n, len(methods(p)), item["frames"])
    a = meta["base"][:, None]
    errors = np.concatenate((a, a ^ meta["delta"]), axis=1)
    check(errors.shape == (*shape, 96) and errors.dtype == np.uint8 and
          binary_hash(errors) == meta["hash"].item() and meta["verified"].item()
          and meta["hz"].shape == (n, item["frames"]) and np.isfinite(meta["hz"]).all()
          and meta["noise"].shape == meta["residual"].shape == (n,) and
          np.all((meta["residual"] >= 0.) & (meta["residual"] <= 1.05e-5)) and
          meta["nll"].shape == shape and (meta["nll"] >= 0.).all() and np.isfinite(meta["nll"]).all()
          and meta["stimulus"].item() == item["stimulus"], "归档维数、摘要或残差有误")
    for j, noise in enumerate(meta["noise"]):
        on = selection(noise)[1]
        row = dict(zip(methods(p), errors[j], strict=True))
        for method in p["mix"]:
            # 若 A 与校正路错误标记相同，两者的判决相同，组合也必须相同。
            check(not np.any((row[method] ^ row["A"]) & ~(row[method[1:]] ^ row["A"])),
                  "一致位被改动")
        for method in p["protect"]:
            check(np.array_equal(row[method], row[method[1:] if on else "A"]), "保护选择错误")
    if group == "real":
        path = fourth.OUT/"real"/(key+".npz")
        ref = read(fourth.OUT/"summary.json")["rows"]["real"][key]
        ix = [read(fourth.PLAN)["arms"].index(k) for k in p["base"]]
        with np.load(path, allow_pickle=False) as old:
            check(digest(path) == ref["sha256"] and
                  np.array_equal(old["wrong"][:, ix], errors[:, :len(ix)]) and
                  np.array_equal(old["hz"], meta["hz"]) and np.array_equal(old["noise"], meta["noise"]) and
                  old["received"].item() == meta["wave"].item() and old["pilots"].item() == meta["pilots"].item(),
                  "实发旧判决、捕获信息或频率不一致")
    return errors, meta


def items(group):
    if group == "real":
        return [dict(id=k, frames=r["frames"], stimulus=-1)
                for k, r in read(real.OUT/"summary.json").items()]
    return read(LOCK)["items"][group]


def audit(group):
    p = read(PLAN)
    rows = {}
    for r in items(group):
        wrong, data = unpack(group, r, p)
        rows[r["id"]] = dict(sha256=digest(result_file(group, r["id"])), frames=r["frames"],
                            errors=np.unpackbits(wrong, axis=-1).sum((-1, -2)).tolist(),
                            noise=data["noise"].tolist(), nll=data["nll"].mean(-1).tolist(),
                            shared=r.get("shared", False))
    check(set((OUT/group).glob("*.npz")) == {result_file(group, k) for k in rows}, "评分文件集合异常")
    return dict(rows=rows, lock=code_hash(EVAL), arms=methods(p))


def execute(mode, workers):
    if mode == "seal":
        write(LOCK, manifest())
        return
    verify()
    p = read(PLAN)
    if mode == "training":
        require_commit()
        name = register(mode)
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            run_replay(mode, p, pool)
        write(OUT/"training.json", training_audit())
        verify()
        finish(REGISTRY, name, "completed", "只在训练日分离的 33 窗提取四档已交卷的软值及离线监督。")
    elif mode == "fit":
        require_commit()
        check(training_audit() == read(OUT/"training.json"), "训练资料不符")
        fit(workers)
        verify()
        write(EVAL, evaluation_lock())
    elif mode == "audit":
        check(evaluation_lock() == read(EVAL), "标定结果不符")
        for group in ("stockert", "wsrt", "real"):
            check(audit(group) == read(OUT/(group+".json")), "评分摘要不符")
        print("第八轮逐位核验通过")
    else:
        check(evaluation_lock() == read(EVAL), "评价前标定输入发生变化")
        require_commit([FIT, EVAL, OUT/"training.json"])
        name = register(mode) if mode != "real" else None
        path = OUT/(mode+".run.json")
        if not path.exists():
            write(path, dict(commit=head(), lock=code_hash(EVAL), workers=workers))
        check(read(path)["lock"] == code_hash(EVAL), "评价期间版本错误")
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
            if mode == "real":
                run_real(p, pool)
            else:
                run_replay(mode, p, pool)
        verify()
        check(evaluation_lock() == read(EVAL), "标定在评价中改变")
        write(OUT/(mode+".json"), audit(mode))
        if name:
            finish(REGISTRY, name, "completed", "第八轮冻结标定后异日七档回放，原始接收机逐位核验。")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("seal", "training", "fit", "stockert", "wsrt", "real", "audit"))
    cli.add_argument("--workers", type=int, default=7)
    args = cli.parse_args()
    execute(args.mode, args.workers)
