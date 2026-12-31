"""重放第八轮训练日的完全相同信号，原始 A 和 F 软值必须逐字节重现。"""
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from time import monotonic
import numpy as np

from eme_calibrated_prior.channel import payload, transmit
from eme_calibrated_prior.receiver import front
from eme_scorecal.fit import solve
from eme_scorecal.receiver import basis, coefficients
from .common import (CACHE, CAL, EVAL, FIT, LAYOUT, LOCK, MODEL, MODULE, OUT, PLAN, ROOT,
                     binary_hash, check, code_hash, digest, earlier, read, require_commit, verify, write)
from .receiver import receive
from .weights import audit

TRACE = OUT/"calibration.json"
CODE = [MODULE/k for k in ("receiver.py", "calibration.py", "run.py", "analysis.py")]


def items(group):
    p = read(PLAN)
    if group == "real":
        return [dict(id=k, frames=r["frames"], stimulus=-1)
                for k, r in read(earlier.OUT/"real.json")["rows"].items()]
    ref = read(earlier.LOCK)["items"][group]
    if group == "training":
        return ref
    length = (p["frames"]+p["acquisition"])*1024
    old = read(earlier.fifth.PLAN if group == "wsrt" else earlier.SECOND)
    begin = old["first"] if group == "wsrt" else old["first"][0]
    check(begin+(old["frames"]+old["acquisition"])*1024+5000 < p["eval_first"] and
          p["eval_first"]+length+5000 < read(earlier.PLAN)["eval_first"], "评估窗口相交")
    return [dict(r, first=p["eval_first"], frames=p["frames"], stimulus=p[group+"_stimulus"]+i)
            for i, r in enumerate(ref)]


def model_lock():
    verify()
    audit()
    files = [*CODE, MODEL, LOCK, earlier.OUT/"real.json", earlier.OUT/"training.json",
             earlier.FIT, earlier.LOCK]
    p = read(PLAN)
    check(all(v in earlier.methods(p) for pair in p["tests"] for v in pair) and
          len(p["tests"]) == 13, "比较方法数错误")
    return dict(files={f.relative_to(ROOT).as_posix(): code_hash(f) for f in files},
                items={g: items(g) for g in ("training", "stockert", "wsrt", "real")})


def check_calibration():
    check(model_lock() == read(CAL), "校准或接收程序有变")
    require_commit([CAL, MODEL, *CODE])


def evaluation_lock():
    model = read(FIT)
    p = read(PLAN)
    check(model["protocol"] == code_hash(CAL) and model["training"] == code_hash(TRACE)
          and list(model["single"]) == p["base"] and list(model["pair"]) == p["base"][1:]
          and model["centers"] == list(front().centers), "拟合来源或顺序有变")
    for n in model["centers"]:
        coefficients(model, n)
    for k in ("single", "pair"):
        for record in model[k].values():
            check(record["projected_gradient"] <= 1.e-6 and np.isfinite(record["nll"]),
                  "投影梯度或损失异常")
        for name in (("F", "A") if k == "single" else ("F",)):
            check(np.allclose(model[k][name]["weights"], read(earlier.FIT)[k][name]["weights"],
                              rtol=1.e-10, atol=1.e-10), "历史 A 或 F 判决标定未复现")
    return dict(model=code_hash(MODEL), fit=code_hash(FIT), calibration=code_hash(CAL),
                training=code_hash(TRACE))


def prepare(p, r, pool, model):
    h = earlier.trajectory(r)
    _, tx, noise = payload(r["stimulus"], (r["frames"]+p["acquisition"])*1024)
    _, x, y, nv = transmit(h, r["first"], tx, noise, p["acquisition"], p["snr"])
    pilots = x[:, LAYOUT.pilots].copy()
    tasks = [pool.submit(receive, r["span"], float(n), w.copy(), pilots.copy(), p, model)
             for w, n in zip(y, nv, strict=True)]
    return tasks, x, nv, binary_hash(y), binary_hash(pilots)


def queue_jobs(group, pool, path, complete):
    p = read(PLAN)
    model = None if group == "training" else read(FIT)
    tasks, start = [], monotonic()

    def pop():
        i, key, value = tasks.pop(0)
        complete(key, value, p)
        print(group, i, key, round(monotonic()-start, 1), flush=True)

    for i, r in enumerate(items(group), 1):
        if not path(r["id"]).exists():
            tasks.append((i, r["id"], prepare(p, r, pool, model)))
            if len(tasks) >= 3:
                pop()
    while tasks:
        pop()


def marker(key):
    return CACHE/"training"/key/"record.json"


def collect(key, pending, p):
    jobs, x, nv, wave, pilots = pending
    raw, hz, res = [np.stack(q) for q in zip(*(job.result() for job in jobs), strict=True)]
    old = read(earlier.OUT/"training.json")["rows"][key]
    meta = dict(noise=nv.tolist(), tx=binary_hash(x), wave=wave, pilots=pilots, hz=binary_hash(hz))
    check(all(old[k] == v for k, v in meta.items()), "历史回放训练输入不符")
    # 只在同一段四档所有接收都结束后，才提取符号标签。
    signed = raw*x[:, LAYOUT.data]
    folder, hashes = marker(key).parent, {}
    folder.mkdir(exist_ok=True, parents=True)
    for name, val in zip(p["base"], signed.transpose(1, 0, 2, 3), strict=True):
        f, tmp = folder/(name+".npy"), folder/(name+".part")
        with tmp.open("wb") as out:
            np.save(out, val.reshape(len(val), -1), allow_pickle=False)
        if f.exists():
            check(digest(f) == digest(tmp), "重算软值不同")
            tmp.unlink()
        else:
            tmp.replace(f)
        hashes[name] = digest(f)
    check(all(hashes[i] == old["hashes"][i] for i in ("A", "F")), "既有软值未复现")
    write(marker(key), dict(**meta, hashes=hashes, worst=float(res.max())))


def summarize():
    rows = {}
    for r in items("training"):
        k = r["id"]
        m = read(marker(k))
        check(list(m["hashes"]) == read(PLAN)["base"] and 0. <= m["worst"] <= 1.05e-5,
              "校准接收形状或残差有误")
        for name, h in m["hashes"].items():
            check(digest(marker(k).parent/(name+".npy")) == h, "校准软值有变")
        rows[k] = m
    return dict(rows=rows, protocol=code_hash(CAL))


def one_method(name):
    rows = read(TRACE)["rows"]
    names = ["A"] if name == "A" else ["A", name]
    values = np.empty((len(names), 4*len(rows), 96*768))
    noise = []
    for i, (key, row) in enumerate(rows.items()):
        for j, arm in enumerate(names):
            f = marker(key).parent/(arm+".npy")
            check(digest(f) == row["hashes"][arm], "拟合输入变化")
            values[j, i*4:i*4+4] = np.load(f, allow_pickle=False)
        noise.extend(row["noise"])
    design = basis(noise, front().centers)
    return name, solve(values[-1:], design), None if name == "A" else solve(values, design)


def calibrate(workers):
    check_calibration()
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        queue_jobs("training", pool, marker, collect)
    write(TRACE, summarize())
    model = dict(centers=list(front().centers), single={}, pair={}, training=code_hash(TRACE),
                 protocol=code_hash(CAL))
    with ProcessPoolExecutor(min(workers, 4), mp_context=get_context("spawn")) as pool:
        for k, single, pair in pool.map(one_method, read(PLAN)["base"]):
            model["single"][k] = single
            if pair is not None:
                model["pair"][k] = pair
                check(pair["nll"] <= min(single["nll"], model["single"]["A"]["nll"])+1.e-8,
                      "非负组合的训练目标未通过嵌套校验")
            print("拟合", k, flush=True)
    check_calibration()
    write(FIT, model)
    write(EVAL, evaluation_lock())
