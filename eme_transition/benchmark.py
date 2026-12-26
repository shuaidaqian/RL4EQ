"""固定既有五日轨迹上的配对开发比较。"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import numpy as np

from eme_october.run import OUT as OCT, SKY
from . import train
from .train import (ROOT, RULE, groups, key, read, write_json, verify_git,
                    validate, digest, bank, evaluate, index)
from .receiver import build, receive, DTYPE


PLAN = ROOT / "docs/protocols/eme_transition_dev01.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT / "docs/results" / PLAN.stem
STORE = ROOT / "artifacts" / PLAN.stem
POLICY = train.OUT/"summary.json"


def manifest():
    if train.manifest() != read(train.LOCK):
        raise ValueError("训练程序已变化")
    paths = [PLAN, POLICY, train.LOCK, RULE, SKY, OCT/"bank.json",
             ROOT/"docs/results/eme_tracks_eval01/summary.json", ROOT/"eme_transition/benchmark.py"]
    return {p.relative_to(ROOT).as_posix(): sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in paths}


def sources(plan):
    obs, october = plan["groups"]
    table = read(ROOT/"docs/results"/obs/"summary.json")["records"]
    archive = read(OCT/"bank.json")
    out = []
    for stamp in groups()["evaluation"]:
        row = table[stamp]
        name = key(stamp)
        out.append((name, ROOT/"artifacts"/obs/(name+".npy"), row["trajectory_sha256"],
                    row["geo"]["span_hz"]))
    for row in sorted(read(SKY)["chosen"], key=lambda v: v["stamp"]):
        name = key(row["stamp"])
        if row["geo"]["span_hz"] != archive[name]["span"]:
            raise ValueError("几何尺度不匹配")
        out.append((name, ROOT/"artifacts"/october/(name+".npy"), archive[name]["source"],
                    archive[name]["span"]))
    if len({a[:8] for a, *_ in out}) != 5 or len(out) != 21:
        raise ValueError("观测分组异常")
    return out


def options(method, kind, noise, policy):
    slot = index(noise, policy["centers"])
    values = policy["discount"]
    if method == "individual":
        return values[kind][slot]
    if method == "half":
        return .5
    if method in ("edge", "reset"):
        return None
    if method in ("shared", "edge_shared"):
        return values["shared"][slot]
    raise ValueError("未登记方案")


def work(kind, span, rule, noise, setting, waves, pilots):
    method, policy = setting
    value = options(method, kind, noise, policy)
    if method != "edge_shared":
        return receive(kind, span, rule, noise, value, waves, pilots, clear=method=="reset")
    # 导频预测仍使用原端点折扣 0.5，仅对回归中的端点折扣作对照。
    device = build(kind, span, rule, noise, None)
    device.refiner.strength = value
    out = np.empty((len(waves), 96), np.uint8)
    stats = np.zeros(len(waves), DTYPE)
    for i, (y, p) in enumerate(zip(waves, pilots, strict=True)):
        z, info = device.step(y, p)
        if z.shape != (768,) or not np.isfinite(z).all() or info["residual"] > 1.05e-5:
            raise ArithmeticError("端点接收失败")
        out[i] = np.packbits(z > 0)
        for field in ("hz", "q2", "residual"):
            stats[field][i] = info[field]
        stats["beta"][i], stats["reset"][i] = info["strength"], info["reset_probability"]
    return out, stats


def run(plan):
    locked = manifest()
    if locked != read(LOCK):
        raise ValueError("开发方案已经改变")
    verify_git([*locked, LOCK.relative_to(ROOT).as_posix()])
    if not (OUT/"bank.json").exists():
        bank(plan, locked, OUT, STORE, sources(plan))
    stored = read(OUT/"bank.json")
    if stored["inputs"] != locked:
        raise ValueError("刺激库版本不符")
    policy = read(POLICY)["policy"]
    public = {k: policy[k] for k in ("discount","centers")}
    arms = [(kind, (method, public)) for kind, method in plan["arms"]]
    rows = {}
    with ProcessPoolExecutor(4) as pool:
        for name, item in sorted(stored["rows"].items()):
            dest = OUT/(name+".npz")
            if not dest.exists():
                evaluate(pool, plan, item, STORE/dest.name, dest, work, arms)
            with np.load(dest, allow_pickle=False) as f:
                a = f["data"]
                validate(a)
                if a.shape != (4, len(arms), plan["frames"]):
                    raise ValueError("结果尺寸错误")
                rows[name] = dict(errors=a["errors"].sum(-1).tolist(), sha256=digest(dest))
    if manifest() != locked:
        raise ValueError("运行过程版本变化")
    write_json(OUT/"summary.json", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "run"))
    if parser.parse_args().mode == "seal":
        write_json(LOCK, manifest())
    else:
        run(read(PLAN))
