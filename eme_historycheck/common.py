"""已用连续刺激和各路历史判决的引用关系。"""
import numpy as np
from eme_abc.common import ARCHIVE, PR, REGISTRY, ROOT, check, code_hash, digest, head, read, save, write
from eme_calibrated_prior import run as fourth
from eme_transfercheck import run as third
from eme_neural.run import binary_hash

PLAN = ROOT/"docs/protocols/eme_abc07.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
CACHE = ROOT/"artifacts"/PLAN.stem
LONG = third.PREV
REAL = ROOT/"docs/results/eme_integrated_real01"


def sources(group):
    check(group in ("long", "real"), "分组错误")
    return read((LONG if group == "long" else REAL)/"summary.json")["rows"]


def paths(group, key):
    fname = key+".npz"
    if group == "long":
        return third.OUT/group/fname, LONG/fname
    return fourth.OUT/group/fname, REAL/fname


def channel():
    bank = read(LONG/"bank.json")["rows"]
    check(sorted(bank) == sorted(sources("long")), "万帧素材遗漏")
    conf = read(third.LONG)
    r, = (q for q in read(REGISTRY)["experiments"] if q["experiment"] == conf["experiment"])
    check(r["seeds"] == conf["seeds"] == [x["seed"] for x in bank.values()]
          and r["status"] == "completed", "原有独立刺激登记不符")
    return bank


def manifest():
    p, lg = read(PLAN), read(third.LONG)
    check(fourth.manifest() == read(fourth.LOCK)["files"], "读出训练封存有变")
    check(lg["arms"] == p["states"] and lg["snrs"] == p["snrs"] and
          read(third.PLAN)["long_arms"] == p["arms"] and
          p["long"]["frames"] == lg["frames"] and p["long"]["acquisition"] == lg["acquisition"]
          and p["rate"] == 50, "长期路径不匹配")
    channel()
    files = [PLAN, fourth.LOCK, third.LOCK, fourth.OUT/"summary.json", third.OUT/"long.json",
             third.LONG, LONG/"bank.json", LONG/"summary.json", REAL/"summary.json",
             third.real.OUT/"summary.json", third.real.OUT/"run.json",
             ROOT/"eme_age/receiver.py", ROOT/"eme_neural/receiver.py",
             ROOT/"eme_neural/feature.py", ROOT/"eme_abc/common.py", ROOT/"eme_transition/real.py",
             ROOT/"eme_historycheck/common.py", ROOT/"eme_historycheck/receiver.py",
             ROOT/"eme_historycheck/run.py", ROOT/"eme_historycheck/__init__.py"]
    refs = {f.relative_to(ROOT).as_posix(): code_hash(f) for f in files}
    refs[PR.relative_to(ROOT).as_posix()] = digest(PR)
    for group in ("long", "real"):
        rows = sources(group)
        current = read(third.OUT/"long.json" if group == "long" else fourth.OUT/"summary.json")
        check(set(rows) == set(current["rows"][group]) and len(rows) == p[group]["segments"],
              "旧输入或分组改变")
        for key, row in rows.items():
            joint, reference = paths(group, key)
            check(digest(joint) == current["rows"][group][key]["sha256"] and
                  digest(reference) == row["sha256"], "历史判决变化")
    return refs


def verify():
    check(manifest() == read(LOCK), "对照版本有变")


def output(group, key):
    return OUT/group/(key+".npz")


def paired(group, key):
    """从压缩差异中还原原始判错位置，核验初始两帧和既有的 A。"""
    p = read(PLAN)
    joint, reference = paths(group, key)
    with np.load(output(group, key), allow_pickle=False) as z, np.load(joint, allow_pickle=False) as x, \
            np.load(reference, allow_pickle=False) as baseline:
        if group == "long":
            full = x["wrong"]
            hz = x["hz"]
            src = baseline["wrong"]
            anchor_a = src[:, 1]
            check(np.array_equal(full[:, 0], src[:, 0]) and np.array_equal(hz, baseline["hz"][:, 0])
                  and np.array_equal(baseline["hz"][:, 1], z["hz"])
                  and np.array_equal(baseline["noise"], z["noise"]), "长流 A 或频率不匹配")
            check(z["input"].item() == channel()[key]["sha256"], "长流刺激签名错误")
        else:
            arms = read(fourth.PLAN)["arms"]
            full = x["wrong"][:, [arms.index(a) for a in p["arms"]]]
            hz = x["hz"]
            anchor_a = z["base"]
            check(np.array_equal(x["noise"], z["noise"]) and x["received"].item() == z["input"].item()
                  and x["pilots"].item() == z["pilots"].item(), "实发输入摘要不匹配")
            counts = np.unpackbits(np.stack((full[0, 0], anchor_a[0])), axis=-1).sum(-1)
            check(np.array_equal(counts, baseline["full"][:2]), "实发 A 的两路历史错误数有变")
        m = len(p["snrs"]) if group == "long" else 1
        n = p["long"]["frames"] if group == "long" else sources(group)[key]["frames"]
        delta = z["delta"]
        check(delta.dtype == anchor_a.dtype == full.dtype == np.uint8 and
              delta.shape == (m, len(p["arms"])-1, n, 96) and anchor_a.shape == (m, n, 96)
              and full.shape == (m, len(p["arms"]), n, 96), "判决形状有变")
        a = np.concatenate((anchor_a[:, None], delta ^ anchor_a[:, None]), axis=1)
        check(z["hz"].shape == hz.shape == (m, n) and np.isfinite(z["hz"]).all() and
              np.array_equal(z["hz"][:, :2], hz[:, :2]) and
              np.array_equal(a[:, :, :2], full[:, :, :2]) and binary_hash(a) == z["hash"].item()
              and z["residual"].shape == (m,) and np.all((z["residual"] >= 0.) &
                                                         (z["residual"] <= 1.05e-5)),
              "初始两帧、还原判决或求解收敛性出现异常")
        return full, a
