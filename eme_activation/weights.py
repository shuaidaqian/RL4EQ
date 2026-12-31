"""逐初始化折叠恒等网络，校验原始训练记录。部署阶段不依赖训练框架。"""
from hashlib import sha256
import numpy as np
from .common import LOCK, MODEL, OUT, PLAN, check, code_hash, digest, read


def fold(raw):
    """对每个初始化独立合并仿射层，不把不同初始化的中间权重交叉相乘。"""
    v = {k: a.astype(np.float64) for k, a in raw.items()}
    a, b = v["w0"], v["b0"]
    for i in (1, 2):
        w = v[f"w{i}"]
        a, b = w @ a, (w @ b[..., None])[..., 0]+v[f"b{i}"]
    return {"w0": a, "b0": b}


def deploy(name, raw):
    if name.endswith("I"):
        return fold(raw)
    return {k: v.astype(np.float64) for k, v in raw.items()}


def initial_hashes(raw):
    return [sha256(b"".join(np.ascontiguousarray(raw[k][j]).tobytes() for k in sorted(raw))).hexdigest()
            for j in range(len(raw["w0"]))]


def validate_records(rows, p):
    names = p["base"][1:-1]
    init = rows["C"]["initial"]
    check(len(set(init)) == len(p["starts"]), "初始化未区分")
    for name in names:
        r = rows[name]
        check(r["rows"] == 7362432 and r["steps"] == 1356, "末段样本和步数不符")
        if name.removesuffix("I").endswith("0"):
            check(r["start"] == init and name+"_pre" not in rows, "无预训练路径错误")
        else:
            pre = rows[name+"_pre"]
            check(pre["rows"] == 7139328 and pre["steps"] == 1308 and
                  pre["start"] == init and r["start"] == pre["finish"], "前段预算或重载异常")
    for k, record in rows.items():
        check(record["initial"] == init and record["gap"] < 2.e-6 and
              len(record["loss"]) == 3 and digest(OUT/(k+".npz")) == record["sha"],
              "训练输入哈希、前向核验或输出异常")
        check(record["activation"] == ("identity" if k.removesuffix("_pre").endswith("I") else "SiLU"),
              "网络结构标注错误")


def audit():
    p, f = read(PLAN), read(MODEL)
    check(f["protocol"] == code_hash(LOCK), "训练锁变化")
    rows = {k: read(OUT/(k+".json")) for k in f["files"]}
    validate_records(rows, p)
    check({k: r["sha"] for k, r in rows.items()} == f["files"], "模型摘要改变")
