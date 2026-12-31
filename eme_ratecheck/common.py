"""锁定来源、历史捕获、训练产物和本次接收程序，允许在不含原始录波的副本复核。"""
from hashlib import sha256

from eme_abc.common import ARCHIVE, PR, ROOT, check, code_hash, digest, head, read, save, write
from eme_calibrated_prior import run as prior
from eme_transfer import run as old
from eme_transfer.receiver import RANK
from eme_validation import run as validation

PLAN = ROOT / "docs/protocols/eme_abc06.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT / "docs/results" / PLAN.stem
HIST = old.OUT / "summary.json"


def previous():
    # 旧清单中三份文本是原始字节摘要。旧工作树的两份文件仅最后一行是 CRLF。
    # Git 在检出时会统一换行。只在内存中恢复已核对的原始行尾，不替换锁或文件内容。
    rows = validation.manifest()
    for path in ("data/eme/chirp/extra_geometry.json", "docs/protocols/eme_tracks01.json",
                 "eme_tracks/prepare.py"):
        data = (ROOT / path).read_bytes().replace(b"\r\n", b"\n")
        if "extra_geometry" not in path:
            check(data.endswith(b"\n"), "旧文本缺行尾")
            data = data[:-1] + b"\r\n"
        rows[path] = sha256(data).hexdigest()
    check(rows == read(validation.LOCK), "历史参考程序或输入变化")
    for lock in (old.dev.train.LOCK, old.dev.LOCK, old.LOCK):
        for rel, expected in read(lock).items():
            path = ROOT / rel
            value = digest(path) if path.suffix == ".npz" else code_hash(path)
            check(value == expected, f"历史接收版本改变 {rel}")
    check(prior.manifest() == read(prior.LOCK)["files"], "第四轮训练或接收版本变化")


def inputs():
    previous()
    p, q = read(PLAN), read(old.PLAN)
    check(q["source"] == p["source"] and p["span"] == q["span"] and
          p["rank"] == q["rank"] == {str(r): RANK[r] for r in p["rates"]}, "物理设置不符")
    check(p["arms"][:-4] == read(prior.PLAN)["arms"][:11] and
          p["arms"][-4:] == ["BN", "CN", "FN", "CMN"] and
          p["reset"] == ["A", "B", "C", "F"], "接收方法不符")
    all_arms = methods(p)
    check(len(set(all_arms)) == len(all_arms) and
          all(i in all_arms and j in all_arms and i != j for i, j in p["contrasts"]), "对比项无效")
    rows = read(HIST)
    good = [v for v in rows.values() if v["status"] == "captured"]
    counts = dict(files=len(set(v["session"] for v in rows.values())), slots=len(rows),
                  captured=len(good), frames=sum(v["frames"] for v in good),
                  full_slots=sum(v.get("complete", True) for v in good),
                  failed=[k for k, v in rows.items() if v["status"] != "captured"])
    check(counts == p["sample"], "旧捕获清单不符")
    for k, v in rows.items():
        if v["status"] == "captured":
            check(digest(old.OUT / (k + ".npz")) == v["sha256"], "历史输出摘要变化")
    paths = [PLAN, HIST, old.LOCK, old.dev.LOCK, old.dev.train.LOCK, validation.LOCK,
             prior.LOCK, ROOT/"data/eme/camras/bpsk_catalog.json", ROOT/"data/eme/october/catalog.json",
             ROOT/"eme_abc/common.py", ROOT/"eme_neural/feature.py", ROOT/"eme_neural/receiver.py",
             ROOT/"eme_geometry/law.py", *sorted((ROOT/"eme_ratecheck").glob("*.py"))]
    table = {f.relative_to(ROOT).as_posix(): code_hash(f) for f in paths}
    table[PR.relative_to(ROOT).as_posix()] = digest(PR)
    return table


def methods(plan):
    return plan["arms"] + ["R" + k for k in plan["reset"]] + ["GC", "GCM"]


def locked():
    check(inputs() == read(LOCK), "接收、计分或输入已经发生变化")
