"""初次启动前登记。新清单内的 seed 字段不应被当作历史评估记录。"""
from eme_neural.data import ROOT, OUT, REGISTRY, PLAN, check, read, reserve, digest
from eme_neural.run import LOCK, fingerprint


def register():
    info=read(LOCK)
    h=digest(LOCK)
    p=read(PLAN)
    check(info["files"]==fingerprint(), "清单已变")
    check(not any((OUT/k).exists() for k in ("trace","real","summary.json")),
          "只能在第一次评估之前使用")
    check(not any(x["experiment"]==p["experiment"]+"_evaluation"
                  for x in read(REGISTRY)["experiments"]), "禁止重复登记")
    seeds=[v["seed"] for v in info["items"]]
    check(seeds==list(range(p["evaluation_seed"],p["evaluation_seed"]+76)),
          "编号与预先指定范围不一致")
    # 在全库历史扫描期间仅将尚未执行的清单置于协议目录。其他文件均保留参与原登记逻辑。
    temp=ROOT/"docs/protocols/eme_abc02_receive.lock.json"
    check(not temp.exists(), "检查上次操作状态")
    LOCK.rename(temp)
    try:
        reserve("evaluation",seeds,dict(lock=h))
    finally:
        temp.rename(LOCK)
    check(digest(LOCK)==h, "清单摘要改变")


if __name__=="__main__":
    register()
