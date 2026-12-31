"""第九轮独立登记、封存与恢复。原有随机输入只按已登记的训练监督和波形完整复用。"""
import subprocess
from eme_abc.common import (ARCHIVE, PR, ROOT, REGISTRY, check, code_hash, digest, head, read,
                            save, write)
from eme_neural.data import LAYOUT
from eme_neural.run import binary_hash
from eme_scorecal import common as earlier
from eme_scorecal.run import evaluation_lock
from evaluation.seed_registry import reserve_seeds

PLAN = ROOT/"docs/protocols/eme_abc09.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
CACHE = ROOT/"artifacts"/PLAN.stem
MODEL = OUT/"models.json"
CAL = OUT/"calibration.lock.json"
FIT = OUT/"coefficients.json"
EVAL = OUT/"evaluation.lock.json"
MODULE = ROOT/"eme_activation"
SECOND = ROOT/"docs/results/eme_abc02"
THIRD = ROOT/"docs/results/eme_abc03"


def manifest():
    earlier.verify()
    check(evaluation_lock() == read(earlier.EVAL), "第八轮判决标定版本有变")
    p, q = read(PLAN), read(earlier.PLAN)
    check(p["snr"] == [q["snr"][i] for i in q["primary"]] and p["rate"] == q["rate"] and
          p["acquisition"] == q["acquisition"] and len(set(p["starts"])) == 3, "训练设置不符")
    check(p["base"] == ["A"]+[v for k in p["routes"] for v in (k, k+"I")]+["F"]
          and p["mix"] == ["T"+k for k in p["base"][1:]] and not p["protect"],
          "方法与任务校正顺序不符")
    profile = ROOT/"docs/protocols"/p["profile"]
    check(read(profile)["width"] == 24 and code_hash(profile) ==
          read(SECOND/"fit.json")["settings"][profile.name], "网络训练设置变化")
    files = [PLAN, profile, earlier.LOCK, earlier.EVAL, earlier.FIT, earlier.OUT/"training.json",
             SECOND/"training.json", SECOND/"fit.json", THIRD/"fit.json",
             ROOT/"eme_neural/fit.py", ROOT/"eme_neural/feature.py", ROOT/"eme_transfercheck/fit.py",
             ROOT/"eme_abc/common.py", MODULE/"__init__.py", MODULE/"common.py", MODULE/"train.py",
             MODULE/"weights.py"]
    x = {f.relative_to(ROOT).as_posix(): code_hash(f) for f in files}
    x[PR.relative_to(ROOT).as_posix()] = digest(PR)
    return x


def verify():
    check(manifest() == read(LOCK), "训练版本异常")


def require_commit(extra=()):
    paths = [*read(LOCK), *[f.relative_to(ROOT).as_posix() for f in (LOCK, *extra)]]
    subprocess.run(["git", "ls-files", "--error-unmatch", *paths],
                   cwd=ROOT, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *paths], cwd=ROOT, check=True)


def register(group, seeds):
    name = PLAN.stem+"_"+group
    training = group == "training"
    lock = code_hash(LOCK if training else EVAL)
    rows = [r for r in read(REGISTRY)["experiments"] if r["experiment"] == name]
    if not rows:
        reserve_seeds(ROOT, experiment=name, seeds=seeds,
                      purpose="training" if training else read(PLAN)["purpose"],
                      details=dict(commit=head(), lock=lock))
    else:
        check(len(rows) == 1 and rows[0]["seeds"] == seeds and
              rows[0]["status"] == "running" and rows[0]["details"]["lock"] == lock,
              "拒绝复用历史种子或不同输入")
    return name
