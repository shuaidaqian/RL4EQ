"""第八轮的输入、来源与刺激登记。训练和评估在各自封存之后登记。"""
import subprocess

import numpy as np

from eme_abc.common import ARCHIVE, PR, REGISTRY, ROOT, check, code_hash, digest, head, read, save, write
from eme_calibrated_prior import run as fourth
from eme_neural.data import LAYOUT, PLAN as SECOND, training_plan
from eme_neural.run import binary_hash, real
from eme_sitecheck import run as fifth
from eme_sitecheck.sources import CACHE as WSRT
from evaluation.seed_registry import reserve_seeds

PLAN = ROOT/"docs/protocols/eme_abc08.json"
LOCK = PLAN.with_suffix(".lock.json")
OUT = ROOT/"docs/results"/PLAN.stem
FIT = OUT/"fit.json"
EVAL = OUT/"evaluation.lock.json"
CACHE = ROOT/"artifacts"/PLAN.stem


def methods(p):
    return p["base"]+p["mix"]+p["protect"]


def sources(p, group):
    if group == "training":
        conf = read(SECOND)
        rows = [k for k in training_plan(conf) if k["src"] != "sim"]
        check(len(rows) == 33 and len(p["cal_first"]) == 3, "训练窗数量有变")
        for i, r in enumerate(rows):
            start = p["cal_first"][i % 3]
            check(r["id"].startswith(p["train_day"]) and all(
                start+(p["cal_frames"]+p["acquisition"])*1024+5000 < first or
                first+(conf["train_frames"]+conf["acquisition"])*1024+5000 < start
                for first in conf["first"]), "校准窗与原始监督相交")
            yield dict(id=r["id"], src=r["src"], sha=r["sha"], span=r["span"],
                       first=start, frames=p["cal_frames"], stimulus=p["cal_stimulus"]+i)
        return
    check(group in ("stockert", "wsrt"), "未知的探测来源")
    wsrt = group == "wsrt"
    prior = read(fifth.LOCK if wsrt else fourth.PRIOR)["items"]
    check(len(prior) == (16 if wsrt else 76), "非训练日来源不全")
    earlier = read(fifth.PLAN if wsrt else SECOND)
    start = p["eval_first"]
    for i, r in enumerate(prior):
        first = earlier["first"] if wsrt else r["first"]
        check(not r["id"].startswith(p["train_day"]) and
              first+(earlier["frames"]+p["acquisition"])*1024+5000 < start and
              start+(p["frames"]+p["acquisition"])*1024+5000 < read(fourth.PLAN)["eval_first"],
              "跨日期或评价窗有误")
        yield dict(id=r["id"], src="wsrt" if wsrt else r["src"], sha=r["sha"], span=r["span"],
                   first=start, frames=p["frames"], shared=r.get("shared", False),
                   stimulus=p[group+"_stimulus"]+i)


def trajectory(item):
    folder = WSRT/"tracks" if item["src"] == "wsrt" else ARCHIVE/item["src"]
    path = folder/(item["id"].split("_")[0]+".npy")
    check(digest(path) == item["sha"], "原始复轨迹校验失败")
    h = np.load(path, allow_pickle=False)
    check(h.shape == (2400, 581) and
          item["first"]+(item["frames"]+read(PLAN)["acquisition"])*1024+5000 < len(h)*500,
          "时域观测超出原始轨迹")
    return h


def manifest():
    p = read(PLAN)
    check(fifth.manifest() == read(fifth.LOCK)["files"], "历史方法或实测元数据改变")
    check(p["base"] == read(fourth.PLAN)["arms"][:8]+["CM"] and
          p["mix"] == ["T"+k for k in p["base"][1:]] and p["protect"] == ["GC", "GCM"] and
          len(set(methods(p))) == len(methods(p)), "对照方法不符")
    check(all(k in methods(p) for pair in p["tests"] for k in pair) and
          all(p[k] == read(fourth.PLAN)[k] for k in ("primary", "boundary", "snr", "acquisition")),
          "检验或档位错误")
    mod = ROOT/"eme_scorecal"
    files = [PLAN, SECOND, fourth.PRIOR, fourth.LOCK, fifth.LOCK, real.OUT/"run.json",
             real.OUT/"summary.json", fourth.OUT/"summary.json", ROOT/"eme_abc/common.py",
             ROOT/"eme_age/receiver.py", ROOT/"eme_recovery/analysis.py",
             ROOT/"eme_neural/receiver.py", ROOT/"eme_neural/feature.py",
             *[mod/f for f in ("__init__.py", "common.py", "receiver.py", "fit.py", "run.py")]]
    table = {f.relative_to(ROOT).as_posix(): code_hash(f) for f in files}
    table[PR.relative_to(ROOT).as_posix()] = digest(PR)
    return dict(files=table, items={k: list(sources(p, k)) for k in ("training", "stockert", "wsrt")})


def verify():
    check(manifest() == read(LOCK), "第八轮程序或记录发生改变")


def require_commit(extra=()):
    files = [*read(LOCK)["files"], *[p.relative_to(ROOT).as_posix() for p in (LOCK, *extra)]]
    subprocess.run(["git", "ls-files", "--error-unmatch", *files], cwd=ROOT, check=True,
                   stdout=subprocess.DEVNULL)
    subprocess.run(["git", "diff", "--quiet", "HEAD", "--", *files], cwd=ROOT, check=True)


def register(group):
    p = read(PLAN)
    seeds = [r["stimulus"] for r in sources(p, group)]
    name = p["experiment"]+"_"+group
    lock = code_hash(LOCK if group == "training" else EVAL)
    rows = [r for r in read(REGISTRY)["experiments"] if r["experiment"] == name]
    if not rows:
        reserve_seeds(ROOT, experiment=name, seeds=seeds,
                      purpose="training" if group == "training" else p["purpose"],
                      details=dict(commit=head(), lock=lock))
    else:
        check(len(rows) == 1 and rows[0]["seeds"] == seeds and rows[0]["status"] == "running"
              and rows[0]["details"]["lock"] == lock, "拒绝重复登记或复用历史刺激")
    return name
