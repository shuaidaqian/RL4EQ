"""第四轮的输入、版本和实验编号。接收端不依赖离线标签。"""
from evaluation.seed_registry import reserve_seeds
from eme_neural.data import (ROOT, REGISTRY, PR, OUT as SECOND, CACHE as TRAIN, PLAN as ORIGINAL_PLAN,
                             ARCHIVE, LAYOUT, check, code_hash, digest, finish, head, read, save, write)

PLAN=ROOT/"docs/protocols/eme_abc04.json"
OUT=ROOT/"docs/results/eme_abc04"
CACHE=ROOT/"artifacts/eme_abc04"
THIRD=ROOT/"docs/results/eme_abc03"
FIRST=ROOT/"docs/results/continual_v2_physical_mapping_20261119/audit.json"
PROJECTED=ROOT/"docs/results/eme_projection_fit01/summary.json"
TRAIN_DAY=ROOT/"docs/results/eme_tracks_train01/training.json"
MODULE=ROOT/"eme_calibrated_prior"


def hashes(files):
    return {x.relative_to(ROOT).as_posix():code_hash(x) for x in files}


def reserve(kind,seeds,manifest):
    name=read(PLAN)["experiment"]+"_"+kind
    previous=[r for r in read(REGISTRY)["experiments"] if r["experiment"]==name]
    if not previous:
        reserve_seeds(ROOT,experiment=name,seeds=seeds,
                      purpose="training" if kind=="training" else "development",
                      details=dict(commit=head(),files=manifest))
    else:
        r=previous[0]
        check(len(previous)==1 and r["status"]=="running" and r["seeds"]==seeds
              and r["details"]["files"]==manifest,"不允许复用历史或改变运行中的输入")
    return name
