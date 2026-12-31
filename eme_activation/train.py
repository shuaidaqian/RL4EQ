"""在已有 32 个仿真样本和 33 个实测监督窗口上成对训练。只更换隐藏激活。"""
import argparse
import gc
from time import monotonic
import numpy as np

from eme_neural import fit as original
from eme_transfercheck.fit import slim
from eme_stress.run import finish
from .common import (LOCK, MODEL, OUT, PLAN, REGISTRY, SECOND, check, code_hash, digest, head,
                     manifest, read, register, require_commit, save, verify, write)

from .weights import audit, deploy, initial_hashes, validate_records

torch, nn = original.torch, original.nn


def initialize(seed, name, width, device):
    torch.manual_seed(seed)
    model = original.net(name[0], width)
    if name.endswith("I"):
        model[1] = nn.Identity()
        model[3] = nn.Identity()
    return model.to(device)


def train_one(name, samples, early, prior, p, cfg, device):
    tag = name+"_pre" if early else name
    f, m = OUT/(tag+".npz"), OUT/(tag+".json")
    if m.exists():
        check(digest(f) == read(m)["sha"], "已有训练成果损坏")
        return read(m)
    learners = [initialize(seed, name, cfg["width"], device) for seed in p["starts"]]
    initial = initial_hashes(original.export(learners))
    if prior is not None:
        with np.load(OUT/(name+"_pre.npz"), allow_pickle=False) as source:
            raw = dict(source)
            check(initial_hashes(raw) == prior["finish"], "前半阶段衔接有误")
            original.load(learners, raw)
    start = initial_hashes(original.export(learners))
    history = [original.update(net, name[0], early, samples, cfg, seed)
               for net, seed in zip(learners, p["starts"], strict=True)]
    raw = original.export(learners)
    pars = deploy(name, raw)
    gap = original.verify(learners, name[0], samples, pars)
    check(np.isfinite(history).all() and all(np.isfinite(x).all() for x in raw.values()),
          "训练出现非有限值")
    if not f.exists():
        save(f, **raw)
    with np.load(f, allow_pickle=False) as z:
        check(set(z.files) == set(raw) and all(np.array_equal(z[k], v) for k, v in raw.items()),
              "网络参数与重现内容不符")
    epochs = cfg["pre_epochs" if early else "cal_epochs"]
    info = dict(name=name, activation="identity" if name.endswith("I") else "SiLU",
                initial=initial, start=start, finish=initial_hashes(raw), rows=len(samples),
                steps=((len(samples)+cfg["batch"]-1)//cfg["batch"])*epochs, epochs=epochs,
                loss=history, gap=gap, sha=digest(f))
    write(m, info)
    return info


def train():
    verify()
    require_commit()
    p, cfg = read(PLAN), read(original.FIT)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(3)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    old = read(SECOND/"fit.json")["settings"]
    check((device, str(torch.__version__)) == (old["device"], old["torch"]), "原训练环境不符")
    label = register("training", p["starts"])
    run = OUT/"training.run.json"
    if not run.exists():
        write(run, dict(commit=head(), device=device, torch=str(torch.__version__), protocol=code_hash(LOCK)))
    check(read(run)["protocol"] == code_hash(LOCK), "运行时输入改变")
    t, rows = monotonic(), {}
    names = p["base"][1:-1]
    for sim in (True, False):
        data = original.inputs(sim, device)
        subset = data if sim else slim(data)
        for k in names:
            mode = k.removesuffix("I")
            if mode.endswith("0") or mode.endswith("R") == sim:
                continue
            rows[k+"_pre"] = train_one(k, subset, True, None, p, cfg, device)
            print("前段", k, round(monotonic()-t, 1), flush=True)
        del subset
        if not sim:
            for k in names:
                rows[k] = train_one(k, data, False, rows.get(k+"_pre"), p, cfg, device)
                print("末段", k, round(monotonic()-t, 1), flush=True)
        del data
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()
    verify()
    validate_records(rows, p)
    write(MODEL, dict(protocol=code_hash(LOCK), files={k: r["sha"] for k, r in rows.items()}))
    audit()
    finish(REGISTRY, label, "completed", "第二轮训练样本成对重训，三初始化、六条路线、两种激活。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("seal", "run", "audit"))
    arg = parser.parse_args()
    if arg.mode == "seal":
        write(LOCK, manifest())
    elif arg.mode == "run":
        train()
    else:
        verify()
        audit()
