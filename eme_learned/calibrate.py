"""选取共享的软判决修正曲线和检测轮数。只用训练资料，真实噪声不会进入接收机。"""
from argparse import ArgumentParser
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np

from eme_confidence.inputs import ROOT, digest, read, verify_git, git_head, write_json
from eme_tracks.prepare import groups

PLAN = ROOT / "docs/protocols/eme_learned01.json"
FOLDER = ROOT / "docs/results" / PLAN.stem


def centers(noise):
    x = np.asarray(noise)
    if x.ndim != 2 or x.shape[1] != 4 or not (np.isfinite(x).all() and np.min(x) > 0):
        raise ValueError("训练捕获估噪无效")
    ref = np.exp(np.log(x).mean(0))[::-1]
    if np.any(np.diff(ref) <= 0):
        raise ValueError("训练估噪分档未按预设顺序分离")
    return ref


def index(noise, ref):
    x, ref = np.asarray(noise), np.asarray(ref)
    if (ref.shape != (4,) or not np.isfinite(ref).all() or ref[0] <= 0 or np.any(np.diff(ref) <= 0)
            or not np.isfinite(x).all() or np.any(x <= 0)):
        raise ValueError("估噪或训练中心无效")
    return np.searchsorted(np.sqrt(ref[:-1]*ref[1:]), x, side="left")


def select(errors, noise, ref, levels, rounds):
    # 维度依次为记录、输入档、先验、回归校正、末级检测轮数。各格曝光量相同。
    if errors.shape != (*noise.shape, 2, len(levels), len(rounds)):
        raise ValueError("校准计分维度不符")
    labels = index(noise, ref)
    if len(np.unique(labels)) != 4:
        raise ValueError("存在未观测的估噪分档")
    costs = np.stack([errors[labels == j].sum((0, 1)) for j in range(4)])
    ranking = []
    for r in rounds:
        for ids in combinations_with_replacement(range(len(levels)), 4):
            total = int(costs[np.arange(4), ids, r].sum())
            ranking.append((total, r, sum(ids), ids))
    best, count, _, ids = min(ranking)
    return dict(centers=ref.tolist(), alpha=[levels[i] for i in ids], rounds=count,
                training_errors=best, candidates=len(ranking), damping=.5)


def applied(errors, noise, rule, levels):
    idx = [levels.index(v) for v in rule["alpha"]]
    arm = np.array(idx)[index(noise, rule["centers"])]
    i, j = np.indices(arm.shape)
    return errors[i, j, :, arm, rule["rounds"]]


def archive(cfg, folder):
    selected = groups()["training"]
    summary = read(folder / "summary.json")
    run = read(folder / "run.json")["plan"]
    if (run["snrs"] != cfg["snr_order"] or run["priors"] != cfg["priors"] or run["damping"] != .5
            or run["strengths"] != cfg["alpha_grid"] or run["first_frames"] != 192
            or list(range(run["rounds"]+1)) != cfg["round_grid"] or set(summary) != set(selected)):
        raise ValueError("校准输入与扫描设计不一致")
    noise, errors, diag = [], [], []
    for stamp in selected:
        row = summary[stamp]
        p = folder / (str(row["seed"])+".npz")
        if digest(p) != row["sha256"]:
            raise ValueError("训练结果摘要不一致")
        with np.load(p, allow_pickle=False) as f:
            e, d = f["errors"], f["diagnostics"]
            if (e.shape != (4, 2, 3, 192, 3) or np.min(e) < 0 or np.max(e) > 768 or
                    d.shape != (4, 2, 3, 192, 6) or not np.isfinite(d).all()
                    or not np.all(np.isfinite(f["peak"]) & (f["peak"] <= 1.05e-5))):
                raise ValueError("训练结果范围或残差异常")
            noise.append(row["noise"])
            errors.append(e.sum(-2))
            diag.append(d[:, :, :, 8:].mean(-2))
    return np.array(errors), np.array(noise), np.array(diag)


def learn(cfg, source, e, n, d):
    train, check = source["fit_indexes"], source["check_indexes"]
    if train != list(range(8)) or check != [8, 9, 10]:
        raise ValueError("拟合与校准检查分组无效")
    levels = cfg["alpha_grid"]
    rule = select(e[train], n[train], centers(n[train]), levels, cfg["round_grid"])
    chosen = applied(e, n, rule, levels)
    if rule["training_errors"] != int(chosen[train].sum()):
        raise ArithmeticError("拟合与应用结果不同")
    rows = {}
    for mode, ids in (("train", train), ("check", check)):
        a = d[ids].mean(0)
        rows[mode] = dict(bits_per_condition=len(ids)*192*768,
                          all_errors=e[ids].sum(0).tolist(),
                          selected_errors=chosen[ids].sum(0).tolist(),
                          selected_per_session=chosen[ids].tolist(),
                          error_to_reported=(a[..., 0]/a[..., 1]).tolist(),
                          early_ratio=(a[..., 2]/a[..., 3]).tolist(),
                          endpoint_mse=a[..., 0].tolist(), mean_iterations=a[..., 4].tolist())
    return rule, rows


def main(dest):
    cfg = read(PLAN)
    folder = ROOT / "docs/results" / cfg["sweep"]
    source = ROOT / "docs/protocols" / (cfg["sensors"]+".json")
    paths = (Path(__file__).resolve(), PLAN, source, folder / "run.json", folder / "summary.json")
    hashes = {p.relative_to(ROOT).as_posix(): digest(p) for p in paths}
    verify_git(list(hashes))
    rule, stats = learn(cfg, read(source), *archive(cfg, folder))
    dest.mkdir(parents=True)
    write_json(dest / "rule.json", rule)
    write_json(dest / "results.json", stats)
    write_json(dest / "run.json", dict(commit=git_head(), inputs=hashes, rule=digest(dest / "rule.json")))
    print(rule)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=FOLDER)
    main(parser.parse_args().output)
