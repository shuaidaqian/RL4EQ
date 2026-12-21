"""核对两份配对开发档案，按来源分开统计。不会读取预留记录或重抽刺激。"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_bridge.replay import write_json
from eme_moments.experiment import digest, read, validate


RESULTS = ROOT / "docs/results"
MODELS = ("eme_tracks_dev01", "eme_pulse_dev02")


def archive(name, base=RESULTS):
    folder = base / name
    plan = read(folder / "run.json")["plan"]
    summary = read(folder / "summary.json")
    if plan != read(ROOT / "docs/protocols" / (name+".json")):
        raise ValueError("开发设置已改变")
    ids = [t.replace("-", "").replace(":", "") for t in read(RESULTS / "eme_direct01/audit.json")]
    arms = plan["arms"]
    sets = {}
    for group, names in (("real", plan["recordings"]), ("old", ids)):
        if set(names) != set(summary[group]):
            raise ValueError("来源不完整")
        members = {}
        for stamp in names:
            row = summary[group][stamp]
            path = folder / (stamp+".npz")
            if digest(path) != row["sha256"]:
                raise ValueError("归档摘要不符")
            with np.load(path, allow_pickle=False) as data:
                a = data["data"]
            validate(a)
            dims = (len(arms), row["frames"])
            if group == "old":
                dims = (len(plan["snrs"]), len(arms), plan["frames"])
            if a.shape != dims or not np.array_equal(a["errors"].sum(-1), row["errors"]):
                raise ValueError("逐帧记录和汇总不一致")
            members[stamp] = a
        sets[group] = members
    return arms, sets, summary


def joint(base=RESULTS):
    a, x, first = archive(MODELS[0], base)
    b, y, second = archive(MODELS[1], base)
    for group in ("real", "old"):
        for name, record in x[group].items():
            for field in (("receive_hash", "pilot_hash", "noise") if group == "real" else ("source",)):
                if first[group][name][field] != second[group][name][field]:
                    raise ValueError("两次开发输入不一致")
            if group == "real":
                with np.load(base / "eme_pulse_dev01" / (name+".npz"), allow_pickle=False) as archive_data:
                    if not np.array_equal(y[group][name][:-1], archive_data["data"]):
                        raise ValueError("修正名称前后逐帧结果不同")
            # 两次的 ref_only 和 arm_only 使用不同参照，不能跨实验拼接。
            for arm in ("track", "hand"):
                for field in ("errors", "first", "hz", "residual"):
                    left = record[field][..., a.index(arm), :]
                    right = y[group][name][field][..., b.index(arm), :]
                    if not np.array_equal(left, right):
                        raise ValueError(f"共同参照未复现 {group} {name} {arm} {field}")
    return (a, x), (b, y)


def stats(arms, sets):
    out = {}
    for group, records in sets.items():
        a = np.concatenate(list(records.values()), axis=-1)
        count = a.shape[-1]*768
        e = a["errors"]
        total = e.reshape(-1, len(arms), e.shape[-1]).sum((0, 2))
        votes = np.array([r["errors"].reshape(-1, len(arms), r.shape[-1]).sum((0, 2))
                          for r in records.values()])
        margin = votes[:, [arms.index("track")]]-votes
        out[group] = dict(bits=int(e.size//len(arms)*768), errors=total.tolist(),
                          per_condition_bits=count, per_condition_errors=e.sum(-1).tolist(),
                          ber_percent=(100*e.sum(-1)/count).tolist(),
                          saved_vs_track=margin.sum(0).tolist(), wins_vs_track=(margin>0).sum(0).tolist(),
                          losses_vs_track=(margin<0).sum(0).tolist(),
                          paired_by_record=[dict(record=k, saved=v.tolist())
                                            for k, v in zip(records, margin, strict=True)])
    return dict(arms=arms, **out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-only", action="store_true")
    opts = parser.parse_args()
    if opts.first_only:
        experiments = [(MODELS[0], archive(MODELS[0])[:2])]
    else:
        experiments = list(zip(MODELS, joint(), strict=True))
    for name, (arms, sets) in experiments:
        result = stats(arms, sets)
        path = RESULTS / name / "paired.json"
        if path.exists():
            if read(path) != result:
                raise ValueError("结果与归档不一致")
        else:
            write_json(path, result)
        print(name, arms)
        for part in ("real", "old"):
            s = result[part]
            print(part, "错误数", s["errors"], "少错", s["saved_vs_track"], "胜", s["wins_vs_track"])
            print(np.round(s["ber_percent"], 4))
