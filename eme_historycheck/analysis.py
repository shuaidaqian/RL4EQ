"""固定同帧同位后分别比较可传播的历史与当帧读出，所有正增量统一表示少错。"""
import argparse
import numpy as np

from .common import OUT, PLAN, check, paired, read, verify, write
from .run import audit

COUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1, dtype=np.int64)


def windows(group, p, n):
    for label, bounds in p["ranges"][group].items():
        if bounds == "last_floor_half":
            yield label, slice(n-n//2, n)
        else:
            first, stop = bounds
            yield label, slice(first-1, stop or n)
    if group == "long":
        for i in range(0, n, p["block"]):
            yield f"block{i//p['block']+1:02d}", slice(i, i+p["block"])


def transitions(a, b):
    """对两个逐位错误掩码统计被纠正与新引入的错误，最后一维为压缩字节。"""
    return np.stack((COUNT[a & ~b].sum(-1), COUNT[b & ~a].sum(-1)), axis=-1)


def single(group, key, p):
    full, anchor = paired(group, key)
    arms = p["arms"]
    m, _, n, _ = full.shape
    moves = {}
    for i, name in enumerate(arms):
        moves["G_"+name] = transitions(anchor[:, i], full[:, i])
    for a, b in p["comparisons"]:
        i, j = arms.index(a), arms.index(b)
        for flag, data in zip(p["states"], (full, anchor), strict=True):
            moves[flag+"_"+a+"_"+b] = transitions(data[:, i], data[:, j])
    counts = np.stack([COUNT[x].sum(-1) for x in (full, anchor)], axis=1)
    answer = {}
    for label, w in windows(group, p, n):
        total = counts[..., w].sum(-1)
        steps = {k: v[:, w].sum(1) for k, v in moves.items()}
        check(w.stop > w.start and all(v.shape == (m, 2) for v in steps.values()),
              "统计时间窗为空或维数错误")
        answer[label] = dict(bits=(w.stop-w.start)*768, counts=total.tolist(),
                             moves={k: v.tolist() for k, v in steps.items()})
    return answer


def combine(parts, label, band, p):
    idx = [band] if band is not None else slice(None)
    bits, errors, moves = [], [], {}
    for r in parts.values():
        one = r[label]
        u = np.array(one["counts"], dtype=np.int64)[idx]
        bits.append(len(u)*one["bits"])
        errors.append(u.sum(0))
        for name, change in one["moves"].items():
            moves.setdefault(name, []).append(np.array(change, dtype=np.int64)[idx].sum(0))
    err = np.array(errors)
    n = sum(bits)
    net, talk = {}, {}

    def compare(name, before, after):
        good, new = np.array(moves[name]).T
        net[name] = delta = before-after
        check(np.array_equal(good-new, delta), "两方向成对计分不符")
        talk[name] = dict(corrected=int(good.sum()), introduced=int(new.sum()),
                          relative=float(delta.sum()/before.sum()) if before.sum() else None)

    arms = p["arms"]
    for i, arm in enumerate(arms):
        compare("G_"+arm, err[:, 1, i], err[:, 0, i])
    for a, b in p["comparisons"]:
        i, j = arms.index(a), arms.index(b)
        suffix = a+"_"+b
        for z, mode in enumerate(p["states"]):
            compare(mode+"_"+suffix, err[:, z, i], err[:, z, j])
        joint = net["joint_"+suffix]
        anchor = net["anchor_"+suffix]
        diff = joint-anchor
        check(np.array_equal(diff, net["G_"+b]-net["G_"+a]), "交互项的两个方向不一致")
        net["I_"+suffix] = diff
        talk["I_"+suffix] = {}
    for name, v in net.items():
        total = int(v.sum())
        omit = total-v
        talk[name].update(net=total, wins=int((v > 0).sum()), ties=int((v == 0).sum()),
                          losses=int((v < 0).sum()), per_million=1.e6*total/n,
                          leave_range=[int(omit.min()), int(omit.max())] if len(v)>1 else [],
                          by_segment=v.tolist())
    totals = err.sum(0)
    check((totals >= 0).all() and (totals <= n).all(), "非法错误数")
    counts = {s: dict(zip(arms, t.tolist(), strict=True)) for s, t in zip(p["states"], totals)}
    return dict(bits=n, errors=counts, changes=talk, names=list(parts))


def trends(parts, band, p):
    idx = [band] if band is not None else slice(None)
    result = {}
    for arm in p["arms"]:
        i = p["arms"].index(arm)
        rows = []
        for x in parts.values():
            def rate(label):
                v = x[label]
                e = np.asarray(v["counts"])[idx]
                return e[:, :, i].sum(0)/(v["bits"]*len(e))

            def gain(label):
                j, a = rate(label)
                return a-j

            later = gain("later")
            # 整段时变信道可能改变早晚难度，自身变化不解释为历史造成。
            rows.append([later, later-gain("emerge"), rate("start")[0]-rate("later")[0],
                         min(gain(tag) for tag in x if tag.startswith("block"))])
        result[arm] = {name: dict(mean=float(v.mean()), wins=int((v > 0).sum()),
                                  ties=int((v == 0).sum()), segments=v.tolist())
                       for name, v in zip(("late", "growth", "natural", "minimum"),
                                          np.asarray(rows).T, strict=True)}
    return result


def analyze(group):
    verify()
    p = read(PLAN)
    output = read(OUT/(group+".json"))
    check(audit(group) == output, "接收归档核对失败")
    parts = {k: single(group, k, p) for k in output["rows"]}
    levels = {"all": None}
    if group == "long":
        levels.update({str(db): i for i, db in enumerate(p["snrs"])})
    result = {}
    for tag, band in levels.items():
        item = {label: combine(parts, label, band, p) for label in next(iter(parts.values()))}
        if group == "long":
            item["trends"] = trends(parts, band, p)
        else:
            longest = max(parts, key=lambda k: parts[k]["all"]["bits"])
            short = {k: v for k, v in parts.items() if k != longest}
            item["short"] = combine(short, "all", None, p)
            item["longest"] = combine({longest: parts[longest]}, "all", None, p)
        result[tag] = item
    check(result["all"]["all"]["bits"] == p[group]["bits"], "计分量不符")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("group", choices=("real", "long"))
    group = cli.parse_args().group
    write(OUT/(group+".stats.json"), analyze(group))
    print("双向逐位与差分恒等式复核完成", group)
