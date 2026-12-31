"""按原始文件聚合重复时段，保留每位得失和共同错误。差值为前者减后者。"""
from collections import defaultdict
import numpy as np

from .common import HIST, OUT, PLAN, check, locked, methods, old, read, write
from .run import audit, load_errors

POPCOUNT = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=-1).sum(1, dtype=np.int64)


def per_file(rows, p):
    """每行是一个时段或指定的帧窗。先合并同文件，再计票。"""
    arms = methods(p)
    pairs = np.array([[arms.index(a), arms.index(b)] for a, b in p["contrasts"]])
    grouped = defaultdict(list)
    for session, x in rows:
        if x.shape[1]:
            grouped[session].append(x)
    files, gains, losses = {}, [], []
    for session, lst in grouped.items():
        a = np.concatenate(lst, axis=1)
        counts = POPCOUNT[a].sum((1, 2))
        files[session] = dict(slots=len(lst), frames=a.shape[1], bits=768*a.shape[1],
                              errors=dict(zip(arms, counts.tolist(), strict=True)))
        left, right = a[pairs[:, 0]], a[pairs[:, 1]]
        gains.append(POPCOUNT[right & ~left].sum((1, 2)))
        losses.append(POPCOUNT[left & ~right].sum((1, 2)))
    if not files:
        return None
    n = sum(v["bits"] for v in files.values())
    err = {arm: sum(v["errors"][arm] for v in files.values()) for arm in arms}
    comparisons = {}
    for (a, b), g, l in zip(p["contrasts"], np.sum(gains, axis=0), np.sum(losses, axis=0), strict=True):
        d = [v["errors"][a]-v["errors"][b] for v in files.values()]
        delta = sum(d)
        check(delta == err[a]-err[b] == int(l)-int(g), "逐位差异与总差不符")
        equal = np.mean([x/v["bits"] for x, v in zip(d, files.values(), strict=True)])
        leave = [delta-x for x in d] if len(d) > 1 else []
        comparisons[a+"-"+b] = dict(delta=delta, corrected=int(g), introduced=int(l),
                                     equal_file_delta=float(equal), wins=sum(x < 0 for x in d),
                                     ties=d.count(0), losses=sum(x > 0 for x in d),
                                     leave_one_range=[min(leave), max(leave)] if leave else [])
    return dict(slots=len(rows), files=len(files), bits=n, errors=err, contrasts=comparisons,
                by_file=files)


def analyze():
    locked()
    p = read(PLAN)
    check(audit() == read(OUT/"summary.json"), "接收记录不符")
    prior_dev = set(read(old.SPLIT)["previous_development"])
    groups = defaultdict(list)
    for key, row in read(HIST).items():
        if row["status"] != "captured":
            continue
        x = load_errors(key, row, p)
        session = row["session"]
        for name in ("all", str(row["rate"])):
            def include(part, block):
                if block.shape[1]:
                    groups[name+"/"+part].append((session, block))
            include("all", x)
            include("first" if row["offset"] == 0 else "later", x)
            if row.get("complete", True):
                include("complete", x)
            if session not in prior_dev:
                include("exclude_old_dev", x)
            include("early", x[:, :p["first_frames"]])
            include("late", x[:, p["late_from"]-1:])
    answer = {name: per_file(rows, p) for name, rows in groups.items()}
    check(answer["all/all"]["bits"] == p["sample"]["frames"]*768, "计分位数不一致")
    return answer


if __name__ == "__main__":
    write(OUT/"stats.json", analyze())
    print("分文件与逐位计分核验通过")
