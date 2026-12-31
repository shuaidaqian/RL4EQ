"""预设的站内配对、四档合并及跨站方向判据。"""
import numpy as np
from eme_recovery.analysis import sign_tests

from .common import CAL, EVAL, OUT, PLAN, check, earlier, read, write
from .calibration import items, model_lock, evaluation_lock
from .run import POP, audit, unpack


def pairs(p):
    all_names = earlier.methods(p)
    extra = [("A", k) for k in all_names[1:]]
    for name in p["routes"]:
        for tag in ("", "T"):
            extra += [(tag+name+"I", tag+name), (tag+"F", tag+name)]
    extra += [(k[1:], k) for k in p["mix"]]
    extra += [(tag+u, tag+v) for tag in ("", "T") for u, v in
              (("B", "C"), ("BR", "CR"), ("CR", "C"), ("C0", "C"),
               ("BR", "B"), ("B0", "B"), ("CRI", "CI"), ("BRI", "BI"), ("CRI", "F"))]
    return list(dict.fromkeys([tuple(x) for x in p["tests"]]+extra))


def summarize(group, row, p):
    e, _ = unpack(group, row, p)
    n = row["frames"]
    arms = earlier.methods(p)
    counts = POP[e].sum(-1)
    bands = {"all": slice(0, n), "early": slice(0, 5), "late": slice(n-n//2, n),
             "last": slice(n-5, n)}
    out = {k: dict(size=(w.stop-w.start)*768, errors=counts[:, :, w].sum(-1), changed=[])
           for k, w in bands.items()}
    for before, after in pairs(p):
        flips = POP[e[:, arms.index(before)] ^ e[:, arms.index(after)]].sum(-1)
        for k, w in bands.items():
            out[k]["changed"].append(flips[:, w].sum(-1))
    return out


def totals(p, rows, ix, window="all"):
    pieces = [d[window] for d in rows.values()]
    bits = np.asarray([q["size"]*len(ix) for q in pieces])
    counts = np.stack([q["errors"][ix].sum(0) for q in pieces])
    flips = sum(np.asarray(q["changed"])[:, ix].sum(1) for q in pieces)
    arms = earlier.methods(p)
    changes = {}
    for j, (a, b) in enumerate(pairs(p)):
        x = counts[:, arms.index(a)]-counts[:, arms.index(b)]
        diff = int(x.sum())
        check(flips[j] >= abs(diff) and (flips[j]+diff) % 2 == 0, "不一致位数和差值不符")
        changes[a+"_"+b] = dict(net=diff, corrected=int((flips[j]+diff)//2),
                                  introduced=int((flips[j]-diff)//2), wins=int((x > 0).sum()),
                                  ties=int((x == 0).sum()), losses=int((x < 0).sum()),
                                  per_million=float(diff*1.e6/bits.sum()),
                                  equal_per_million=float((x/bits).mean()*1.e6),
                                  leave=[int(diff-x.max()), int(diff-x.min())] if len(x) > 1 else [],
                                  per_track=x.tolist())
    return dict(bits=int(bits.sum()), ids=list(rows), changes=changes,
                errors=dict(zip(arms, counts.sum(0).tolist(), strict=True)))


def group_stats(group):
    p = read(PLAN)
    check(read(OUT/(group+".json")) == audit(group), "结果与归档不符")
    specs = items(group)
    rows = {r["id"]: summarize(group, r, p) for r in specs}
    ix = [0] if group == "real" else p["primary"]
    answer = {w: totals(p, rows, ix, w) for w in ("all", "early", "late", "last")}
    if group == "real":
        key = max(rows, key=lambda k: rows[k]["all"]["size"])
        answer["short"] = totals(p, {k: d for k, d in rows.items() if k != key}, ix)
        answer["longest"] = totals(p, {key: rows[key]}, ix)
        return answer
    for i, snr in enumerate(p["snr"]):
        answer[str(snr)] = totals(p, rows, [i])
    answer["high"] = totals(p, rows, p["high"])
    dates = np.array([k[:8] for k in rows])
    answer["days"] = {t: totals(p, {k: r for k, r in rows.items() if k[:8] == t}, ix)
                      for t in sorted(set(dates))}
    if group == "wsrt":
        for name, keep in (("extra", False), ("shared", True)):
            chosen = {r["id"]: rows[r["id"]] for r in specs if r["shared"] == keep}
            answer[name] = totals(p, chosen, ix)
        check(len(answer["extra"]["ids"]) == 7 and len(answer["shared"]["ids"]) == 9,
              "跨站时刻分组有误")
    delta = {u+"_"+v: np.asarray(answer["all"]["changes"][u+"_"+v]["per_track"])
             for u, v in p["tests"]}
    answer["tests"] = sign_tests(delta, dates)
    if group == "wsrt":
        for k, t in answer["tests"].items():
            t["extra"] = answer["extra"]["changes"][k]["net"]
            t["supported"] = bool(t["supported"] and t["extra"] > 0)
    return answer


def decisions(stats, p):
    passes = {u+"_"+v: all(stats[g]["tests"][u+"_"+v]["supported"]
                            for g in ("stockert", "wsrt")) for u, v in p["tests"]}
    return dict(cross_site=passes, replication=passes["TF_TCR"],
                activation=all(passes[k] for k in ("CRI_CR", "F_CR", "TCRI_TCR", "TF_TCR")),
                pretraining=passes["TCR_TC"] and passes["TC0_TC"])


def all_stats():
    check(read(CAL) == model_lock() and read(EVAL) == evaluation_lock(), "封存有变")
    stats = {g: group_stats(g) for g in ("stockert", "wsrt", "real")}
    stats["decisions"] = decisions(stats, read(PLAN))
    return stats


if __name__ == "__main__":
    d = all_stats()
    write(OUT/"stats.json", d)
    print(d["decisions"])
