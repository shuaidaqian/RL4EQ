"""按原始轨迹、日期和信噪比分析正负增量。各站用同一组预先确定的方向。"""
import argparse
import numpy as np

from eme_recovery.analysis import sign_tests
from .common import EVAL, OUT, PLAN, check, methods, read, verify, write
from .run import audit, evaluation_lock, items, unpack

POP = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(1, dtype=np.int64)


def pairs(p):
    refs = [("A", b) for b in p["base"][1:]+p["mix"]+p["protect"]]
    refs.extend((b[1:], b) for b in p["mix"])
    refs.extend((("C", "GC"), ("F", "C"), ("B", "C"), ("CR", "C"), ("C0", "C"),
                 ("GCM", "TCM"), ("TC", "TCM"), ("TC0", "TCR"), ("TF", "TC0")))
    return list(dict.fromkeys([tuple(a) for a in p["tests"]]+refs))


def one_record(group, row, p):
    e, meta = unpack(group, row, p)
    arms = methods(p)
    n = row["frames"]
    net = POP[e].sum(-1)
    windows = {"all": slice(0, n), "early": slice(0, 5), "late": slice(n-n//2, n)}
    record = {name: dict(errors=net[:, :, ix].sum(-1), nll=meta["nll"][:, :, ix].sum(-1),
                         frames=ix.stop-ix.start, corrected=[], introduced=[])
              for name, ix in windows.items()}
    for before, after in pairs(p):
        a, b = e[:, arms.index(before)], e[:, arms.index(after)]
        good, bad = POP[a & ~b].sum(-1), POP[b & ~a].sum(-1)
        for name, ix in windows.items():
            record[name]["corrected"].append(good[:, ix].sum(-1))
            record[name]["introduced"].append(bad[:, ix].sum(-1))
    return record


def totals(records, ids, ix, win, p):
    arms = methods(p)
    chosen = [records[k][win] for k in ids]
    count = np.stack([v["errors"][ix].sum(0) for v in chosen])
    ce = np.sum([v["nll"][ix].sum(0) for v in chosen], axis=0)
    corrected = np.sum([np.asarray(v["corrected"])[:, ix].sum(1) for v in chosen], axis=0)
    introduced = np.sum([np.asarray(v["introduced"])[:, ix].sum(1) for v in chosen], axis=0)
    size = np.array([v["frames"]*768*len(ix) for v in chosen], dtype=np.int64)
    n = int(size.sum())
    check(n > 0 and np.isfinite(ce).all(), "无有效计分位")
    results = {}
    for i, (u, v) in enumerate(pairs(p)):
        delta = count[:, arms.index(u)]-count[:, arms.index(v)]
        gain = int(delta.sum())
        check(gain == corrected[i]-introduced[i], "纠正和引入错误没有闭合")
        omit = gain-delta
        results[u+"_"+v] = dict(net=gain, corrected=int(corrected[i]), introduced=int(introduced[i]),
                                 wins=int((delta > 0).sum()), ties=int((delta == 0).sum()),
                                 losses=int((delta < 0).sum()), per_million=gain*1.e6/n,
                                 equal_per_million=float((delta/size).mean()*1.e6),
                                 leave=[int(omit.min()), int(omit.max())] if len(ids) > 1 else [],
                                 per_track=delta.tolist())
    return dict(bits=n, ids=ids, errors=dict(zip(arms, count.sum(0).tolist(), strict=True)),
                nll=dict(zip(arms, (ce*768/n).tolist(), strict=True)), changes=results)


def analyze(group):
    verify()
    p = read(PLAN)
    check(evaluation_lock() == read(EVAL), "校准参数不符")
    summary = read(OUT/(group+".json"))
    check(audit(group) == summary, "归档无法复核")
    specs = items(group)
    data = {r["id"]: one_record(group, r, p) for r in specs}
    ids = list(data)
    primary = [0] if group == "real" else p["primary"]

    def main(key):
        return totals(data, list(key), primary, "all", p)

    answer = {"all": main(ids), "early": totals(data, ids, primary, "early", p),
              "late": totals(data, ids, primary, "late", p)}
    if group == "real":
        longest = max(specs, key=lambda r: r["frames"])["id"]
        answer["short"] = main(k for k in ids if k != longest)
        answer["longest"] = main([longest])
        return answer
    for i, db in enumerate(p["snr"]):
        answer[str(db)] = totals(data, ids, [i], "all", p)
    for band in ("boundary", "high"):
        answer[band] = totals(data, ids, p[band], "all", p)
    dates = np.array([k[:8] for k in ids])
    answer["days"] = {day: main(k for k in ids if k[:8] == day) for day in sorted(set(dates))}
    if group == "wsrt":
        for name, match in (("extra", False), ("shared", True)):
            answer[name] = main(r["id"] for r in specs if r["shared"] == match)
        check(len(answer["extra"]["ids"]) == 7 and len(answer["shared"]["ids"]) == 9,
              "同发或独有时刻数不符")
    diff = answer["all"]["changes"]
    tests = {a+"_"+b: np.asarray(diff[a+"_"+b]["per_track"]) for a, b in p["tests"]}
    answer["tests"] = sign_tests(tests, dates)
    for name, result in answer["tests"].items():
        check(result["wins"] == diff[name]["wins"] and result["ties"] == diff[name]["ties"],
              "逐轨迹方向未复现")
        if group == "wsrt":
            result["extra"] = answer["extra"]["changes"][name]["net"]
            result["supported"] = bool(result["supported"] and result["extra"] > 0)
    return answer


def decisions(result, p):
    stations = [result[k] for k in ("stockert", "wsrt")]
    passes = {a+"_"+b: all(v["tests"][a+"_"+b]["supported"] for v in stations)
              for a, b in p["tests"]}
    high = all(st[str(p["snr"][i])]["changes"]["A_TC"]["net"] >= 0
               for st in stations for i in p["high"])
    mid = all(st["boundary"]["changes"]["A_TC"]["net"] >= 0 for st in stations)
    real = result["real"]["all"]["changes"]["A_TC"]["net"] >= 0
    return dict(cross_site=passes, high=high, boundary=mid, real=real,
                candidate=passes["A_TC"] and passes["C_TC"] and high and mid and real,
                pretraining=passes["TCR_TC"] and passes["TC0_TC"])


def all_stats():
    answer = {group: analyze(group) for group in ("stockert", "wsrt", "real")}
    answer["decisions"] = decisions(answer, read(PLAN))
    return answer


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group", choices=("wsrt", "stockert", "real", "all"))
    g = parser.parse_args().group
    if g == "all":
        d = all_stats()
        write(OUT/"stats.json", d)
        print(d["decisions"])
    else:
        d = analyze(g)
        print(g, d["all"]["bits"], d["all"]["errors"])
