"""从旧实验按段复算信道均方误差与误码率是否同向，不据此选择新方法参数。"""
import numpy as np

from .common import ROOT, OUT, check, digest, read, write


def diagnose():
    result = {}
    for i in (2, 4, 5):
        folder = ROOT/f"docs/results/eme_abc0{i}"
        rates = [0, 5, 10, 15] if i == 2 else read(ROOT/"docs/protocols/eme_abc04.json")["snr"]
        names = read(ROOT/f"docs/protocols/eme_abc0{min(i, 4)}.json")["arms"]
        check(read(folder/"stats.json")["arms"][:len(names)] == names and names[0] == "A",
              "原始读出次序异常")
        rows = read(folder/"summary.json")["rows"]
        if i != 5:
            rows = rows["trace"]
        check(len(rows) == (16 if i == 5 else 76), "历史轨迹不全")
        a, b = [], []
        for k, meta in rows.items():
            path = folder/"trace"/(k+".npz")
            check(digest(path) == meta["sha256"], "旧实验的原始计数改变")
            with np.load(path, allow_pickle=False) as f:
                a.append(f["mse"].mean(-1))
                b.append(np.unpackbits(f["wrong"], axis=-1).sum((-1, -2), dtype=np.int64))
        mse, errors = np.stack(a), np.stack(b)
        check(mse.shape == errors.shape == (len(rows), len(rates), len(names)),
              "既有的估计误差与判决顺序错误")
        study = dict(keys=list(rows), rates=rates, comparisons={})
        for arm in ("B", "C", "F", "CR", "CM"):
            if arm not in names:
                continue
            j = names.index(arm)
            d = []
            for r, level in enumerate(rates):
                orig, adjusted = mse[:, r, 0], mse[:, r, j]
                gain = errors[:, r, 0]-errors[:, r, j]
                better = adjusted < orig
                d.append(dict(snr=level, mse_reduction=float(1-adjusted.sum()/orig.sum()),
                              net=int(gain.sum()), mse_wins=int(better.sum()),
                              ber_wins=int((gain > 0).sum()), ties=int((gain == 0).sum()),
                              conflicts=int((better & (gain < 0)).sum()),
                              conflict_keys=[k for k, keep in zip(rows, better & (gain < 0), strict=True)
                                             if keep]))
            study["comparisons"][arm] = d
        result[str(i)] = study
    return result


if __name__ == "__main__":
    write(OUT/"diagnosis.json", diagnose())
    print("历史估计误差与误码数已按时段配对")
