"""用逐帧计数复算主要差及其统计单位。"""
import json
from statistics import mean, stdev

import numpy as np
from scipy.stats import t

from eme_frequency.confirmation import check, ROOT


def test_grid_confirmation():
    folder = ROOT/"docs/results/eme_grid_confirm01"
    s = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    assert s==check(folder)
    with np.load(folder/"frames.npz", allow_pickle=False) as archive:
        raw, truth = archive["data"], archive["offsets"]
    info = json.loads((folder/"audit.json").read_text(encoding="utf8"))["sessions"]
    bits, delays = [], []
    for record, reference, run in zip(raw, truth, info, strict=True):
        bits.append((int(record["errors"][:, 0].sum())-int(record["errors"][:, 1].sum()))/(640*4*768))
        event_diff = []
        for sample in run["path"]["events"]:
            start = sample//1024+1
            for snr in range(4):
                first = []
                for arm in range(2):
                    error = abs(record["hz"][snr, arm]-reference)[start:start+80]
                    ok = [np.mean(error[i:i+5])<=1.5 for i in range(0, 80, 5)]
                    first.append(next((i for i in range(14) if all(ok[i:i+3])), 14))
                event_diff.append(first[0]-first[1])
        if event_diff:
            delays.append(mean(event_diff))
    assert len(delays)==16 and len(bits)==32
    for key, values in (("ber", bits), ("wait", delays)):
        r = s["primary"][key]
        np.testing.assert_allclose(r["per_session"], values, atol=1e-13)
        limit = mean(values)-t.isf(.025, len(values)-1)*stdev(values)/np.sqrt(len(values))
        assert abs(limit-r["lower"])<1e-12 and (limit>0)==r["supported"]
