"""独立在线入口必须重现实测开发结果，不允许完整发射帧进入。"""
import json
import numpy as np
import pytest

from measured_eme.observations import ROOT
from measured_eme.online import OnlineReceiver
from measured_eme.receiver import A, N


def test_inputs_and_data_shape():
    receiver = OnlineReceiver(10,.2)
    x = np.sign(np.cos(np.arange(N)**2))
    pilot = x[receiver.layout.pilots]
    with pytest.raises(ValueError):
        receiver.step(x,x)
    with pytest.raises(ValueError):
        receiver.step(x,1j*np.ones(A))
    with pytest.raises(ValueError):
        receiver.step(np.r_[x,x],pilot)
    with pytest.raises(ValueError):
        receiver.step(x*np.nan,pilot)
    assert receiver.model.weights is None
    z,d = receiver.step(x*(1+.2j),pilot)
    assert z.shape == (768,)
    assert np.isfinite(z).all()
    assert sum(d["q_mass"]) == pytest.approx(1.)


def test_all_recordings_match_standalone():
    root = ROOT/"docs/results"
    reference = [json.loads(s) for s in (root/"eme_drift_dev02/frames.jsonl").read_text().splitlines()]
    match = {(r["session"],r["frame"]):r for r in reference
             if r["session"].startswith("real_") and r["mode"]=="joint" and r["history"]=="reset"}
    assert len(match) == 166
    data = json.loads((root/"eme_online_dev01/result.json").read_text(encoding="utf8"))
    for session in data["results"]:
        assert session["sync"]["raw_shift"] == session["sync"]["shift"]
        assert sum(frame["errors"] for frame in session["frames"]) == session["errors"]
        assert session["ber"] == pytest.approx(session["errors"]/session["bits"])
        for frame in session["frames"]:
            ref = match.pop((f'real_{session["rate"]}k',frame["frame"]))
            assert ref["errors"] == frame["errors"]
            assert ref["bits"] == frame["bits"]
            assert ref["hz"] == pytest.approx(frame["hz"],abs=1e-10)
    assert not match
