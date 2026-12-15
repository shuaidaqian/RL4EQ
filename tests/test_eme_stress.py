"""以解析正弦和可控阶跃检查独立散射仿真，不产生随机会话。"""
import json

import numpy as np
import pytest

from eme_stress.run import ROOT, decode, verify
from eme_stress.wave import Path, N, RATE, phase, scatter


def test_symbolwise_field_against_direct_expression():
    t = np.arange(768)
    h = np.sin(.1*t[:, None] + .32*np.arange(3))
    freq = np.array([[1., 2.1], [-.9, -.54], [3.77, 8.32]])
    amp = np.array([[1.j, -.7], [2.3, .43j], [.1, -.12j]])
    ref = (np.exp(2j*np.pi*t[:, None, None]*freq/RATE)*amp*h[:, :, None]).sum((1, 2))
    for block in (24, 128):
        np.testing.assert_allclose(scatter(h, amp, freq, block), ref, atol=1e-13)


def test_offgrid_switch_preserves_phase_and_ramp():
    p = Path("repeat", 3.31, -3.6, (29, 3*N+421))
    f = p.frequency(6)
    assert np.all(f[:N+29] == p.first) and np.all(f[N+29:4*N+421] == p.last)
    assert np.all(f[4*N+421:] == p.first)
    y = phase(f)
    np.testing.assert_allclose(np.angle(y[1:]*y[:-1].conj())*RATE/(2*np.pi), f[:-1], atol=1e-10)
    r = Path("ramp", 3.31, -3.6, ()).frequency(6)
    assert np.all(r[:N+1] == 3.31) and np.all(np.diff(r[N:])<0) and np.isclose(r[-1], -3.6)


def test_protocol_and_label_free_decode():
    plan = json.loads((ROOT/"docs/protocols/eme_stress_dev01.json").read_text(encoding="utf8"))
    verify(plan)
    with pytest.raises(ValueError):
        verify(dict(plan, scenes=[[0, 1, "fixed"]]*len(plan["seeds"])))
    y = np.exp(.07j*np.arange(2*N)).reshape(2, N)
    pilot = np.sign(np.cos(np.arange(448)**2)).reshape(2, 224)
    z, diag = decode(plan["arms"]["half"], .5, y, pilot)
    assert z.shape == (2, 768) and np.all(diag["errors"]==0)
    assert np.isfinite(diag["hz"]).all() and np.max(diag["residual"]) <= 1.05e-5
