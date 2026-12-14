"""用独立小矩阵和确定性符号验证预测与均衡。"""
import numpy as np
import pytest
from scipy.linalg import block_diag

from measured_eme.observations import DATA
from measured_eme.receiver import A, B, L, N, GRID, HZ, detect, design, Receiver
from measured_eme.predictive import Predictor, forecast, kernel
from measured_eme.recording import synchronize, BASE


def test_complex_gp_matches_stacked_covariance():
    # 刻意使用非对称频谱和复观测，检验共轭方向。
    l = np.arange(L)
    w = np.zeros((L, len(HZ)))
    w[:, 28], w[:, 37] = l+1, L-l
    w /= w.sum()
    x0 = np.stack([np.cos(l), np.sin(l)])
    x1 = np.stack([np.cos(l/4),np.cos(l/2)])
    y = np.array([1+2j, -3j, 1., .3+1j])
    times = np.array([-N,0,500])
    k = kernel(w, 1.2, .8, times[:,None]-times[None,:])
    u, v, _ = forecast((x0,y[:2]), (x1,y[2:]), .3, k[1,0], k[2:,:2], w.sum(1))
    joint = np.block([[np.diag(b) for b in row] for row in k])
    h = block_diag(x0, x1)
    mat = h @ joint[:2*L,:2*L] @ h.T + .3*np.eye(len(y))
    cross = joint[2*L:,:2*L] @ h.T
    np.testing.assert_allclose(u[0], cross @ np.linalg.solve(mat, y), atol=1e-11)
    np.testing.assert_allclose(v[0], np.trace(joint[2*L:,2*L:] -
                                              cross @ np.linalg.solve(mat, cross.conj().T)))


def test_real_alphabet_detection_identity():
    x = np.sign(np.cos(np.arange(N)))
    taps = np.zeros((N,L),complex)
    taps[:,0] = .6+.8j
    z, residual = detect(taps[:,0]*x, x[:A], taps, .2, np.zeros(N))
    np.testing.assert_allclose(z, x[B:]/1.1)
    assert residual < 1e-10


def test_prefix_is_the_only_label_input():
    x = np.sign(np.cos(np.arange(N)))
    with np.load(DATA/"maps.npz") as maps:
        prior = maps["train_q1"]
    acq = (x[-A:], x[-A:].astype(complex))
    for cls, name in [(Receiver,"joint_history"),(Predictor,"gp_joint")]:
        r = cls(name,prior,acq,.3)
        with pytest.raises(ValueError):
            r.step(x, x)
        with pytest.raises(ValueError):
            r.step(np.r_[x,x], x[:A])
    assert design(x[:A]).shape == (108,117)


def test_replay_sync_on_deterministic_echo():
    # 合成两个不重叠的已知段，已知相对延迟和符号率。不引用实测标签。
    x = np.sign(np.sin(np.arange(1,N+1)**2))
    k = BASE//10000
    s = np.zeros(3*BASE,complex)
    direct, echo = int(.2*BASE), int(2.84*BASE)
    for start, freq in [(direct, 0.),(echo, 135.)]:
        y = np.repeat(x,k)*np.exp(2j*np.pi*freq*np.arange(N*k)/BASE)
        s[start:start+len(y)] = y
    hit = synchronize(s,k,x)
    assert hit["lag_s"] == pytest.approx(2.64, abs=1e-5)
    assert hit["cfo_hz"] == pytest.approx(135, abs=1)
    s[echo+N*k:] = 100.
    assert synchronize(s,k,x) == hit
    assert len(GRID) == 17
