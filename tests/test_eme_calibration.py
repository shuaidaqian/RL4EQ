"""验证频移批处理与退化为单一先验时的一致性。"""
import numpy as np

from measured_eme.blocks import BlockReceiver, Layout, predict
from measured_eme.calibrate import CalibratedReceiver
from measured_eme.observations import DATA
from measured_eme.receiver import N


def test_batch_scores_and_phase():
    x = np.array([[1.,-1.],[1.,1.]])
    y = np.array([.2-.4j,.8+.6j])
    cov = np.array([[[.6,.4]]],complex)
    rot = np.exp(-1j*np.array([[.2,-.2,.8],[-.3,.3,.1]]))
    mean,var,score = predict([(x,y)],.2,cov,cov,score_rows=2,rotations=rot)
    for k,d in enumerate(rot.T):
        u,v,s = predict([(x,y*d)],.2,cov,cov,score_rows=2)
        np.testing.assert_allclose(mean[:,:,k],u)
        np.testing.assert_allclose(var,v)
        np.testing.assert_allclose(score[k],s)


def test_single_candidate_is_original_estimator():
    with np.load(DATA/"maps.npz") as maps:
        w = maps["train_q2"]
    layout = Layout.clusters(4)
    a = BlockReceiver(layout,w,"joint",False,.2)
    b = CalibratedReceiver(layout,[w],"joint",.2,10,frequency=False)
    x = np.sign(np.cos(np.arange(N)**2))
    y = x*(.3+1j)
    pilot = x[layout.pilots]
    np.testing.assert_allclose(a.step(y,pilot)[0],b.step(y,pilot)[0],atol=1e-10)
    assert b.diagnostic()["q_mass"] == [1.]


def test_slow_scores_exclude_unknown_positions():
    with np.load(DATA/"maps.npz") as maps:
        priors = [maps["train_q1"],maps["train_q2"]]
    layout = Layout.clusters(4)
    x = np.sign(np.cos(np.arange(N)**2))
    y = x*(.3+1j)
    pilot = x[layout.pilots]
    a,b = [CalibratedReceiver(layout,priors,"joint",.2,10) for _ in range(2)]
    a.step(y,pilot)
    y[layout.data] *= 2j
    b.step(y,pilot)
    np.testing.assert_array_equal(a.scores,b.scores)
    np.testing.assert_allclose(a.weights.sum(),1.)
    assert 0 < a.retention < 1
