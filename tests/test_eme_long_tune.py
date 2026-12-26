"""完全同等的标尺和训练日边界。"""
import numpy as np
from eme_long.tune import read, PLAN, select, sources, RULE, dispatch


def test_tune_excludes_check_examples_and_breaks_ties():
    plan = read(PLAN)
    assert len(sources(plan))==len(plan["seeds"])==11
    ns = np.tile([.03,.1,.3,1.],(11,1))
    err = np.full((11,4,15),100)
    err[:8,:,0] = 99
    err[:8,:,4] = 101
    err[:8,:,8] = 98
    err[8:,:,2] = 0
    r = select(plan,err,ns,ns[0])
    assert [r["discount"][k][0] for k in plan["kinds"]]==[.25,.25,.75,.5,.5]
    assert r["selected_errors"][-1][0][0] == 100


def test_edge_and_joint_share_frame_zero_and_discount():
    y = np.exp(2j*np.pi*np.arange(2048).reshape(2,-1)**2/827)
    pilots = np.sign(np.sin(.25+np.arange(448))).reshape(2,224)
    answers = []
    for k in ("edge","track"):
        b,d = dispatch("track",15.,read(RULE),.5,(k,.25),y,pilots)
        assert np.all(d["beta"]==.25)
        answers.append(b[0])
    assert np.array_equal(*answers)
