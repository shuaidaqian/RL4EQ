"""不用评估信道或未知测试位，检查第二轮的监督、输入和检测边界。"""
import numpy as np
import pytest

from eme_age.receiver import receive as baseline
from eme_neural.data import PLAN, PR, LAYOUT, read, truth, propagate, training_plan, waveform
from eme_neural.feature import apply, make, project
from eme_neural.receiver import receive, Stream, models, redetect


def test_target_matches_symbol_convolution():
    h=np.zeros((32,581),complex)
    t=np.arange(len(h))
    start, skip, hz = 5000, 319, 4.3
    for tap in (0,11,580):
        h.fill(0.)
        h[:,tap]=np.exp(0.7j*t)*(1+.01*t)
        y=propagate(h,start,np.ones(580+skip+1024))[skip:]
        demod=np.exp(-2j*np.pi*hz*np.arange(1024)/50000)
        expected=np.zeros(581,complex)
        expected[tap]=(y*demod).mean()
        np.testing.assert_allclose(truth(h,start+skip,hz),expected,atol=1.e-13)


def test_minimum_norm_update():
    row=np.array([.91, .36+.4j])
    b=np.arange(1162).reshape(581,2)*.001+1j
    target=np.exp(.6j*b[:,0])
    corrected=project(b,row,target)
    np.testing.assert_allclose(corrected @ row,target,atol=1.e-14)
    np.testing.assert_allclose((corrected-b)@np.array([-row[1].conj(),row[0].conj()]),
                               0.,atol=1.e-14)
    np.testing.assert_array_equal(project(b,row,b@row), b)


def sample(y):
    v=np.linspace(.0001,.02,581)
    return make(y, .3*v, v, .08, 31)


def test_rotation_and_endpoints():
    y=.05*np.exp(.42j*np.arange(581))
    r=np.exp(.9j)
    a,b=sample(y),sample(y*r)
    np.testing.assert_allclose(a[0],b[0],atol=1.e-6)
    assert a[1][0,0]==a[1][-1,-1]==0
    for arm,w in models(tuple(read(PLAN)["arms"])).items():
        np.testing.assert_allclose(apply(a,arm,w)*r,apply(b,arm,w),atol=1.e-6)


def test_neighbor_ablation_and_physical_anchor():
    y=.02*np.exp(.29j*np.arange(581))
    a=sample(y)
    y[48]*=4
    b=sample(y)
    weights=models(("A","S","C"))
    np.testing.assert_array_equal(apply(a,"S",weights["S"])[[47,49]],
                                  apply(b,"S",weights["S"])[[47,49]])
    zeros={k:np.zeros_like(v) for k,v in weights["C"].items()}
    np.testing.assert_allclose(apply(b,"C",zeros),y,atol=1.e-14)
    np.testing.assert_array_equal(apply(b,"B",zeros),np.zeros(581))


def test_frame_boundary():
    s=Stream(12.,.05,("A",))
    for pilots in (np.zeros(224),np.ones(225),np.ones(223)):
        with pytest.raises(ValueError):
            s.step(np.zeros(1024,complex),pilots)
    with pytest.raises(ValueError):
        s.step(np.zeros(1025,complex),np.ones(224))
    assert s.age==0


def test_front_end_and_causality():
    p=read(PLAN)
    item=next(training_plan(p))
    item["frames"]=4
    _,x,y,n=waveform(item,p)
    span,est=item["span"],float(n[1])
    k=x[:,LAYOUT.pilots]
    bits,m,hz,_=receive(span,est,p["arms"],y[1],k,True)
    b,f,_=baseline(PR,span,est,"joint",y[1],k)
    np.testing.assert_array_equal(b,bits[0])
    np.testing.assert_array_equal(f,hz)
    prefix,g,u,_=receive(span,est,p["arms"],y[1,:3],k[:3],True)
    np.testing.assert_array_equal(prefix,bits[:,:3])
    np.testing.assert_array_equal(g,m[:,:3])
    np.testing.assert_array_equal(u,hz[:3])
    # 用原信道重算一遍末级检测，所有输出必须一致。
    s=Stream(span,est,("A",))
    z,_=s.rx.step(y[1,0],k[0])
    alt,_=redetect(s.rx,s.rx.kernel.last,s.rx.message.mean)
    np.testing.assert_array_equal(alt,z)
