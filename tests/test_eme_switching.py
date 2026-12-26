"""验证配对时刻、事件频率分组和对照方向。"""
import numpy as np
from eme_switching.run import group,compute,read,PLAN


def test_positions_balanced():
    a = np.stack([group(i) for i in range(21)])
    for k in range(3):
        assert np.all((a==k).sum(0)==7) and np.all((a==k).sum(1)==2)


def test_mixed_frame_and_impact():
    e = np.zeros((21,4,6,3,3,160),np.int16)
    for i in range(21):
        for j,k in enumerate(group(i)):
            t = 80+int(j!=0)
            e[i,:,j,1:,0,t:t+15] = k+1
            e[i,:,j,1:,2,t:t+15] = 4
            if j!=0:
                e[i,:,j,1:,:,80] = 100
    s = compute(e,read(PLAN),np.array(["d"+str(i%5) for i in range(21)]))
    for k,r in zip(("step_3","step_7","step_11","old","extra"),(1,2,3,4,2),strict=True):
        assert np.isclose(s["tests"][k]["difference"],r/768)
        assert s["tests"][k]["supported"]
    assert np.allclose(np.array(s["by_amplitude"]["7"])[:,1,0],2/768)
    assert not np.any(s["natural"])
