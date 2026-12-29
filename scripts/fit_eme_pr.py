"""从已训练的接收谱、校准曲线及研究点一百径功率表复建 PR。"""
import argparse
import json
from pathlib import Path

import numpy as np

from eme_projection.prior import BUNDLE,fit
from lunar_transition.model import Offline

SAVED = BUNDLE.parents[1]/"eme_projection_fit01"


def reproduce(dest=None):
    models, desc = fit()
    model = models["PR"]
    reference = Offline.load(SAVED/"PR.npz")
    expected = json.loads((SAVED/"summary.json").read_text(encoding="utf8"))
    if desc.keys()!=expected.keys():
        raise ValueError("拟合摘要字段不一致")
    for name,v in desc.items():
        np.testing.assert_allclose(v,expected[name],rtol=1.e-12,atol=1.e-15)
    for name in ("mass","centers","alpha","discount"):
        np.testing.assert_allclose(getattr(model,name),getattr(reference,name),rtol=1.e-12,atol=1.e-15)
    if dest is not None:
        if dest.suffix!=".npz":
            raise ValueError("输出路径需以 .npz 结尾")
        model.save(dest)
        np.testing.assert_array_equal(Offline.load(dest).mass,model.mass)
    return desc


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--dest",type=Path,help="可选，写入新的参数文件，拒绝覆盖")
    print(json.dumps(reproduce(cli.parse_args().dest),indent=2))
