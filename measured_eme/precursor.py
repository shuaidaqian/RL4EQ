"""检查主峰旁瓣引起的早到误判。仅使用已知捕获段。"""
import json
import numpy as np

from .observations import files
from .onset import advance
from .receiver import N
from .recording import STAMPS, read_pair, matched, synchronize


def projected(header, received, span):
    """将各提前候选对主峰序列的投影移除，仍用接收总能量归一化。"""
    if header.shape != (N,) or not 0 < span < N//4 or len(received) != 3*N//4:
        raise ValueError("捕获段形状不符")
    n = len(received)
    base = header[:n]
    candidates = header[np.arange(n)+np.arange(1,span+1)[:,None]]
    residual = candidates - ((candidates @ base)/n)[:,None]*base
    scale = np.sum(residual**2, axis=1)*np.vdot(received,received).real
    scores = abs(residual @ received)**2/np.maximum(scale, 1e-20)
    threshold = np.log(span/.01)/n
    return int(np.flatnonzero(np.r_[True,scores > threshold])[-1]), scores.tolist()


def compare():
    paths = {e["name"]:p for e,p in files("zenodo")}
    result = {}
    for rate in STAMPS:
        x,s,k = read_pair(rate,paths)
        hit = synchronize(s,k,x[:N])
        y = matched(s,k,hit["echo_sample"],hit["cfo_hz"],3*N//4)
        before,threshold,_ = advance(x[:N],y,rate)
        after,scores = projected(x[:N],y,rate)
        result[str(rate)] = dict(raw=before,projected=after,threshold=threshold,scores=scores)
    return result


if __name__ == "__main__":
    print(json.dumps(compare(),indent=2))
