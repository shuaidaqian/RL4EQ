"""核查 6 秒周期假设，只在先验规定的窗口搜索已知前缀。"""
import argparse
import json
from pathlib import Path

import numpy as np

from eme_bridge.replay import git_head, write_json
from eme_zenodo.archive import items, SPLIT
from eme_zenodo.front import transmitter, labels, observe, SearchSamples, downsample
from measured_eme.precursor import projected
from measured_eme.rates import acquisition_noise
from measured_eme.recording import FS, BASE, N, locate, matched


PLAN = SPLIT.parent/"eme_repeat_capture01.json"


def candidates(plan):
    selected = {}
    for item in items():
        duration = item["bytes"]/(8*FS)
        slots = [k for k in plan["offset_seconds"] if duration-k>=plan["minimum_s"]]
        if slots:
            selected[item["session"]] = slots
    if selected != plan["slots"]:
        raise ValueError("时隙与原始文件长度不符")
    return selected


def segment(raw, offset):
    return raw[offset*FS:(offset+6)*FS]


def probe(plan, raw, rate, header, length):
    if header.shape!=(N,) or length!=2500*rate or rate not in (10,40):
        raise ValueError("已知头部或长度不符")
    k = BASE//(1000*rate)
    # 最早允许回波减 1 ms 先导余量，再加一个已知头的长度。
    budget = round((plan["echo_s"][0]-.001)*BASE)+N*k
    s = SearchSamples(raw[:budget*10])
    direct, _, dpeak = locate(s,k,header,*plan["direct_s"])
    if dpeak < plan["direct_min"]:
        return dict(status="no_direct",direct_peak=dpeak,last_search=s.stop,budget=budget)
    echo, hz, peak = locate(s,k,header,*plan["echo_s"])
    lag = (echo-direct)/BASE
    result = dict(direct=direct,direct_peak=dpeak,echo=echo,peak=peak,common_hz=hz,lag_s=lag,
                  last_search=s.stop,budget=budget)
    if peak < plan["echo_min"] or not plan["lag_s"][0]<=lag<=plan["lag_s"][1]:
        return dict(status="no_echo",**result)
    shift,_ = projected(header,matched(s,k,echo,hz,3*N//4),rate)
    origin = echo-shift*k
    if origin<0 or budget>origin+N*k or s.stop>budget:
        raise ValueError("预检超过已知头部")
    block = matched(downsample(raw,origin,origin+N*k),k,0,hz,N)
    scale = float(np.sqrt(np.mean(abs(block)**2)))
    count = 512 if rate==10 else N
    noise = acquisition_noise(header[:count],block[:count]/scale,round(11.6*rate)+1)
    if not 0 < noise < np.inf or not 0 < scale < np.inf:
        raise ArithmeticError("噪声或幅度非法")
    n = min(length//N,(len(raw)//10-origin)//(N*k))
    if n<2:
        raise ValueError("回波过短")
    result.update(shift=shift,origin=origin,header_stop=origin+N*k,last_search=s.stop,k=k,
                  noise=noise,rms=scale,frames=n-1,complete=n==length//N)
    return dict(status="captured",**result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    output = parser.parse_args().output
    plan = json.loads(PLAN.read_text(encoding="utf8"))
    schedule = candidates(plan)
    rows = []
    for item in items():
        name = item["session"]
        if name not in schedule:
            continue
        x,size = transmitter(item)
        header = labels(x,size,np.arange(N))
        raw = observe(item)
        for offset in schedule[name]:
            sample = segment(raw,offset)
            try:
                result = probe(plan,sample,item["rate"],header,len(x)//size)
            except (ArithmeticError,ValueError) as exc:
                result = dict(status="failed",reason=str(exc))
            rows.append(dict(session=name,rate=item["rate"],offset=offset,**result))
            print(name,offset,result["status"],result.get("frames"),flush=True)
    output.mkdir(parents=True)
    write_json(output/"preflight.json",dict(plan=plan,commit=git_head(),rows=rows))


if __name__=="__main__":
    main()
