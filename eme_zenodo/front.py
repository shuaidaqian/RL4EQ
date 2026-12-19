"""在发射参考首 1024 个符号内完成同步和估噪。预检不生成数据判决。"""
import argparse
import json
from pathlib import Path

import numpy as np

from eme_bridge.replay import git_head, write_json
from measured_eme.observations import DATA, digest
from measured_eme.precursor import projected
from measured_eme.rates import acquisition_noise
from measured_eme.recording import locate, matched, BASE, FS, N
from .archive import CATALOG, SPLIT, STORE, checked, items


def transmitter(item):
    name = item["tx"]+"-data"
    src = json.loads((DATA/"sources.json").read_text(encoding="utf8"))["zenodo"]
    row = next(r for r in src if r["name"]==name)
    path = STORE/name
    method, value = row["digest"].split(":")
    if digest(path, method)!=value:
        raise ValueError("发送参考校验失败")
    size = FS//(1000*item["rate"])
    x = np.memmap(path, mode="r", dtype="<c8")
    if len(x)%size:
        raise ValueError("发送参考长度不是整符号")
    f = round(np.angle(np.vdot(x[:size-1], x[1:size]))*FS/(2*np.pi))
    if f!=BASE:
        raise ValueError("已知首符号频率与本振不一致")
    return x, size


def labels(x, size, positions):
    z = np.sign((x[np.asarray(positions)*size]/x[0]).real)
    if not np.isin(z, [-1., 1.]).all():
        raise ValueError("发送符号不符合约定")
    return z.astype(float)


def observe(item):
    name = item["name"][:-4]+"meta"
    metadata = STORE/name
    manifest = json.loads(CATALOG.read_text(encoding="utf8"))["sessions"]
    ref = next(r for r in manifest if r["file"]==name)
    if "md5:"+digest(metadata, "md5")!=ref["checksum"]:
        raise ValueError("原始元数据校验失败")
    fields = json.loads(metadata.read_text(encoding="utf8"))["global"]
    if (fields["camras:tx_file"], fields["core:sample_rate"], fields["core:datatype"])!=(
            item["tx"], FS, "cf32_le"):
        raise ValueError("文件格式或发射配对异常")
    return np.memmap(checked(item), mode="r", dtype="<c8")


def downsample(raw, start, stop):
    if start<0 or stop<=start or 10*stop>len(raw):
        raise ValueError("接收样本不足")
    local = np.exp(-2j*np.pi*np.arange(10)*BASE/FS)
    return raw[start*10:stop*10].reshape(-1, 10) @ local / 10


class SearchSamples:
    """只读取定位函数实际需要的十倍抽取区间，记录访问的最大右端点。"""
    def __init__(self, raw):
        self.raw = raw
        self.stop = 0

    def __len__(self):
        return len(self.raw)//10

    def __getitem__(self, index):
        start, end, step = index.indices(len(self))
        if step!=1:
            raise ValueError("只允许连续定位区间")
        self.stop = max(self.stop, end)
        return downsample(self.raw, start, end)


def capture(raw, rate, header, length):
    if header.shape!=(N,) or length!=2500*rate:
        raise ValueError("捕获或发射长度异常")
    k = BASE//(1000*rate)
    # 沿用已用三段录音的相对时窗。对高符号率将搜索末端收窄 2 ms，留足捕获余量。
    end = 2.868 if rate==40 else 2.87
    s = SearchSamples(raw)
    direct, _, dpeak = locate(s, k, header, .19, .21)
    echo, hz, peak = locate(s, k, header, 2.70, end)
    head = matched(s, k, echo, hz, 3*N//4)
    shift, _ = projected(header, head, rate)
    last = s.stop
    origin = echo-shift*k
    if last>origin+N*k or echo+(3*N//4+8)*k>origin+N*k:
        raise ValueError("捕获搜索超出修正后的已知头部")
    block = matched(downsample(raw, origin, origin+N*k), k, 0, hz, N)
    scale = float(np.sqrt(np.mean(abs(block)**2)))
    count = 512 if rate==10 else N
    noise = acquisition_noise(header[:count], block[:count]/scale, round(11.6*rate)+1)
    if not 0<noise<np.inf or not 0<scale<np.inf:
        raise ArithmeticError("估噪或量级无效")
    n = length//N
    if 10*(origin+n*N*k)>len(raw):
        raise ValueError("首段回波不足")
    return dict(direct=direct, direct_peak=dpeak, echo=echo, peak=peak, lag_s=(echo-direct)/BASE,
                common_hz=hz, shift=shift, origin=origin, k=k, rms=scale, noise=noise,
                last_search=last, header_stop=origin+N*k, frames=n-1)


def preflight(item):
    x, size = transmitter(item)
    raw = observe(item)
    meta = dict(session=item["session"], rate=item["rate"], gain=item["gain"])
    try:
        header = labels(x, size, np.arange(N))
        info = capture(raw, item["rate"], header, len(x)//size)
        return dict(**meta, status="captured", capture=info)
    except (ArithmeticError, ValueError) as error:
        return dict(**meta, status="failed", reason=str(error))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    report = []
    for item in items():
        result = preflight(item)
        report.append(result)
        print(item["session"], result["status"], flush=True)
    write_json(output, dict(commit=git_head(), split=digest(SPLIT), results=report))


if __name__=="__main__":
    main()
