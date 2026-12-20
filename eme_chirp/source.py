"""只接入有完整发送参考的 30 秒、50 千符号每秒探测数据。"""
import numpy as np

from eme_stockert.acquire import recording
from eme_stockert.archive import acquire, data, filehash, local
from .geometry import OUTPUT, FC, read

TX = "tx_signals/zadoff-chu-fs250000-fzc50000-l1500007-q1201-30sec-1x.sigmf-meta"
RATE = 50000
SPS = 5
FS = RATE*SPS
Q = 1201
N = 1500007
STEP = RATE*Q/N
TAPS = 581


def files(stamp):
    date, clock = stamp.split("T")
    tag = "eme" if date == "2025-06-21" else "radar"
    base = f"{date}/stockert_{tag}_{date.replace('-', '_')}_{clock.replace(':', '_')}_1299.500MHz_0.25Msps_ci16_le"
    return [base + f".chan{i}.sigmf-meta" for i in (0, 1)]


def source(name, download=False):
    m = acquire(name, download)
    info = read(local(name))
    header, start = info["global"], info["captures"][0]
    if (header["core:datatype"] != "ci16_le" or header["core:sample_rate"] != FS
            or start["core:frequency"] != FC or start["core:sample_start"] != 0):
        raise ValueError("采样、载频或起始位置不一致")
    if name != TX and header["core:description"].split(";")[0] != TX.split("/")[-1]:
        raise ValueError("缺少相应的发送参考")
    raw = acquire(data(name), download)
    if "core:sha512" in header and filehash(local(data(name)), "sha512") != header["core:sha512"]:
        raise ValueError("原始信号校验失败")
    return recording(name), dict(name=name, meta=m, data=raw, capture=start["core:datetime"])


def ideal(n):
    # 整数取余避免较大相位的三角函数约化误差。n 约 150 万，不超过有符号 64 位。
    t = np.asarray(n, dtype=np.int64)
    return np.exp((-1j*np.pi/N)*((Q*t*(t+1)) % (2*N)))


def verify_reference(download=False):
    raw, log = source(TX, download)
    if len(raw) != 30*FS:
        raise ValueError("探测长度不是 30 秒")
    peak = 0.
    for i in range(30):
        a = raw[FS*i:FS*(i+1)].reshape(RATE, SPS, 2)
        if not np.all(a == a[:, :1]):
            raise ValueError("参考不是五点矩形脉冲")
        x = (a[:, 0, 0]+1j*a[:, 0, 1])/32767
        peak = max(peak, float(max(abs(x-ideal(np.arange(RATE)+i*RATE)))))
    if peak > 5e-5:
        raise ValueError("参考相位不符")
    return dict(log, max_error=peak)


def observation(stamp, download=False):
    geo = read(OUTPUT)["configs"][stamp]
    raw, logs = zip(*(source(name, download) for name in files(stamp)), strict=True)
    if len(raw[0]) != len(raw[1]) or len(raw[0]) < 33*FS or logs[0]["capture"] != logs[1]["capture"]:
        raise ValueError("两通道未对齐或未完整采集")
    return raw, list(logs), geo
