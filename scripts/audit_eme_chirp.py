"""确认公开的 30 秒复调频探测能否提供连续复抽头。只读开发时段。"""
import argparse
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from eme_stockert.archive import acquire, data, filehash, local
from eme_bridge.replay import write_json
from eme_moments.experiment import read

TX = "tx_signals/zadoff-chu-fs250000-fzc50000-l1500007-q1201-30sec-1x.sigmf-meta"
RX = "2025-06-21/stockert_eme_2025_06_21_08_48_35_1299.500MHz_0.25Msps_ci16_le.chan0.sigmf-meta"
RATE, ROOT_INDEX, LENGTH = 50000, 1201, 1500007


def load(name, download):
    meta = acquire(name, download)
    spec = read(local(name))
    header = spec["global"]
    if (header["core:sample_rate"] != 250000 or header["core:datatype"] != "ci16_le"
            or spec["captures"][0]["core:frequency"] != 1299500000):
        raise ValueError("记录格式或频率不一致")
    info = acquire(data(name), download)
    path = local(data(name))
    if "core:sha512" in header and filehash(path, "sha512") != header["core:sha512"]:
        raise ValueError("原始记录校验失败")
    a = np.fromfile(path, dtype="<i2").reshape(-1, 2)
    return a[:, 0]+1j*a[:, 1], dict(file=name, meta=meta, raw=info)


def predict(z, center, band):
    """仅用偶数序号处的观测系数，在奇数时刻恢复。时间单位为秒。"""
    n = len(z)
    m = n//2
    duration = n/RATE
    lag = np.arange(-5, 576)
    tones = center + lag*RATE*ROOT_INDEX/LENGTH
    b = round(duration*band)
    k = (np.rint(duration*tones).astype(int)[:, None] + np.arange(-b, b+1)).ravel()
    if n%2 or len(np.unique(k % m)) != len(k):
        raise ValueError("分离后的频率单元有混叠")
    spectrum = np.fft.fft(z[::2])
    out = np.zeros(m, complex)
    out[k % m] = spectrum[k % m]*np.exp(2j*np.pi*k/n)
    return np.fft.ifft(out)


def audit(download=False):
    x, tx = load(TX, download)
    y, rx = load(RX, download)
    if (len(x) != 1500000*5 or len(y) != 9000000
            or not np.all(x.reshape(-1, 5) == x[::5, None])):
        raise ValueError("与公开发射参考不符")
    u = x[::5]/32767.
    n = np.arange(len(u), dtype=float)
    ideal = np.exp(-1j*np.pi*(ROOT_INDEX*n*(n+1) % (2*LENGTH))/LENGTH)
    dev = float(np.max(abs(u - ideal)))
    if dev > 5e-5:
        raise ValueError("理论发送相位与实发参考不符")
    energy = (abs(y[:1000000].reshape(-1, 250))**2).mean(1)
    start = int(np.argmin(np.cumsum(energy - 81000))*250 + 3)
    z = y[start:start+len(x)].reshape(-1, 5).mean(1)*u.conj()
    spec = np.mean(abs(np.fft.fft(z.reshape(30, RATE)[1:-1]))**2, axis=0)
    center = int((spec.argmax() + RATE//2) % RATE - RATE//2)
    test = z[1::2]
    power = np.mean(abs(test)**2)
    table = []
    for base in (center, center+20):
        for band in (1, 2, 4, 6, 8, 10, 14, 18):
            pred = predict(z, base, band)
            score = float(1.-np.mean(abs(test-pred)**2)/power)
            table.append(dict(center=base, band=band, explained=score))
    return dict(tx=tx, rx=rx, max_reference_error=dev, start=start, center=center,
                spacing=RATE*ROOT_INDEX/LENGTH, conditional_check=table)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = audit(args.download)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
