"""按发射和接收时刻估计两段传播频移，并保留 JPL 原始返回摘要。"""
from datetime import datetime, timedelta
from hashlib import sha256
import json
from time import sleep
from urllib.request import urlopen

import numpy as np

from eme_bridge.replay import write_json
from eme_geometry.horizons import CACHE, FMT, PLAN, ROOT, parse, request, spread
from eme_moments.experiment import read

SOURCE = ROOT / "docs/protocols/eme_chirp_sources01.json"
OUTPUT = ROOT / "data/eme/chirp/geometry.json"
FC = 1299500000
C = 299792.458


def receive(spec, site, start, stop):
    url = request(spec, site, start, stop).replace("QUANTITIES=%2714%27", "QUANTITIES=%2714%2C20%27")
    url += "&RANGE_UNITS=%27KM%27"
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / (sha256(url.encode()).hexdigest() + ".json")
    if not path.exists():
        for attempt in range(3):
            try:
                body = urlopen(url, timeout=60).read()
                parse(body, start, stop)
                path.write_bytes(body)
                break
            except OSError:
                if attempt == 2:
                    raise
                sleep(2**attempt)
    body = path.read_bytes()
    table, api = parse(body, start, stop)
    raw = json.loads(body)["result"]
    if "delta" not in raw or "deldot" not in raw or "km/s" not in raw:
        raise ValueError("缺少距离、距离变化率或单位")
    lines = raw.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()
    for row, line in zip(table.values(), lines, strict=True):
        distance, velocity = map(float, line.split(",")[5:7])
        if not 300000 < distance < 450000 or abs(velocity) > 2:
            raise ValueError("距离或速度单位不符")
        row.extend([distance, velocity])
    log = dict(site=site, url=url, api=api, sha256=sha256(body).hexdigest())
    return table, log


def coord(table, site, at):
    left = at.replace(second=0, microsecond=0)
    a = np.array(table[site][left.strftime(FMT)])
    b = np.array(table[site][(left+timedelta(minutes=1)).strftime(FMT)])
    return a + (b-a)*((at-left).total_seconds()/60.)


def path(table, at):
    rx = coord(table, "stockert", at)
    tx = coord(table, "dwingeloo", at-timedelta(seconds=2.5))
    distance = (rx[2]+tx[2]-2*1737.4)
    return float(distance/C), float(-FC*(rx[3]+tx[3])/C)


def configuration(table, stamp):
    at = datetime.fromisoformat(stamp)
    # 记录开始后约 3 秒到达。站点速度按帧首和 30 秒后作一次近似。
    start = at + timedelta(seconds=3.4)
    delay, f0 = path(table, start)
    _, f1 = path(table, start+timedelta(seconds=30))
    middle = start + timedelta(seconds=45)
    directions = {site:{k:v[:2] for k, v in rows.items()} for site, rows in table.items()}
    w = spread(directions, middle.strftime(FMT), "stockert", FC/1e6)
    return dict(delay_s=delay, hz=f0, slope_hz_s=(f1-f0)/30., span_hz=w)


def main():
    spec = read(PLAN)
    selections = read(SOURCE)
    table = {"dwingeloo": {}, "stockert": {}}
    requests = []
    for start, stop in selections["ranges"]:
        for site in table:
            rows, log = receive(spec, site, start, stop)
            table[site].update(rows)
            requests.append(log)
    configs = {stamp:configuration(table, stamp)
               for stamp in selections["development"] + selections["evaluation"]}
    write_json(OUTPUT, dict(requests=requests, table=table, configs=configs))


if __name__ == "__main__":
    main()
