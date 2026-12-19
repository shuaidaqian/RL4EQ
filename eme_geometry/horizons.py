"""从公开 JPL Horizons 地面观测月下点序列估计盘缘频率尺度。"""
import argparse
from datetime import datetime, timedelta
from hashlib import sha256
import json
from pathlib import Path
from time import sleep
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np

from eme_bridge.replay import write_json

ROOT = Path(__file__).resolve().parents[1]
PLAN = ROOT/"docs/protocols/eme_geometry01.json"
CACHE = ROOT/"artifacts/eme_horizons"
FMT = "%Y-%m-%d %H:%M"
MONTHS = "Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split()


def request(spec, site, start, stop):
    params = dict(COMMAND="301",CENTER="coord@399",COORD_TYPE="GEODETIC",
                  SITE_COORD=",".join(map(str,spec["sites"][site])),
                  START_TIME=start,STOP_TIME=stop,STEP_SIZE="1 m",QUANTITIES="14",
                  EXTRA_PREC="YES",CSV_FORMAT="YES",MAKE_EPHEM="YES",EPHEM_TYPE="OBSERVER")
    return spec["source"]+"?"+urlencode({"format":"json",**{k:f"'{v}'" for k,v in params.items()}})


def parse(body, start, stop):
    doc = json.loads(body)
    raw = doc["result"]
    if "ObsSub-LON" not in raw or "ObsSub-LAT" not in raw or "Moon (301)" not in raw:
        raise ValueError("星历目标或列名不符")
    lines = raw.split("$$SOE")[1].split("$$EOE")[0].strip().splitlines()
    rows = {}
    at = datetime.strptime(start,FMT)
    for line in lines:
        parts = line.split(",")
        stamp = f"{at.year}-{MONTHS[at.month-1]}-{at.day:02d} {at.hour:02d}:{at.minute:02d}"
        if parts[0].strip()!=stamp:
            raise ValueError("星历时间不连续")
        lon,lat = float(parts[3]),float(parts[4])
        if not -360<=lon<=360 or not -90<=lat<=90:
            raise ValueError("月面经纬度超界")
        rows[at.strftime(FMT)] = [lon,lat]
        at += timedelta(minutes=1)
    if (at-timedelta(minutes=1)).strftime(FMT)!=stop:
        raise ValueError("未覆盖指定截止时刻")
    return rows,doc["signature"]


def collect(spec):
    CACHE.mkdir(exist_ok=True,parents=True)
    table = {site:{} for site in spec["sites"]}
    log = []
    for start,stop,sites in spec["ranges"]:
        for site in sites:
            url = request(spec,site,start,stop)
            target = CACHE/(sha256(url.encode()).hexdigest()+".json")
            if target.exists():
                raw = target.read_bytes()
            else:
                # 按 JPL 的串行请求规范，当前响应完整接收后再发送下一条。
                for i in range(3):
                    try:
                        with urlopen(url,timeout=45) as src:
                            raw = src.read()
                        parse(raw,start,stop)
                        break
                    except OSError:
                        if i==2:
                            raise
                        sleep(2**i)
                target.write_bytes(raw)
            rows,api = parse(raw,start,stop)
            log.append(dict(site=site,url=url,sha256=sha256(raw).hexdigest(),rows=len(rows),api=api))
            table[site].update(rows)
            print(site,start,len(rows),flush=True)
    return dict(requests=log,table=table)


def vector(point):
    lon,lat = np.deg2rad(point)
    return np.array([np.cos(lon)*np.cos(lat),np.sin(lon)*np.cos(lat),np.sin(lat)])


def spread(table, stamp, site, mhz, half_minutes=1):
    """双站近似采用两个指向矢量的导数和，频率宽度以 Hz 计。"""
    t = datetime.strptime(stamp,FMT)
    def direction(offset):
        key = (t+timedelta(minutes=offset)).strftime(FMT)
        return vector(table["dwingeloo"][key])+vector(table[site][key])
    derivative = (direction(half_minutes)-direction(-half_minutes))/(120.*half_minutes)
    return float(2*1737400.*(mhz*1e6)/299792458.*np.linalg.norm(derivative))


def summary(spec,table):
    out = {}
    for name,(when,site,f) in spec["groups"].items():
        anchor = datetime.strptime(when,FMT)
        def value(off=0,delta=1):
            return spread(table,(anchor+timedelta(minutes=off)).strftime(FMT),site,f,delta)
        entry = dict(width=value(),half_5min=value(delta=5),minus5=value(-5),plus5=value(5))
        if name=="zenodo":
            entry.update(utc_plus_hour=value(60),last_file=value(20))
        out[name] = entry
    return out


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,required=True)
    out = parser.parse_args().output
    spec = json.loads(PLAN.read_text(encoding="utf8"))
    result = collect(spec)
    out.mkdir(parents=True)
    write_json(out/"ephemerides.json",dict(plan=spec,**result))
    write_json(out/"summary.json",summary(spec,result["table"]))
