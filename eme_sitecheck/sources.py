"""按两个公开目录固定 WSRT 接收记录，星历和提取均在当前独立工作树内完成。"""
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import subprocess
from time import sleep
from urllib.request import Request,urlopen
import re
import shutil
import argparse

from eme_chirp import geometry
from eme_chirp.extract import key
from eme_geometry.horizons import PLAN as LOCATIONS
from eme_october import catalog,extract
from eme_neural.data import ROOT,ARCHIVE,read,write,digest,check,code_hash

PLAN=ROOT/"docs/protocols/eme_abc05.json"
OUT=ROOT/"docs/results/eme_abc05"
CACHE=ROOT/"artifacts/eme_abc05"
STORE=CACHE/"raw"
OBS=OUT/"observations.json"


def selected():
    config=read(PLAN)
    cat=read(catalog.CAT)
    check(config["source"]==cat["base"]==catalog.BASE,"非预期数据站")
    chosen=[]
    for r in cat["records"]:
        rx=sorted(x for x in r["receivers"] if "/wsrt_" in x)
        if "fzc50000" not in str(r["description"]) or len(rx)!=2:
            continue
        stamp=datetime.strptime(r["stamp"],"%Y_%m_%d_%H_%M_%S").isoformat()
        tx="tx_signals_eme/"+r["description"].split(";")[0]
        check(tx in cat["references"] and
              all(x.endswith(f"chan{j}.sigmf-meta") for j,x in enumerate(rx)),"源目录不符合协议")
        shared=sum("/stockert_" in x for x in r["receivers"])==2
        chosen.append(dict(stamp=stamp,id=key(stamp),tx=tx,rx=rx,shared=shared))
    check(len(chosen)==len({x["id"] for x in chosen})==16 and
          sum(x["shared"] for x in chosen)==9,"时段数量与冻结协议不同")
    return sorted(chosen,key=lambda x:x["stamp"])


def config(table,stamp):
    # 使用原来同一双程与一阶频移约定，只替换实际接收站及标称载频。
    sites={"stockert":table["wsrt"],"dwingeloo":table["dwingeloo"]}
    geo=geometry.configuration(sites,stamp)
    for k in ("hz","slope_hz_s","span_hz"):
        geo[k]*=extract.CARRIER/geometry.FC
    return geo


def positions():
    p=read(PLAN)
    geometry.CACHE=CACHE/"ephemeris"
    spec=read(LOCATIONS)
    spec["sites"]["wsrt"]=p["sites"]["wsrt"]
    calls=[]
    tables={"dwingeloo":{},"wsrt":{}}
    for a,b in p["ranges"]:
        for site in tables:
            # Windows 上以系统证书存储验证 NASA HTTPS。保留原始字节供既有解析器复核。
            if shutil.which("curl.exe"):
                url=geometry.request(spec,site,a,b).replace(
                    "QUANTITIES=%2714%27","QUANTITIES=%2714%2C20%27")+"&RANGE_UNITS=%27KM%27"
                check(url.startswith("https://ssd.jpl.nasa.gov/api/horizons.api?"),"星历服务地址错误")
                target=geometry.CACHE/(sha256(url.encode()).hexdigest()+".json")
                if not target.exists():
                    body=subprocess.run(["curl.exe","--fail","--silent","--show-error","--max-time",
                                         "90","--retry","2","--retry-delay","2",url],
                                        check=True,stdout=subprocess.PIPE).stdout
                    geometry.parse(body,a,b)
                    target.parent.mkdir(parents=True,exist_ok=True)
                    target.write_bytes(body)
            rows,log=geometry.receive(spec,site,a,b)
            tables[site].update(rows)
            calls.append(log)
            print(site,a,len(rows),flush=True)
    picked=selected()
    for row in picked:
        geo=config(tables,row["stamp"])
        check(2.<geo["delay_s"]<3. and 0.<geo["span_hz"]<26.,"传播时间或带宽超界")
        row["geo"]=geo
    write(OUT/"geometry.json",dict(sources=calls,table=tables,rows=picked,
                                   catalog=code_hash(catalog.CAT),protocol=code_hash(PLAN)))


def fetch_file(rel,n=None):
    check(re.fullmatch(r"[a-zA-Z0-9_./-]+",rel) and ".." not in rel,"输入文件名无效")
    name=rel if n is None else rel+".first32"
    path=STORE/name
    if path.exists():
        check(n is None or path.stat().st_size==n,"已有前缀长度错误")
        return path
    path.parent.mkdir(exist_ok=True,parents=True)
    headers={} if n is None else {"Range":f"bytes=0-{n-1}"}
    for i in range(4):
        try:
            with urlopen(Request(catalog.BASE+rel,headers=headers),timeout=110) as response:
                if n and response.status==206:
                    check(response.headers["Content-Range"].startswith(f"bytes 0-{n-1}/"),"前缀范围不符")
                data=response.read(n or 1048576)
            if n and len(data)!=n:
                raise OSError("接收前缀不完整")
            partial=path.with_name(path.name+".part")
            partial.write_bytes(data)
            partial.replace(path)
            return path
        except OSError:
            if i==3:
                raise
            sleep(2**i)


def download(task):
    row,rel=task
    try:
        meta=fetch_file(rel)
        info=read(meta)
        g,c=info["global"],info["captures"][0]
        check(g["core:sample_rate"]==250000 and g["core:datatype"]=="ci16_le"
              and g["core:author"]=="WSRT" and c["core:frequency"]==extract.CARRIER
              and c["core:datetime"].startswith(row["stamp"]) and c["core:sample_start"]==0
              and g["core:description"].split(";")[0]==row["tx"].split("/")[-1],
              "录音元数据不匹配")
        raw=fetch_file(rel[:-4]+"data",32*250000*4)
        return dict(meta=digest(meta),raw=digest(raw))
    except Exception as e:
        return dict(error=str(e))


def acquire():
    rows=selected()
    jobs=[(r,rel) for r in rows for rel in r["rx"]]
    d={}
    with ThreadPoolExecutor(2) as pool:
        for i,((row,rel),msg) in enumerate(zip(jobs,pool.map(download,jobs),strict=True),1):
            d[rel]=msg
            print(i,row["id"],msg.get("error","完成"),flush=True)
    check(all("error" not in v for v in d.values()),"接收清单未下载完整，按缓存续取")
    write(OUT/"source.json",dict(catalog=code_hash(catalog.CAT),records=d))


def prepare_tx(rows):
    extract.CACHE=STORE
    catalog.CACHE=STORE
    for tx in sorted(set(r["tx"] for r in rows)):
        for rel in (tx,tx[:-4]+"data.first27"):
            prev=ARCHIVE/"eme_october"/rel
            dest=STORE/rel
            if prev.exists() and not dest.exists():
                dest.parent.mkdir(exist_ok=True,parents=True)
                shutil.copyfile(prev,dest)


def recover():
    geos=read(OUT/"geometry.json")
    check(geos["catalog"]==code_hash(catalog.CAT) and geos["protocol"]==code_hash(PLAN),
          "站点几何配置改变")
    inputs=read(OUT/"source.json")["records"]
    rows=geos["rows"]
    prepare_tx(rows)
    folder=CACHE/"tracks"
    folder.mkdir(exist_ok=True,parents=True)
    results={}
    for row in rows:
        k=row["id"]
        record=CACHE/"records"/(k+".json")
        path=folder/(k+".npy")
        for rel in row["rx"]:
            check(digest(STORE/rel)==inputs[rel]["meta"] and
                  digest(STORE/(rel[:-4]+"data.first32"))==inputs[rel]["raw"],"接收原件摘要变化")
        if record.exists():
            check(read(record)["hash"]==digest(path),"提取缓存已变")
        else:
            res=extract.process(row,folder)
            write(record,dict(res,shared=row["shared"],stamp=row["stamp"]))
        results[k]=read(record)
        print(k,results[k]["checks"]["skill"],flush=True)
    check(len(results)==16,"来源不全")
    write(OBS,dict(geometry=code_hash(OUT/"geometry.json"),receivers=code_hash(OUT/"source.json"),
                   records=results))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("mode",choices=["positions","acquire","recover"])
    args=cli.parse_args()
    {"positions":positions,"acquire":acquire,"recover":recover}[args.mode]()
