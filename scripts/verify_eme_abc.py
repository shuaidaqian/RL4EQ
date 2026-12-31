"""离线核对九轮归档。仅读仓库内数据，不申请种子、不读取外部缓存、不重跑接收。"""
from pathlib import Path
import os
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[1]
AUDITS=("eme_abc.replay","eme_neural.run","eme_transfercheck.run",
        "eme_calibrated_prior.run","eme_sitecheck.run")


def verify():
    env=os.environ.copy()
    for name in ("EME_FFTW","EME_ORIGINAL"):
        env.pop(name,None)
    env.update(PYTHONPATH=str(ROOT),PYTHONDONTWRITEBYTECODE="1",OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
    for i,key in enumerate(AUDITS,1):
        print(f"核对第 {i} 轮归档",flush=True)
        subprocess.run([sys.executable,"-B","-m",key,"audit","--workers","1"],
                       cwd=ROOT,env=env,check=True)
    print("核对第 6 轮归档",flush=True)
    subprocess.run([sys.executable,"-B","-c",
                    "from eme_ratecheck.analysis import analyze,read,OUT,check; "
                    "check(analyze()==read(OUT/'stats.json'),'异速率复核不一致')"],
                   cwd=ROOT,env=env,check=True)
    print("核对第 7 轮归档",flush=True)
    subprocess.run([sys.executable,"-B","-c",
                    "from eme_historycheck.analysis import analyze,read,OUT,check; "
                    "check(all(analyze(g)==read(OUT/(g+'.stats.json')) for g in ['real','long']),"
                    "'两种历史的复核不一致')"],
                   cwd=ROOT,env=env,check=True)
    print("核对第 8 轮归档",flush=True)
    subprocess.run([sys.executable,"-B","-c",
                    "from eme_scorecal.analysis import all_stats,read,OUT,check; "
                    "from eme_scorecal.diagnosis import diagnose; "
                    "check(all_stats()==read(OUT/'stats.json') and diagnose()==read(OUT/'diagnosis.json'),"
                    "'软判决标定复核不一致')"], cwd=ROOT,env=env,check=True)
    print("核对第 9 轮归档",flush=True)
    subprocess.run([sys.executable,"-B","-c",
                    "from eme_activation.analysis import all_stats,read,OUT,check; "
                    "check(all_stats()==read(OUT/'stats.json'),'激活成对复核不一致')"],
                   cwd=ROOT,env=env,check=True)
    print("九轮归档均通过逐位记录核验。")


if __name__=="__main__":
    verify()
