"""导出冻结的 PR、三种连续接收模式和最小源码依赖。"""
import argparse
from pathlib import Path

from scripts.package_lunar import ROOT, contents as export, package as write

ENTRIES = ("lunar_pr", "lunar_pr.stream", "lunar_pr.__main__", "eme_native.build", "lunar_eq.build")
SOURCES = ("eme_native/kernel.cpp", "lunar_eq/six.cpp")
WEIGHTS = ROOT/"docs/results/eme_projection_fit01/PR.npz"


def contents():
    return export(ENTRIES,SOURCES,"lunar_pr",WEIGHTS,"PR.npz")


def package(dest):
    write(dest,contents(),(2026,12,29))


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("archive",type=Path)
    package(cli.parse_args().archive)
