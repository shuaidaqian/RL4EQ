"""构建可选的本地加速库。默认只编译缺失的库，不覆盖正在使用的库。"""
import os
from pathlib import Path
import shutil
import subprocess
import sys

from eme_native.build import LIBRARY, build

SIX = LIBRARY.with_name("six"+LIBRARY.suffix)
SOURCE = Path(__file__).with_name("six.cpp")


def build_six():
    SIX.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if sys.platform=="win32":
        cl = shutil.which("cl.exe")
        if not cl:
            raise RuntimeError("请在 Visual Studio x64 开发者终端编译")
        if not env.get("INCLUDE"):
            setup = Path(cl).resolve().parents[6]/"Auxiliary/Build/vcvars64.bat"
            if not setup.is_file():
                raise RuntimeError("请先初始化 x64 开发环境")
            lines = subprocess.check_output(f'cmd.exe /d /c call "{setup}" >nul && set',errors="replace",text=True)
            for line in lines.splitlines():
                key,_,value = line.partition("=")
                if key.upper() in {"INCLUDE","LIB","PATH","LIBPATH"}:
                    env[key.upper()] = value
        cmd = [cl,"/nologo","/O2","/fp:fast","/std:c++17","/EHsc","/utf-8","/LD",
               str(SOURCE),"/Fe:"+SIX.name]
    else:
        cmd = ["c++","-O3","-std=c++17","-ffp-contract=fast","-fPIC","-shared",
               str(SOURCE),"-o",SIX.name]
    subprocess.run(cmd,cwd=SIX.parent,env=env,check=True)
    print(SIX)


if __name__=="__main__":
    if not LIBRARY.is_file():
        build()
    if not SIX.is_file():
        build_six()
