"""将本机动态库编译到被版本库忽略的 artifacts 目录。"""
from pathlib import Path
import os
import shutil
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/"lunar_cpu/frame.cpp"
LIBRARY = ROOT/"artifacts/lunar_cpu"/("frame.dll" if sys.platform == "win32" else "frame.so")


def build():
    LIBRARY.parent.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    if sys.platform == "win32":
        cl = shutil.which("cl.exe")
        if not cl:
            raise RuntimeError("请在 Visual Studio x64 开发者终端编译")
        if not env.get("INCLUDE"):
            setup = Path(cl).resolve().parents[6]/"Auxiliary/Build/vcvars64.bat"
            if not setup.is_file():
                raise RuntimeError("请先初始化 x64 开发环境")
            init = subprocess.check_output(f'cmd.exe /d /c call "{setup}" >nul && set', errors="replace", text=True)
            for line in init.splitlines():
                key, _, value = line.partition("=")
                if key and key.upper() in {"INCLUDE", "LIB", "PATH", "LIBPATH"}:
                    env[key.upper()] = value
        cmd = [cl, "/nologo", "/O2", "/arch:AVX2", "/fp:fast", "/std:c++17", "/EHsc", "/utf-8", "/LD",
               str(SOURCE), "/Fe:"+LIBRARY.name]
    else:
        cmd = ["c++", "-O3", "-march=native", "-std=c++17", "-ffp-contract=fast", "-fPIC", "-shared",
               str(SOURCE), "-o", LIBRARY.name]
    subprocess.run(cmd, cwd=LIBRARY.parent, env=env, check=True)
    print(LIBRARY)


if __name__ == "__main__":
    build()
