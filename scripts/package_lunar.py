"""以顶层声明为单位收集接收端依赖。静态导出，不导入研究库或执行训练。"""
import argparse
import ast
from hashlib import sha256
from importlib.util import resolve_name
import json
from pathlib import Path
import symtable
from zipfile import ZipFile,ZipInfo,ZIP_DEFLATED

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT/"docs/results/eme_transition_train01/receiver.npz"
SOURCES = ("eme_native/kernel.cpp","lunar_eq/six.cpp","lunar_cpu/frame.cpp")
WHOLE = ("lunar_online","lunar_online.stream","lunar_online.__main__",
         "eme_native.build","lunar_eq.build","lunar_cpu.build")


# 在线构造器总是传入冻结模型。去掉历史父类未提供先验时的离线拟合入口。
OFFLINE_ONLY = {("eme_tail.model","prior_bank"):
                'def prior_bank(*args, **kwargs):\n    raise RuntimeError("请通过冻结的参数包创建接收器")'}


def locate(name):
    p = ROOT.joinpath(*name.split("."))
    return p/"__init__.py" if p.is_dir() else p.with_suffix(".py")


def symbols(body):
    table = symtable.symtable(body,"<声明>","exec")
    def walk(t):
        yield from (s.get_name() for s in t.get_symbols() if s.is_global() and s.is_referenced())
        for child in t.get_children():
            yield from walk(child)
    return set(walk(table))


class Unit:
    def __init__(self,name):
        self.name = name
        self.path = locate(name)
        self.package = name if self.path.name=="__init__.py" else name.rpartition(".")[0]
        self.source = self.path.read_text(encoding="utf8")
        self.lines = self.source.splitlines()
        self.nodes = ast.parse(self.source).body
        self.bindings = {}
        self.active = set()
        self.tags = set()
        for n in self.nodes:
            if isinstance(n,(ast.Import,ast.ImportFrom)):
                keys = [item.asname or item.name.split(".")[0] for item in n.names]
            elif isinstance(n,(ast.FunctionDef,ast.ClassDef)):
                keys = [n.name]
            elif isinstance(n,(ast.Assign,ast.AnnAssign)):
                targets = n.targets if isinstance(n,ast.Assign) else [n.target]
                keys = [a.id for value in targets for a in ast.walk(value) if isinstance(a,ast.Name)
                        and isinstance(a.ctx,ast.Store)]
            else:
                keys = []
            for key in keys:
                self.bindings[key] = n

    def snippet(self,n):
        start = min([n.lineno]+[d.lineno for d in getattr(n,"decorator_list",[])])
        return "\n".join(self.lines[start-1:n.end_lineno])

    def text(self):
        pieces = ["# 由接收器打包脚本按原声明导出。"]
        for n in self.nodes:
            if n not in self.active:
                continue
            if isinstance(n,(ast.Import,ast.ImportFrom)):
                names = [v for v in n.names if (v.asname or v.name.split(".")[0]) in self.tags]
                if isinstance(n,ast.ImportFrom):
                    pieces.append(ast.unparse(ast.ImportFrom(module=n.module,names=names,level=n.level)))
                else:
                    pieces.append(ast.unparse(ast.Import(names=names)))
            else:
                key = (self.name,getattr(n,"name",None))
                pieces.append(OFFLINE_ONLY.get(key,self.snippet(n)))
        return "\n\n".join(pieces)+"\n"


def collect(entries=WHOLE):
    units = {}
    def unit(name):
        if name not in units:
            units[name] = Unit(name)
        return units[name]

    def follow(u,statement,only=None):
        if isinstance(statement,ast.Import):
            for alias in statement.names:
                if locate(alias.name).is_file():
                    raise ValueError(f"需要显式导出本地整模块 {alias.name}")
        if isinstance(statement,ast.ImportFrom):
            name = resolve_name("."*statement.level+(statement.module or ""),u.package)
            if not locate(name).is_file():
                return
            for alias in statement.names:
                if only is None or only==(alias.asname or alias.name):
                    need(name,alias.name)

    def need(mod,key):
        u = unit(mod)
        if key in u.tags:
            return
        if key not in u.bindings:
            raise ValueError(f"{mod} 缺少定义 {key}")
        u.tags.add(key)
        node = u.bindings[key]
        if isinstance(node,(ast.Import,ast.ImportFrom)):
            u.active.add(node)
            follow(u,node,key)
            return
        if node in u.active:
            return
        u.active.add(node)
        if (mod,key) in OFFLINE_ONLY:
            return
        for dep in symbols(u.snippet(node)):
            if dep in u.bindings:
                need(mod,dep)
        for inner in ast.walk(node):
            if isinstance(inner,(ast.Import,ast.ImportFrom)):
                follow(u,inner)

    for mod in entries:
        m = unit(mod)
        for n in m.nodes:
            if isinstance(n,(ast.Import,ast.ImportFrom)):
                follow(m,n)
    return units


def contents(entries=WHOLE, sources=SOURCES, receiver="lunar_online", weights=WEIGHTS, model="receiver.npz"):
    files,inputs = {},{}
    for mod,u in sorted(collect(entries).items()):
        rel = u.path.relative_to(ROOT).as_posix()
        inputs[rel] = sha256(u.source.encode()).hexdigest()
        text = u.source if mod in entries else u.text()
        compile(text,rel,"exec")
        files[rel] = text.encode()
        files.setdefault(mod.split(".")[0]+"/__init__.py",b"")
    for rel in sources:
        files[rel] = (ROOT/rel).read_text(encoding="utf8").encode()
    files[f"{receiver}/{model}"] = weights.read_bytes()
    files["README.md"] = (ROOT/receiver/"README.md").read_text(encoding="utf8").encode()
    files["requirements.txt"] = b"numpy==2.1.3\nscipy==1.15.3\n"
    contents = {n:sha256(v).hexdigest() for n,v in sorted(files.items())}
    files["manifest.json"] = (json.dumps(dict(inputs=inputs,files=contents),indent=2)+"\n").encode()
    return files


def package(dest, files=None, date=(2026,12,27)):
    if files is None:
        files = contents()
    dest.parent.mkdir(parents=True,exist_ok=True)
    with ZipFile(dest,"x",compression=ZIP_DEFLATED) as arc:
        for name,body in sorted(files.items()):
            info = ZipInfo(name,date_time=(*date,0,0,0))
            info.external_attr = 0o100644<<16
            arc.writestr(info,body,compress_type=ZIP_DEFLATED,compresslevel=9)
    print(len(files),dest.stat().st_size,sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    package(p.parse_args().output)
