"""仅从第二轮已有输入和已登记长流读取。"""
from eme_neural.data import (ROOT, OUT as SECOND, PLAN as STUDY, CACHE as FIRST_CACHE,
                             ARCHIVE, check, read, write, digest, code_hash, save, head)

PLAN = ROOT/"docs/protocols/eme_abc03.json"
OUT = ROOT/"docs/results/eme_abc03"
CACHE = ROOT/"artifacts/eme_abc03"
PREV = ROOT/"docs/results/eme_integrated_long01"
LONG = ROOT/"docs/protocols/eme_integrated_long01.json"


def hashes(paths):
    return {p.relative_to(ROOT).as_posix():code_hash(p) for p in paths}
