"""从冻结的外部观测归档重算全部主比较和时序诊断。"""
from hashlib import sha256

from eme_external.run import LOCK, PLAN, ROOT, analyze, manifest, read, verify_data


def test_external_confirmation_archive():
    plan = read(PLAN)
    folder = ROOT / "docs/results" / plan["experiment"]
    run = read(folder / "run.json")
    assert run["inputs"] == read(LOCK) == manifest()
    assert run["plan"] == plan
    assert run["observed"] == verify_data(plan)
    raw = run["observed"]["raw_sha256"]
    assert raw == "d82b425554ff5e5447b6326068c3bea0f57a176c89599ff29afa5d6db7f05ecb"
    registry = read(ROOT / "docs/protocols/continual_v2_seed_registry.json")
    record, = [x for x in registry["experiments"] if x["experiment"] == plan["experiment"]]
    assert record["status"] == "completed"
    assert record["seeds"] == plan["seeds"]
    assert record["purpose"] == plan["purpose"] == "confirmation"
    assert record["details"]["commit"] == run["commit"]
    assert record["details"]["profiles"] == run["observed"]["profiles_sha256"]
    assert record["details"]["lock"] == sha256(LOCK.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    result = read(folder / "summary.json")
    for rate in plan["rates"]:
        group = analyze(plan, folder, rate)
        assert group == result[str(rate)]
        size = 64 if rate == 10 else 32
        for key, pair in group["primary"].items():
            assert pair["n"] == pair["improved"] + pair["ties"] + pair["worse"] == size
            assert pair["supported"] == ((key, rate) != ("raw-scaled_old", 40))
        for arm in group["arms"].values():
            assert arm["bits"] == 768 * size * 4 * 128 * (rate // 10)
            for point in arm["snr"]:
                assert point["events"] == size
                assert 0 <= point["censored"] <= point["events"]
                assert 0 <= point["wait"] <= 14
                assert abs(sum(point["eighths"]) / 8 - point["ber"]) < 1e-12
        assert all(point["censored"] == 0 for point in group["arms"]["geometry"]["snr"])
