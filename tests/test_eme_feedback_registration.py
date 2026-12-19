"""含候选种子的运行说明须晚于正式登记。测试不生成随机波形。"""
import json
import pytest

from eme_feedback import experiment as exp


def test_reserve_before_result(tmp_path, monkeypatch):
    plan = json.loads(exp.PLAN.read_text(encoding="utf8"))
    calls = []

    def reserve(root, **kwargs):
        assert not (tmp_path/"run.json").exists()
        assert kwargs["seeds"] == plan["seeds"]
        calls.append("登记")
        return tmp_path/"mock.json"

    def stop_after_reserve(path, data):
        assert calls == ["登记"]
        calls.append("存档")
        raise OSError("模拟写失败")

    monkeypatch.setattr(exp, "reserve_seeds", reserve)
    monkeypatch.setattr(exp, "write_json", stop_after_reserve)
    monkeypatch.setattr(exp, "git_head", lambda: "mock")
    monkeypatch.setattr(exp, "finish", lambda reg, name, status, note: calls.append(status))
    with pytest.raises(OSError):
        exp.simulate(plan, tmp_path, 1, {"plan":plan})
    assert calls == ["登记","存档","failed"]
