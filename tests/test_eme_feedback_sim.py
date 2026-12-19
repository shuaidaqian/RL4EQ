"""按协议重建所有开发随机场结果及轨迹。"""
from scripts.audit_eme_feedback import OUT, read, report


def test_feedback_simulation_archive():
    assert report() == read(OUT.parent/"contrasts.json")
