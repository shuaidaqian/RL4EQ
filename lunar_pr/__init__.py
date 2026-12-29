"""以研究点一的百径功率为参考，按实测统计校准后在线连续接收。"""
from .stream import Stream, noise_from_prefix, scale_from_quiet

__all__ = ["Stream", "noise_from_prefix", "scale_from_quiet"]
