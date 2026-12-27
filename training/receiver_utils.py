"""历史接收机和物理基线共用的构造、导频观测及软尾函数。"""
from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import torch

from agent.cir_estimator import CIRCondition
from agent.unfolded_equalizer import UnfoldedConfig, UnfoldedEqualizer
from env.linear_operator import LinearChannelOperator


def _load_model_config(config: dict, pretrained_path: Path | None) -> UnfoldedConfig:
    if pretrained_path is None:
        return UnfoldedConfig.from_dict(config.get("model", {}))
    payload_path = pretrained_path.parent / "model_config.json"
    payload = json.loads(payload_path.read_text(encoding="utf-8"))
    model_payload = payload.get("model", payload)
    return UnfoldedConfig.from_dict(model_payload)


def _build_equalizer(model_config: UnfoldedConfig, pretrained_path: Path | None, device: str) -> UnfoldedEqualizer:
    model = UnfoldedEqualizer(model_config).to(device)
    if pretrained_path is not None:
        checkpoint = torch.load(pretrained_path, map_location=device, weights_only=False)
        state_dict = checkpoint.get("model_state_dict", checkpoint.get("state_dict"))
        if state_dict is None:
            raise KeyError("checkpoint 必须包含 model_state_dict 或 state_dict。")
        model.load_state_dict(state_dict, strict=True)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def refine_logits_with_tail(
    model: UnfoldedEqualizer,
    rx_iq: torch.Tensor,
    condition: CIRCondition,
    region_ids: torch.Tensor,
    soft_tail: torch.Tensor,
    *,
    modulation,
    passes: int,
    adapt_symbols: torch.Tensor | None = None,
    adapt_mask: torch.Tensor | None = None,
    frame_index: int = 0,
    lookahead_rx_symbols: torch.Tensor | None = None,
    lookahead_adapt_symbols: torch.Tensor | None = None,
) -> torch.Tensor:
    """用当前帧无标签输出做有限次跨帧 soft-tail fixed-point refinement。"""

    logits, _ = _forward_model(
        model,
        rx_iq,
        condition,
        region_ids,
        soft_tail,
        modulation=modulation,
        adapt_symbols=adapt_symbols,
        adapt_mask=adapt_mask,
        frame_index=frame_index,
        lookahead_rx_symbols=lookahead_rx_symbols,
        lookahead_adapt_symbols=lookahead_adapt_symbols,
    )
    tail_length = int(soft_tail.shape[-1])
    for _ in range(max(0, int(passes))):
        tail_logits = logits[..., -tail_length:]
        refined_tail = torch.complex(
            torch.tanh(tail_logits / 2.0),
            torch.zeros_like(tail_logits),
        )
        logits, _ = _forward_model(
            model,
            rx_iq,
            condition,
            region_ids,
            refined_tail,
            modulation=modulation,
            adapt_symbols=adapt_symbols,
            adapt_mask=adapt_mask,
            frame_index=frame_index,
            lookahead_rx_symbols=lookahead_rx_symbols,
            lookahead_adapt_symbols=lookahead_adapt_symbols,
        )
    return logits


def _forward_model(
    model,
    rx_iq: torch.Tensor,
    condition: CIRCondition,
    region_ids: torch.Tensor,
    soft_tail: torch.Tensor,
    *,
    modulation,
    adapt_symbols: torch.Tensor | None,
    adapt_mask: torch.Tensor | None,
    frame_index: int = 0,
    lookahead_rx_symbols: torch.Tensor | None = None,
    lookahead_adapt_symbols: torch.Tensor | None = None,
):
    """兼容旧诊断桩，并向新模型传递 Adapt Pilot 条件。"""

    model_config = getattr(model, "config", None)
    age_kwargs = ({"frame_index": int(frame_index)}
                  if bool(getattr(model_config, "enable_channel_state_branch", False)) else {})
    if bool(getattr(model_config, "pilot_conditioned", False)):
        lookahead_kwargs = {}
        if lookahead_rx_symbols is not None:
            lookahead_kwargs = {
                "lookahead_rx_symbols": lookahead_rx_symbols,
                "lookahead_adapt_symbols": lookahead_adapt_symbols,
            }
        return model(
            rx_iq,
            condition,
            region_ids,
            soft_tail,
            modulation=modulation,
            adapt_symbols=adapt_symbols,
            adapt_mask=adapt_mask,
            **lookahead_kwargs,
            **age_kwargs,
        )
    return model(
        rx_iq,
        condition,
        region_ids,
        soft_tail,
        modulation=modulation,
        **age_kwargs,
    )


def should_accept_reward_guard(
    *,
    reward_loss_before: float,
    reward_loss_after: float,
    reward_ber_before: float,
    reward_ber_after: float,
    allow_loss_only: bool = False,
    peft_delta_norm: float = 0.0,
) -> bool:
    """只用 Reward Pilot 判断候选动作是否允许作用到接收机状态。"""

    ber_delta = float(reward_ber_before) - float(reward_ber_after)
    if ber_delta > 1e-12:
        return True
    if ber_delta < -1e-12:
        return False
    loss_delta = float(reward_loss_before) - float(reward_loss_after)
    safe_loss_delta = loss_delta - 0.005 * float(peft_delta_norm)
    return bool(allow_loss_only and safe_loss_delta > 1e-6)


def _adapt_receiver_view(frame):
    """返回严格只含 Adapt Pilot 的接收端视图。

    动作 observation、PEFT 梯度和接收状态递推只能读取此视图。
    """

    tx_symbols = getattr(frame, "tx_symbols", torch.zeros_like(frame.rx_symbols))
    adapt_mask = frame.adapt_mask.to(dtype=torch.bool)
    return SimpleNamespace(
        rx_symbols=torch.where(
            adapt_mask,
            frame.rx_symbols,
            torch.zeros_like(frame.rx_symbols),
        ),
        adapt_symbols=torch.where(
            adapt_mask,
            tx_symbols,
            torch.zeros_like(tx_symbols),
        ),
        adapt_mask=adapt_mask.clone(),
        model_region_ids=frame.model_region_ids.clone(),
    )


def _pilot_signal_reconstruction_loss(
    model: UnfoldedEqualizer,
    condition: CIRCondition,
    tx: torch.Tensor,
    rx: torch.Tensor,
    mask: torch.Tensor,
    tail: torch.Tensor,
    state_embedding: torch.Tensor | None = None,
) -> torch.Tensor:
    """用 Adapt Pilot 的复数信号重构误差更新输入相位趋势 Adapter。

    按均衡器前向顺序，先做已有条件相位补偿，再由 phase_trend 修正剩余误差。
    当前 CIR 和已知 Adapt Pilot 用于重构参考；Reward/Data 标签不进入梯度。
    """

    adapter = model.online_phase_trend_adapter
    if adapter is None:
        raise RuntimeError("pilot_signal_reconstruction 需要已挂载 phase_trend Adapter。")
    rx_flat = rx.reshape(-1).to(torch.complex64)
    rx_iq = torch.stack((rx_flat.real, rx_flat.imag), dim=-1).unsqueeze(0).float()
    rx_iq = model._apply_phase_correction(rx_iq, condition)
    corrected_iq = adapter(
        rx_iq,
        state_embedding=state_embedding,
    ).squeeze(0)
    corrected = torch.complex(corrected_iq[:, 0], corrected_iq[:, 1]).to(torch.complex64)
    cir = condition.complex_cir.reshape(-1).to(torch.complex64)
    if model.online_channel_residual_adapter is not None:
        cir = model.online_channel_residual_adapter(cir.reshape(1, -1)).reshape(-1)
    tx_flat = tx.reshape(-1).to(torch.complex64)
    tail_flat = tail.reshape(-1).to(torch.complex64)
    operator = LinearChannelOperator(frame_len=tx_flat.numel(), max_delay=cir.numel() - 1)
    predicted = operator.forward(tx_flat, cir, tail_flat).reshape(-1)
    selected = mask.reshape(-1).bool()
    if not bool(selected.any()):
        return torch.zeros((), device=tx.device, dtype=torch.float32)
    residual = corrected[selected] - predicted[selected]
    return torch.mean(torch.abs(residual) ** 2).real


def _frame_lookahead_model_kwargs(frame) -> dict:
    """只传下一帧已收到前缀及其已知 Adapt Pilot，不传未来标签。"""

    received = getattr(frame, "lookahead_rx_symbols", None)
    pilots = getattr(frame, "lookahead_adapt_symbols", None)
    if received is None and pilots is None:
        return {}
    if received is None or pilots is None or received.shape != pilots.shape:
        raise ValueError("跨帧接收样本与已知 Adapt Pilot 必须同时存在且形状一致。")
    return {
        "lookahead_rx_symbols": received.unsqueeze(0).to(torch.complex64),
        "lookahead_adapt_symbols": pilots.unsqueeze(0).to(torch.complex64),
    }
