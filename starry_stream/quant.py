#!/usr/bin/env python3
"""Protected-W8 (W8A16) per-channel symmetric INT8 quantization for StarryStream on CUDA (MIT).

Quantizes every Conv2d, Linear, and GRU weight tensor with `numel > weight_threshold`
(default 4096) to per-output-channel symmetric `int8` with `float16` scales, while keeping
small sensitive layers (mask/gate output heads, biases, RMSNorm, ALiBi slopes) in `float16`.
"""
from __future__ import annotations

import copy
import pathlib
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

PROTECTED_W8_FORMAT = "starry_stream_protected_w8_v1"
DEFAULT_WEIGHT_THRESHOLD = 4096


def _quantize_per_channel_sym_int8(
    weight: torch.Tensor,
    scale_dtype: torch.dtype = torch.float16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-output-channel (axis 0) INT8 quantization in [-127, 127]."""
    w = weight.detach().to(torch.float32)
    reduce_dims = tuple(range(1, w.ndim))
    max_abs = w.abs().amax(dim=reduce_dims, keepdim=True)
    scale = (max_abs / 127.0).clamp(min=1e-8)
    scale_cast = scale.to(scale_dtype)
    q = torch.round(w / scale_cast.to(torch.float32)).clamp(-127, 127).to(torch.int8)
    return q.contiguous(), scale_cast.contiguous()


class ProtectedW8Conv2d(nn.Module):
    """Per-output-channel INT8 weight-only Conv2d (W8A16) for CUDA Tensor Cores."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: tuple[int, int],
        stride: tuple[int, int] = (1, 1),
        padding: tuple[int, int] = (0, 0),
        dilation: tuple[int, int] = (1, 1),
        groups: int = 1,
        has_bias: bool = True,
        scale_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups

        self.register_buffer(
            "weight_q",
            torch.empty((out_channels, in_channels // groups, kernel_size[0], kernel_size[1]), dtype=torch.int8),
        )
        self.register_buffer(
            "weight_scale",
            torch.empty((out_channels, 1, 1, 1), dtype=scale_dtype),
        )
        if has_bias:
            self.register_buffer("bias", torch.empty((out_channels,), dtype=scale_dtype))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_float(cls, mod: nn.Conv2d, scale_dtype: torch.dtype = torch.float16) -> "ProtectedW8Conv2d":
        qmod = cls(
            in_channels=mod.in_channels,
            out_channels=mod.out_channels,
            kernel_size=tuple(mod.kernel_size),
            stride=tuple(mod.stride),
            padding=tuple(mod.padding),
            dilation=tuple(mod.dilation),
            groups=mod.groups,
            has_bias=mod.bias is not None,
            scale_dtype=scale_dtype,
        )
        q, s = _quantize_per_channel_sym_int8(mod.weight, scale_dtype=scale_dtype)
        qmod.weight_q.copy_(q)
        qmod.weight_scale.copy_(s)
        if mod.bias is not None and qmod.bias is not None:
            qmod.bias.copy_(mod.bias.detach().to(scale_dtype))
        return qmod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_q.to(x.dtype) * self.weight_scale.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.conv2d(x, w, b, self.stride, self.padding, self.dilation, self.groups)


class ProtectedW8Linear(nn.Module):
    """Per-output-channel INT8 weight-only Linear (W8A16) for CUDA Tensor Cores."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        has_bias: bool = True,
        scale_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.register_buffer("weight_q", torch.empty((out_features, in_features), dtype=torch.int8))
        self.register_buffer("weight_scale", torch.empty((out_features, 1), dtype=scale_dtype))
        if has_bias:
            self.register_buffer("bias", torch.empty((out_features,), dtype=scale_dtype))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_float(cls, mod: nn.Linear, scale_dtype: torch.dtype = torch.float16) -> "ProtectedW8Linear":
        qmod = cls(
            in_features=mod.in_features,
            out_features=mod.out_features,
            has_bias=mod.bias is not None,
            scale_dtype=scale_dtype,
        )
        q, s = _quantize_per_channel_sym_int8(mod.weight, scale_dtype=scale_dtype)
        qmod.weight_q.copy_(q)
        qmod.weight_scale.copy_(s)
        if mod.bias is not None and qmod.bias is not None:
            qmod.bias.copy_(mod.bias.detach().to(scale_dtype))
        return qmod

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = self.weight_q.to(x.dtype) * self.weight_scale.to(x.dtype)
        b = self.bias.to(x.dtype) if self.bias is not None else None
        return F.linear(x, w, b)


class ProtectedW8GRU(nn.Module):
    """Single-layer unidirectional GRU with per-channel INT8 weights (W8A16).

    Supports both `unroll_gru=True` (via `weight_ih_l0` / `weight_hh_l0` properties)
    and `unroll_gru=False` (via cuDNN fused `torch._VF.gru` in FP16/BF16/FP32).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        batch_first: bool = True,
        has_bias: bool = True,
        scale_dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.num_layers = 1
        self.batch_first = batch_first
        self.bidirectional = False
        self.has_bias = has_bias

        gate_dim = 3 * hidden_size
        self.register_buffer("weight_ih_q", torch.empty((gate_dim, input_size), dtype=torch.int8))
        self.register_buffer("weight_ih_scale", torch.empty((gate_dim, 1), dtype=scale_dtype))
        self.register_buffer("weight_hh_q", torch.empty((gate_dim, hidden_size), dtype=torch.int8))
        self.register_buffer("weight_hh_scale", torch.empty((gate_dim, 1), dtype=scale_dtype))
        if has_bias:
            self.register_buffer("bias_ih_l0", torch.empty((gate_dim,), dtype=scale_dtype))
            self.register_buffer("bias_hh_l0", torch.empty((gate_dim,), dtype=scale_dtype))
        else:
            self.register_buffer("bias_ih_l0", None)
            self.register_buffer("bias_hh_l0", None)

    @classmethod
    def from_float(cls, mod: nn.GRU, scale_dtype: torch.dtype = torch.float16) -> "ProtectedW8GRU":
        assert mod.num_layers == 1 and not mod.bidirectional, "ProtectedW8GRU expects 1-layer unidirectional GRU"
        qmod = cls(
            input_size=mod.input_size,
            hidden_size=mod.hidden_size,
            batch_first=mod.batch_first,
            has_bias=mod.bias,
            scale_dtype=scale_dtype,
        )
        q_ih, s_ih = _quantize_per_channel_sym_int8(mod.weight_ih_l0, scale_dtype=scale_dtype)
        q_hh, s_hh = _quantize_per_channel_sym_int8(mod.weight_hh_l0, scale_dtype=scale_dtype)
        qmod.weight_ih_q.copy_(q_ih)
        qmod.weight_ih_scale.copy_(s_ih)
        qmod.weight_hh_q.copy_(q_hh)
        qmod.weight_hh_scale.copy_(s_hh)
        if mod.bias and qmod.bias_ih_l0 is not None and qmod.bias_hh_l0 is not None:
            qmod.bias_ih_l0.copy_(mod.bias_ih_l0.detach().to(scale_dtype))
            qmod.bias_hh_l0.copy_(mod.bias_hh_l0.detach().to(scale_dtype))
        return qmod

    @property
    def weight_ih_l0(self) -> torch.Tensor:
        return self.weight_ih_q.to(self.weight_ih_scale.dtype) * self.weight_ih_scale

    @property
    def weight_hh_l0(self) -> torch.Tensor:
        return self.weight_hh_q.to(self.weight_hh_scale.dtype) * self.weight_hh_scale

    def forward(self, x: torch.Tensor, hx: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        dtype = x.dtype
        if hx is None:
            batch_size = x.size(0) if self.batch_first else x.size(1)
            hx = torch.zeros(1, batch_size, self.hidden_size, device=x.device, dtype=dtype)
        else:
            hx = hx.to(dtype)

        w_ih = self.weight_ih_q.to(dtype) * self.weight_ih_scale.to(dtype)
        w_hh = self.weight_hh_q.to(dtype) * self.weight_hh_scale.to(dtype)
        if self.has_bias and self.bias_ih_l0 is not None and self.bias_hh_l0 is not None:
            params = (w_ih, w_hh, self.bias_ih_l0.to(dtype), self.bias_hh_l0.to(dtype))
        else:
            params = (w_ih, w_hh)
        out, h_n = torch._VF.gru(
            x,
            hx,
            params,
            self.has_bias,
            1,
            0.0,
            False,
            False,
            self.batch_first,
        )
        return out, h_n


def _replace_protected_w8_modules(
    module: nn.Module,
    *,
    weight_threshold: int = DEFAULT_WEIGHT_THRESHOLD,
    scale_dtype: torch.dtype = torch.float16,
    stats: dict[str, int],
) -> None:
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Conv2d) and child.weight.numel() > weight_threshold:
            setattr(module, name, ProtectedW8Conv2d.from_float(child, scale_dtype=scale_dtype))
            stats["quantized_layers"] += 1
            stats["quantized_params"] += child.weight.numel()
        elif isinstance(child, nn.Linear) and child.weight.numel() > weight_threshold:
            setattr(module, name, ProtectedW8Linear.from_float(child, scale_dtype=scale_dtype))
            stats["quantized_layers"] += 1
            stats["quantized_params"] += child.weight.numel()
        elif isinstance(child, nn.GRU) and (
            child.weight_ih_l0.numel() > weight_threshold or child.weight_hh_l0.numel() > weight_threshold
        ):
            setattr(module, name, ProtectedW8GRU.from_float(child, scale_dtype=scale_dtype))
            stats["quantized_layers"] += 1
            stats["quantized_params"] += child.weight_ih_l0.numel() + child.weight_hh_l0.numel()
        else:
            _replace_protected_w8_modules(
                child,
                weight_threshold=weight_threshold,
                scale_dtype=scale_dtype,
                stats=stats,
            )


def _cast_remaining_float_tensors(model: nn.Module, dtype: torch.dtype) -> None:
    """Cast all remaining float parameters/buffers (except `hann_window`) to `dtype`."""
    for p in model.parameters():
        if p.is_floating_point():
            p.data = p.data.to(dtype)
    for name, buf in model.named_buffers():
        if buf is not None and buf.is_floating_point() and name != "hann_window":
            buf.data = buf.data.to(dtype)


def quantize_protected_w8(
    model: nn.Module,
    *,
    weight_threshold: int = DEFAULT_WEIGHT_THRESHOLD,
    compute_dtype: torch.dtype = torch.float16,
    inplace: bool = False,
) -> tuple[nn.Module, dict[str, Any]]:
    """Convert a float StarryStream model to CUDA-ready Protected-W8 (W8A16)."""
    qmodel = model if inplace else copy.deepcopy(model)
    qmodel = qmodel.to("cpu").eval()
    total_params = sum(p.numel() for p in qmodel.parameters())

    stats: dict[str, int] = {"quantized_layers": 0, "quantized_params": 0}
    _replace_protected_w8_modules(
        qmodel,
        weight_threshold=weight_threshold,
        scale_dtype=compute_dtype,
        stats=stats,
    )
    _cast_remaining_float_tensors(qmodel, compute_dtype)

    int8_bytes = sum(
        b.numel() * b.element_size() for b in qmodel.buffers() if b.dtype == torch.int8
    )
    fp_bytes = sum(
        t.numel() * t.element_size()
        for t in list(qmodel.parameters()) + [b for n, b in qmodel.named_buffers() if n != "hann_window"]
        if t.dtype != torch.int8
    )
    meta: dict[str, Any] = {
        "scheme": "per_channel_symmetric_int8_w8a16",
        "weight_threshold": weight_threshold,
        "compute_dtype": str(compute_dtype).replace("torch.", ""),
        "total_params": total_params,
        "quantized_layers": stats["quantized_layers"],
        "quantized_params": stats["quantized_params"],
        "protected_fp16_params": total_params - stats["quantized_params"],
        "int8_weight_bytes": int8_bytes,
        "fp16_metadata_bytes": fp_bytes,
        "total_weight_bytes": int8_bytes + fp_bytes,
    }
    qmodel._is_protected_w8 = True  # type: ignore[attr-defined]
    qmodel._w8_compute_dtype = compute_dtype  # type: ignore[attr-defined]
    qmodel._w8_meta = meta  # type: ignore[attr-defined]
    return qmodel.eval(), meta


def is_protected_w8(model: nn.Module) -> bool:
    return bool(getattr(model, "_is_protected_w8", False))


def save_protected_w8_checkpoint(
    model: nn.Module,
    out_path: str | pathlib.Path,
    *,
    weight_threshold: int = DEFAULT_WEIGHT_THRESHOLD,
    compute_dtype: torch.dtype = torch.float16,
) -> dict[str, Any]:
    """Quantize a StarryStream model to Protected-W8 and save a compact CUDA `.pt` checkpoint."""
    qmodel, meta = quantize_protected_w8(
        model,
        weight_threshold=weight_threshold,
        compute_dtype=compute_dtype,
        inplace=False,
    )
    out = pathlib.Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": PROTECTED_W8_FORMAT,
        "version": "v1",
        "cfg": qmodel.cfg.to_dict(),  # type: ignore[attr-defined]
        "quantization": meta,
        "state_dict": qmodel.state_dict(),
    }
    torch.save(payload, str(out))
    return meta


def apply_protected_w8_skeleton(
    model: nn.Module,
    *,
    weight_threshold: int = DEFAULT_WEIGHT_THRESHOLD,
    compute_dtype: torch.dtype = torch.float16,
    meta: dict[str, Any] | None = None,
) -> nn.Module:
    """Replace eligible layers with Protected-W8 modules so a saved W8 `state_dict` can be loaded."""
    stats: dict[str, int] = {"quantized_layers": 0, "quantized_params": 0}
    _replace_protected_w8_modules(
        model,
        weight_threshold=weight_threshold,
        scale_dtype=compute_dtype,
        stats=stats,
    )
    _cast_remaining_float_tensors(model, compute_dtype)
    model._is_protected_w8 = True  # type: ignore[attr-defined]
    model._w8_compute_dtype = compute_dtype  # type: ignore[attr-defined]
    model._w8_meta = meta or stats  # type: ignore[attr-defined]
    return model
