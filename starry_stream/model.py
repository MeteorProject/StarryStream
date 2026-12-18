#!/usr/bin/env python3
"""MIT-licensed implementation of StarryStream-SCNet v1 (Hybrid GRU + Sliding-Window Local Attn).

Architecture overview:
  1. Vocal-Optimized Subband Geometry (`freq_profile="f96"`, F: 2048 -> 768 -> 352 -> 96, 32-aligned):
     - 0–345 Hz:      32 tokens @ 10.77 Hz/tok (stride 1 harmonic pitch resolution)
     - 345–1,378 Hz:  24 tokens @ 43.07 Hz/tok
     - 1.38–3.45 kHz: 24 tokens @ 86.13 Hz/tok (core vocal formant band)
     - 3.45–5.51 kHz:  8 tokens @ 172–345 Hz/tok (vocal presence)
     - 5.51–11.0 kHz:  4 tokens (sibilants & synthetic high formants)
     - 11.0–22.05 kHz: 4 tokens (air & hi-hat separation)
  2. Hybrid Dual-Path Bottleneck (`D=192`, `L=8`, `H=6`, `d_h=32` strictly ANE-aligned):
     - Cross-Band: bidirectional Gated RoPE Self-Attention along F_bot + LeakyReGLU FFN (0 ms latency)
     - Narrow-Band: Causal DWConv (k=5) + F_bot-parallel Uni-GRU + `SlidingWindowNarrowBandGQA`
       (W=64 frames = 1.49 s, static ALiBi-init learnable relative bias, zero-init `state_la_valid`,
       pure B=1 4D NCHW zero-copy GQA matmul) + LeakyReGLU FFN.
  3. Protected INT8 Weight Quantization (W8):
     - Raises `weight_threshold` so tiny sensitive output projections (`dec1` mask head, `vad_head`, gates) stay FP16.
"""
from __future__ import annotations

import copy
import dataclasses
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from starry_stream.blocks import (
    ACTIVE_BINS,
    BINS,
    HOP,
    NFFT,
    PADDED_BINS,
    ChannelRMSNorm,
    StreamingDualPathBlock,
    VocalSubbandDecoderStage,
    VocalSubbandEncoderStage,
    _patch_coreml_cast,
    causal_istft,
    causal_stft,
    make_periodic_hann,
)

MASK_NEG_VAL = -1e4  # Safely inside FP16 [-65504, 65504] with exp(-1e4) == 0 in FP16 & FP32

SUBBAND_PROFILES: dict[str, dict[str, Any]] = {
    # Default 96-band vocal-optimized profile: 2048 -> 768 -> 352 -> 96
    # 0-345Hz: 32 tok @ 10.8Hz (stride 1) | 345-1378Hz: 24 tok @ 43.1Hz | 1.38-3.45kHz: 24 tok @ 86.1Hz
    # 3.45-5.51kHz: 8 tok | 5.51-11.0kHz: 4 tok | 11.0-22.05kHz: 4 tok
    "f96": {
        "f_stages": (768, 352, 96),
        "enc": [
            # Stage 1: 2048 -> 512 + 128 + 128 = 768 (24 * 32)
            [(512, 3, 1, 1), (512, 4, 4, 0), (1024, 8, 8, 0)],
            # Stage 2: 768 -> 128 + 128 + 96 = 352 (11 * 32)
            [(128, 3, 1, 1), (256, 4, 2, 1), (384, 4, 4, 0)],
            # Stage 3: 352 -> 32 + 48 + 16 = 96 (3 * 32)
            [(32, 3, 1, 1), (192, 4, 4, 0), (128, 8, 8, 0)],
        ],
        "dec": [
            # Dec 3: 96 -> 32 + 192 + 128 = 352
            [(32, 1, False), (48, 4, False), (16, 8, False)],
            # Dec 2: 352 -> 128 + 256 + 384 = 768
            [(128, 1, False), (128, 2, True), (96, 4, False)],
            # Dec 1: 768 -> 512 + 512 + 1024 = 2048
            [(512, 1, False), (128, 4, False), (128, 8, False)],
        ],
    },
}


@dataclasses.dataclass
class StarryStreamConfig:
    freq_profile: str = "f96"
    n_fft: int = NFFT
    hop_length: int = HOP
    lookahead_frames: int = 3  # 3 frames = 69.66 ms lookahead -> 185.76 ms total RT chunked delay
    chunk_frames: int = 2
    channels: tuple[int, int, int] = (32, 64, 192)
    num_layers: int = 8
    num_heads: int = 6  # dim_head = 192 / 6 = 32 (strictly 32-aligned)
    ffn_mult: int = 2
    dw_kernel_t: int = 5
    gate_bias: float = 2.5
    # Narrow-Band Sliding-Window Causal Local Attention config
    local_attn_layers: tuple[int, ...] = (2, 4, 6, 7)
    local_window: int = 64  # 64 frames = 1.49 s (32-aligned)
    local_num_heads: int = 6
    local_kv_heads: int = 2

    @property
    def f_stages(self) -> tuple[int, int, int]:
        return SUBBAND_PROFILES[self.freq_profile]["f_stages"]

    @property
    def f_bot(self) -> int:
        return self.f_stages[2]

    def to_dict(self) -> dict[str, Any]:
        d = dataclasses.asdict(self)
        d["channels"] = list(self.channels)
        d["local_attn_layers"] = list(self.local_attn_layers)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "StarryStreamConfig":
        d = dict(d)
        if "channels" in d:
            d["channels"] = tuple(d["channels"])
        if "local_attn_layers" in d:
            d["local_attn_layers"] = tuple(d["local_attn_layers"])
        return cls(**d)


def _alibi_slopes(num_heads: int, window: int) -> torch.Tensor:
    """Geometric ALiBi slopes scaled cleanly to the sliding window length W (0.74s or 1.49s)."""
    base = 2.0 ** (-8.0 / max(num_heads, 1))
    exps = torch.arange(1, num_heads + 1, dtype=torch.float32)
    # Keep maximum edge bias comparable between W=32 and W=64
    scale = 0.5 * (32.0 / float(max(window, 32)))
    return (base ** exps) * scale


class SlidingWindowNarrowBandGQA(nn.Module):
    """Strictly causal narrow-band sliding-window GQA/MQA/MHA along T for each bottleneck freq bin (F_bot).

    Guarantees:
      - Translation-invariant static relative bias `rel_bias[H_q, W]` (ALiBi-initialized, learnable).
      - Zero-initialized `kv_valid` state (`0.0` = unwritten, `1.0` = valid) so cold-start and seek resets
        match full-sequence inference to < 1e-6 FP32 with zero custom state init in Core ML `MLState`.
      - Pure B=1 4D NCHW zero-copy GQA matmul on inference (`[1, F*H_kv, g*K, dh] x [1, F*H_kv, dh, W+K-1]`),
        preserving `B=1` for Apple M4 ANE correctness.
    """

    def __init__(
        self,
        dim: int = 192,
        freq_len: int = 96,
        num_heads: int = 6,
        kv_heads: int = 2,
        window: int = 64,
        chunk_frames: int = 2,
    ):
        super().__init__()
        assert dim % num_heads == 0, f"dim={dim} must be divisible by num_heads={num_heads}"
        assert num_heads % kv_heads == 0, f"num_heads={num_heads} must be divisible by kv_heads={kv_heads}"
        assert window >= 32 and window % 32 == 0, "Window must be 32-aligned for Apple ANE MLState"
        self.dim = dim
        self.freq_len = freq_len
        self.num_heads = num_heads
        self.kv_heads = kv_heads
        self.group_size = num_heads // kv_heads
        self.dim_head = dim // num_heads
        self.kv_dim = kv_heads * self.dim_head
        self.window = window
        self.chunk_frames = chunk_frames
        self.scale = self.dim_head ** -0.5

        self.norm = ChannelRMSNorm(dim, channels_first=True)
        self.to_q = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.to_kv = nn.Conv2d(dim, self.kv_dim * 2, kernel_size=1, bias=False)
        self.to_gates = nn.Conv2d(dim, num_heads, kernel_size=1, bias=True)
        self.to_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

        nn.init.zeros_(self.to_out.weight)
        nn.init.constant_(self.to_gates.bias, 1.0)

        slopes = _alibi_slopes(num_heads, window)  # [H_q]
        deltas = torch.arange(window, dtype=torch.float32)  # [0, 1, ..., W-1]
        self.rel_bias = nn.Parameter(-slopes[:, None] * deltas[None, :])  # [H_q, W]

        self._register_stream_buffers(chunk_frames)

    def _register_stream_buffers(self, K: int) -> None:
        W = self.window
        L_win = W + K - 1
        i_idx = torch.arange(K, dtype=torch.long)[:, None]
        j_idx = torch.arange(L_win, dtype=torch.long)[None, :]
        delta = (W - 1 + i_idx) - j_idx  # [K, L_win]
        valid = (delta >= 0) & (delta < W)
        causal_mask = torch.where(valid, torch.zeros((K, L_win)), torch.full((K, L_win), MASK_NEG_VAL))
        delta_clamped = delta.clamp(0, W - 1)
        self.register_buffer("stream_causal_mask", causal_mask, persistent=False)
        self.register_buffer("stream_delta_idx", delta_clamped, persistent=False)

    def forward_full(self, x: torch.Tensor) -> torch.Tensor:
        """Exact O(T * W) causal sliding-window forward for arbitrary sequence lengths."""
        B, D, F_len, T = x.shape
        W = self.window
        H_q = self.num_heads
        H_kv = self.kv_heads
        g = self.group_size
        dh = self.dim_head

        h = self.norm(x)
        q = self.to_q(h)
        k, v = self.to_kv(h).chunk(2, dim=1)
        gates = torch.sigmoid(self.to_gates(h))

        q_bf = q.reshape(B, H_kv, g, dh, F_len, T).permute(0, 4, 1, 2, 5, 3).reshape(B * F_len, H_kv, g, T, dh)
        k_bf = k.reshape(B, H_kv, dh, F_len, T).permute(0, 3, 1, 4, 2).reshape(B * F_len, H_kv, T, dh)
        v_bf = v.reshape(B, H_kv, dh, F_len, T).permute(0, 3, 1, 4, 2).reshape(B * F_len, H_kv, T, dh)

        k_pad = F.pad(k_bf, (0, 0, W - 1, 0))
        v_pad = F.pad(v_bf, (0, 0, W - 1, 0))
        k_win = k_pad.unfold(dimension=2, size=W, step=1)  # [B*F, H_kv, T, dh, W]
        v_win = v_pad.unfold(dimension=2, size=W, step=1).transpose(-1, -2)  # [B*F, H_kv, T, W, dh]

        scores = torch.einsum("bkgtd,bktdw->bkgtw", q_bf, k_win) * self.scale
        rel_w = self.rel_bias.flip(-1).reshape(1, H_kv, g, 1, W)
        scores = scores + rel_w

        t_idx = torch.arange(T, device=x.device)[:, None]
        w_idx = torch.arange(W, device=x.device)[None, :]
        valid_tw = (t_idx - (W - 1) + w_idx) >= 0
        cold_mask = torch.where(
            valid_tw,
            torch.zeros((T, W), device=x.device, dtype=scores.dtype),
            torch.full((T, W), MASK_NEG_VAL, device=x.device, dtype=scores.dtype),
        )
        scores = scores + cold_mask[None, None, None, :, :]

        attn = torch.softmax(scores, dim=-1)
        out = torch.einsum("bkgtw,bktwd->bkgtd", attn, v_win)

        out = out.reshape(B, F_len, H_q, T, dh).permute(0, 2, 1, 3, 4)
        out = out * gates.unsqueeze(-1)
        out = out.permute(0, 1, 4, 2, 3).reshape(B, D, F_len, T)
        return x + self.to_out(out)

    def forward_streaming(
        self,
        x: torch.Tensor,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        valid_win_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Pure B=1 4D NCHW streaming chunk forward (zero-copy GQA/MQA/MHA, Apple M4 ANE optimized)."""
        B, D, F_len, K = x.shape
        W = self.window
        H_q = self.num_heads
        H_kv = self.kv_heads
        g = self.group_size
        dh = self.dim_head
        L_win = W + K - 1

        if K == self.chunk_frames:
            causal_mask = self.stream_causal_mask
            delta_idx = self.stream_delta_idx
        else:
            i_idx = torch.arange(K, device=x.device)[:, None]
            j_idx = torch.arange(L_win, device=x.device)[None, :]
            delta = (W - 1 + i_idx) - j_idx
            valid = (delta >= 0) & (delta < W)
            causal_mask = torch.where(
                valid,
                torch.zeros((K, L_win), device=x.device, dtype=x.dtype),
                torch.full((K, L_win), MASK_NEG_VAL, device=x.device, dtype=x.dtype),
            )
            delta_idx = delta.clamp(0, W - 1)

        h = self.norm(x)
        q = self.to_q(h)
        k_new, v_new = self.to_kv(h).chunk(2, dim=1)
        gates = torch.sigmoid(self.to_gates(h))

        k_new_p = k_new.permute(0, 2, 3, 1)  # [B, F, K, H_kv*dh]
        v_new_p = v_new.permute(0, 2, 3, 1)
        k_cat = torch.cat([k_cache, k_new_p], dim=2)
        v_cat = torch.cat([v_cache, v_new_p], dim=2)
        new_k_cache = k_cat[:, :, -W:, :]
        new_v_cache = v_cat[:, :, -W:, :]

        k_win = k_cat[:, :, 1:, :]
        v_win = v_cat[:, :, 1:, :]

        q_4d = (
            q.reshape(B, H_kv, g, dh, F_len, K)
            .permute(0, 4, 1, 2, 5, 3)
            .reshape(B, F_len * H_kv, g * K, dh)
        )
        k_4d = (
            k_win.reshape(B, F_len, L_win, H_kv, dh)
            .permute(0, 1, 3, 4, 2)
            .reshape(B, F_len * H_kv, dh, L_win)
        )
        v_4d = (
            v_win.reshape(B, F_len, L_win, H_kv, dh)
            .permute(0, 1, 3, 2, 4)
            .reshape(B, F_len * H_kv, L_win, dh)
        )

        scores = torch.matmul(q_4d, k_4d) * self.scale
        rel_gathered = self.rel_bias[:, delta_idx]  # [H_q, K, L_win]
        rel_4d = rel_gathered.reshape(1, H_kv, g * K, L_win).repeat(1, F_len, 1, 1)
        causal_4d = causal_mask.to(dtype=scores.dtype).unsqueeze(0).repeat(g, 1, 1).reshape(1, 1, g * K, L_win)

        scores = scores + rel_4d + causal_4d + valid_win_mask.to(dtype=scores.dtype)
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v_4d)

        out = out.reshape(B, F_len, H_q, K, dh).permute(0, 2, 1, 3, 4)
        out = out * gates.unsqueeze(-1)
        out = out.permute(0, 1, 4, 2, 3).reshape(B, D, F_len, K)
        return x + self.to_out(out), new_k_cache, new_v_cache


class HybridStreamingDualPathBlock(StreamingDualPathBlock):
    """Dual-path block with optional local attention after the narrow-band GRU."""

    def __init__(
        self,
        dim: int = 192,
        freq_len: int = 96,
        num_heads: int = 6,
        ffn_mult: int = 2,
        dw_kernel_t: int = 5,
        use_local_attn: bool = False,
        local_window: int = 64,
        local_num_heads: int = 6,
        local_kv_heads: int = 2,
        chunk_frames: int = 2,
    ):
        super().__init__(
            dim=dim,
            freq_len=freq_len,
            num_heads=num_heads,
            ffn_mult=ffn_mult,
            dw_kernel_t=dw_kernel_t,
        )
        self.use_local_attn = use_local_attn
        if use_local_attn:
            self.local_attn = SlidingWindowNarrowBandGQA(
                dim=dim,
                freq_len=freq_len,
                num_heads=local_num_heads,
                kv_heads=local_kv_heads,
                window=local_window,
                chunk_frames=chunk_frames,
            )
        else:
            self.local_attn = None

    def forward(
        self,
        x: torch.Tensor,
        conv_cache: torch.Tensor | None = None,
        gru_h: torch.Tensor | None = None,
        k_cache: torch.Tensor | None = None,
        v_cache: torch.Tensor | None = None,
        valid_win_mask: torch.Tensor | None = None,
        unroll_gru: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        B, D, F_len, T = x.shape

        # 1. Cross-Band along F (bidirectional, 0 delay)
        x = self.cb_attn(x)
        x = self.cb_ffn(x)

        # 2. Narrow-Band Causal DWConv(k_t=5) with gating
        h_dw = self.dw_norm(x)
        if conv_cache is None:
            h_pad = F.pad(h_dw, (self.dw_pad, 0))
            new_conv_cache = None
        else:
            h_pad = torch.cat([conv_cache, h_dw], dim=-1)
            new_conv_cache = h_pad[:, :, :, -self.dw_pad :]
        dw_feat = self.dw_conv(h_pad)
        dw_gate = torch.sigmoid(self.dw_gate(h_dw))
        x = x + self.dw_proj(F.leaky_relu(dw_feat, 0.1) * dw_gate)

        # 3. Narrow-Band Unidirectional GRU (F_bot parallel streams along T)
        h_in = self.gru_norm(x)
        if unroll_gru:
            assert gru_h is not None, "unroll_gru=True requires explicit gru_h"
            g_out, new_gru_h = self._run_gru_4d_unrolled(h_in, gru_h)
        else:
            x_seq = h_in.permute(0, 2, 3, 1).reshape(B * F_len, T, D)
            if gru_h is None:
                g_seq, _ = self.gru(x_seq)
                new_gru_h = None
            else:
                g_seq, h_last = self.gru(x_seq, gru_h.reshape(1, B * F_len, D).contiguous())
                new_gru_h = h_last.reshape(B, F_len, D)
            g_out = g_seq.reshape(B, F_len, T, D).permute(0, 3, 1, 2)
        x = x + self.gru_proj(g_out)

        # 4. Narrow-Band Sliding-Window Causal Local Attention (optional per layer)
        new_k_cache = None
        new_v_cache = None
        if self.local_attn is not None:
            if k_cache is None:
                x = self.local_attn.forward_full(x)
            else:
                assert v_cache is not None and valid_win_mask is not None
                x, new_k_cache, new_v_cache = self.local_attn.forward_streaming(
                    x, k_cache, v_cache, valid_win_mask
                )

        # 5. Narrow-Band Pointwise LeakyReGLU FFN
        x = self.nb_ffn(x)
        return x, new_conv_cache, new_gru_h, new_k_cache, new_v_cache


class StarryStreamSCNet(nn.Module):
    """StarryStream-SCNet v1: Causal streaming vocal separator."""

    def __init__(self, cfg: StarryStreamConfig | None = None):
        super().__init__()
        self.cfg = cfg or StarryStreamConfig()
        c1, c2, c3 = self.cfg.channels
        assert c1 % 32 == 0 and c2 % 32 == 0 and c3 % 32 == 0, f"Channels must be 32-aligned: {self.cfg.channels}"
        profile = SUBBAND_PROFILES[self.cfg.freq_profile]
        self.f1, self.f2, self.f_bot = profile["f_stages"]
        enc_specs = profile["enc"]
        dec_specs = profile["dec"]

        self.enc1 = VocalSubbandEncoderStage(4, c1, enc_specs[0])
        self.enc2 = VocalSubbandEncoderStage(c1, c2, enc_specs[1])
        self.enc3 = VocalSubbandEncoderStage(c2, c3, enc_specs[2])

        la_set = set(self.cfg.local_attn_layers)
        self.la_layer_indices = sorted(i for i in la_set if 0 <= i < self.cfg.num_layers)
        self.num_la_layers = len(self.la_layer_indices)

        self.bottleneck = nn.ModuleList([
            HybridStreamingDualPathBlock(
                dim=c3,
                freq_len=self.f_bot,
                num_heads=self.cfg.num_heads,
                ffn_mult=self.cfg.ffn_mult,
                dw_kernel_t=self.cfg.dw_kernel_t,
                use_local_attn=(i in la_set),
                local_window=self.cfg.local_window,
                local_num_heads=self.cfg.local_num_heads,
                local_kv_heads=self.cfg.local_kv_heads,
                chunk_frames=self.cfg.chunk_frames,
            )
            for i in range(self.cfg.num_layers)
        ])

        self.dec3 = VocalSubbandDecoderStage(c3, c2, dec_specs[0], final_activation=True)
        self.dec2 = VocalSubbandDecoderStage(c2, c1, dec_specs[1], final_activation=True)
        self.dec1 = VocalSubbandDecoderStage(c1, 8, dec_specs[2], final_activation=False)

        self.vad_head = nn.Sequential(
            nn.Linear(c3 * 2, c2),
            nn.LeakyReLU(0.1),
            nn.Linear(c2, 1),
        )
        nn.init.constant_(self.vad_head[-1].bias, 1.0)

        self.register_buffer("hann_window", make_periodic_hann(self.cfg.n_fft), persistent=False)

    def init_streaming_state(
        self,
        batch_size: int = 1,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> dict[str, torch.Tensor]:
        """Allocate all-zero 32-aligned streaming state tensors (matches Core ML MLState default zero init!)."""
        c1, c2, c3 = self.cfg.channels
        L_la = self.cfg.lookahead_frames
        n_layers = self.cfg.num_layers
        dw_pad = self.cfg.dw_kernel_t - 1
        W = self.cfg.local_window
        kv_dim = self.cfg.local_kv_heads * (c3 // self.cfg.local_num_heads)
        n_loc = max(1, self.num_la_layers)
        return {
            "in_delay": torch.zeros(batch_size, 4 * L_la, PADDED_BINS, device=device, dtype=dtype),
            "s1": torch.zeros(batch_size, 4, self.f1, c1, device=device, dtype=dtype),
            "s2": torch.zeros(batch_size, 4, self.f2, c2, device=device, dtype=dtype),
            "s3": torch.zeros(batch_size, 4, self.f_bot, c3, device=device, dtype=dtype),
            "bn_conv": torch.zeros(batch_size, n_layers * dw_pad, self.f_bot, c3, device=device, dtype=dtype),
            "bn_gru": torch.zeros(batch_size, n_layers, self.f_bot, c3, device=device, dtype=dtype),
            "la_k": torch.zeros(batch_size, n_loc * self.f_bot, W, kv_dim, device=device, dtype=dtype),
            "la_v": torch.zeros(batch_size, n_loc * self.f_bot, W, kv_dim, device=device, dtype=dtype),
            "la_valid": torch.zeros(batch_size, 1, 1, W, device=device, dtype=dtype),
        }

    def _combine_mask_and_residual(
        self,
        raw_out_2048: torch.Tensor,
        x_delayed: torch.Tensor,
        vad_logit: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        raw_out = F.pad(raw_out_2048, (0, 0, 0, BINS - ACTIVE_BINS))
        mask = 2.0 * torch.tanh(raw_out[:, :4] * 0.5)
        res = raw_out[:, 4:]

        l_re = mask[:, 0] * x_delayed[:, 0] - mask[:, 1] * x_delayed[:, 1] + res[:, 0]
        l_im = mask[:, 0] * x_delayed[:, 1] + mask[:, 1] * x_delayed[:, 0] + res[:, 1]
        r_re = mask[:, 2] * x_delayed[:, 2] - mask[:, 3] * x_delayed[:, 3] + res[:, 2]
        r_im = mask[:, 2] * x_delayed[:, 3] + mask[:, 3] * x_delayed[:, 2] + res[:, 3]
        voc_raw = torch.stack([l_re, l_im, r_re, r_im], dim=1)

        soft_gate = torch.sigmoid(vad_logit + self.cfg.gate_bias).unsqueeze(2)
        voc_stft = voc_raw * soft_gate
        vocal_prob = torch.sigmoid(vad_logit)
        return voc_stft, vocal_prob

    def forward_stft(
        self,
        stft_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        T = stft_in.shape[-1]
        L_la = self.cfg.lookahead_frames
        x_delayed = F.pad(stft_in, (L_la, 0))[:, :, :, :T] if L_la > 0 else stft_in

        s1, _ = self.enc1(stft_in[:, :, :ACTIVE_BINS, :])
        s2, _ = self.enc2(s1)
        s3, _ = self.enc3(s2)

        h = s3
        for blk in self.bottleneck:
            h, _, _, _, _ = blk(h)

        h_mean = h.mean(dim=2)
        h_max = h.amax(dim=2)
        vad_in = torch.cat([h_mean, h_max], dim=1).transpose(1, 2)
        vad_logit = self.vad_head(vad_in).transpose(1, 2)

        d2, _ = self.dec3(h, s3)
        d1, _ = self.dec2(d2, s2)
        raw_out_2048, _ = self.dec1(d1, s1)

        voc_stft, vocal_prob = self._combine_mask_and_residual(raw_out_2048, x_delayed, vad_logit)
        return voc_stft, vad_logit, vocal_prob

    def forward(
        self,
        wav: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mix_stft = causal_stft(wav, self.hann_window, self.cfg.n_fft, self.cfg.hop_length)
        voc_stft, vad_logit, vocal_prob = self.forward_stft(mix_stft)
        voc_wav = causal_istft(voc_stft, self.hann_window, self.cfg.n_fft, self.cfg.hop_length)
        return voc_wav, voc_stft, vad_logit, vocal_prob

    def forward_streaming_step(
        self,
        stft_chunk: torch.Tensor,
        state_in_delay: torch.Tensor,
        state_s1: torch.Tensor,
        state_s2: torch.Tensor,
        state_s3: torch.Tensor,
        state_bn_conv: torch.Tensor,
        state_bn_gru: torch.Tensor,
        state_la_k: torch.Tensor,
        state_la_v: torch.Tensor,
        state_la_valid: torch.Tensor,
        unroll_gru: bool = True,
    ) -> tuple[torch.Tensor, ...]:
        B, _, F_bins, K = stft_chunk.shape
        L_la = self.cfg.lookahead_frames
        dw_pad = self.cfg.dw_kernel_t - 1
        W = self.cfg.local_window
        F_bot = self.f_bot

        # 1. Input lookahead delay line (supports arbitrary L_la >= 1, e.g. 2 or 3!)
        prev_delay = state_in_delay[:, :, :F_bins].reshape(B, 4, L_la, F_bins).permute(0, 1, 3, 2)
        cat_in = torch.cat([prev_delay, stft_chunk], dim=-1)
        x_delayed = cat_in[:, :, :, :K]
        next_delay_2049 = cat_in[:, :, :, -L_la:].permute(0, 1, 3, 2).reshape(B, 4 * L_la, F_bins)
        new_in_delay = F.pad(next_delay_2049, (0, PADDED_BINS - F_bins))

        # 2. Unpack Encoder/Decoder caches
        enc1_c = state_s1[:, 0:2].permute(0, 3, 2, 1)
        dec1_c = state_s1[:, 2:4].permute(0, 3, 2, 1)
        enc2_c = state_s2[:, 0:2].permute(0, 3, 2, 1)
        dec2_c = state_s2[:, 2:4].permute(0, 3, 2, 1)
        enc3_c = state_s3[:, 0:2].permute(0, 3, 2, 1)
        dec3_c = state_s3[:, 2:4].permute(0, 3, 2, 1)

        s1, new_enc1_c = self.enc1(stft_chunk[:, :, :ACTIVE_BINS, :], enc1_c)
        s2, new_enc2_c = self.enc2(s1, enc2_c)
        s3, new_enc3_c = self.enc3(s2, enc3_c)

        # 3. Shared KV validity mask update (0.0 = unwritten -> -1e4, 1.0 = valid -> 0.0)
        ones_k = torch.ones((B, 1, 1, K), device=stft_chunk.device, dtype=state_la_valid.dtype)
        valid_cat = torch.cat([state_la_valid, ones_k], dim=-1)
        valid_win_mask = (valid_cat[:, :, :, 1:] - 1.0) * (-MASK_NEG_VAL)
        new_la_valid = valid_cat[:, :, :, -W:]

        # 4. Hybrid bottleneck layers
        h = s3
        new_bn_conv_list = []
        new_bn_gru_list = []
        new_la_k_list = []
        new_la_v_list = []
        la_slot = 0
        for idx, blk in enumerate(self.bottleneck):
            c_slice = state_bn_conv[:, idx * dw_pad : (idx + 1) * dw_pad].permute(0, 3, 2, 1)
            g_slice = state_bn_gru[:, idx]
            if blk.local_attn is not None:
                k_sl = state_la_k[:, la_slot * F_bot : (la_slot + 1) * F_bot]
                v_sl = state_la_v[:, la_slot * F_bot : (la_slot + 1) * F_bot]
                h, nc, ng, nk, nv = blk(
                    h,
                    conv_cache=c_slice,
                    gru_h=g_slice,
                    k_cache=k_sl,
                    v_cache=v_sl,
                    valid_win_mask=valid_win_mask,
                    unroll_gru=unroll_gru,
                )
                new_la_k_list.append(nk)
                new_la_v_list.append(nv)
                la_slot += 1
            else:
                h, nc, ng, _, _ = blk(h, conv_cache=c_slice, gru_h=g_slice, unroll_gru=unroll_gru)
            new_bn_conv_list.append(nc.permute(0, 3, 2, 1))
            new_bn_gru_list.append(ng.unsqueeze(1))

        new_bn_conv = torch.cat(new_bn_conv_list, dim=1)
        new_bn_gru = torch.cat(new_bn_gru_list, dim=1)
        new_la_k = torch.cat(new_la_k_list, dim=1) if new_la_k_list else state_la_k
        new_la_v = torch.cat(new_la_v_list, dim=1) if new_la_v_list else state_la_v

        # 5. Vocal activity head
        h_mean = h.mean(dim=2)
        h_max = h.amax(dim=2)
        vad_in = torch.cat([h_mean, h_max], dim=1).transpose(1, 2)
        vad_logit = self.vad_head(vad_in).transpose(1, 2)

        # 6. Main vocal decoder
        d2, new_dec3_c = self.dec3(h, s3, dec3_c)
        d1, new_dec2_c = self.dec2(d2, s2, dec2_c)
        raw_out_2048, new_dec1_c = self.dec1(d1, s1, dec1_c)

        voc_stft, vocal_prob = self._combine_mask_and_residual(raw_out_2048, x_delayed, vad_logit)

        # 7. Repack Encoder/Decoder caches
        new_s1 = torch.cat([new_enc1_c.permute(0, 3, 2, 1), new_dec1_c.permute(0, 3, 2, 1)], dim=1)
        new_s2 = torch.cat([new_enc2_c.permute(0, 3, 2, 1), new_dec2_c.permute(0, 3, 2, 1)], dim=1)
        new_s3 = torch.cat([new_enc3_c.permute(0, 3, 2, 1), new_dec3_c.permute(0, 3, 2, 1)], dim=1)

        return (
            voc_stft,
            vocal_prob,
            new_in_delay,
            new_s1,
            new_s2,
            new_s3,
            new_bn_conv,
            new_bn_gru,
            new_la_k,
            new_la_v,
            new_la_valid,
        )


# ---------------------------------------------------------------------------
# Core ML Export Wrappers (macOS 15+ MLState & macOS 14 Explicit State)
# ---------------------------------------------------------------------------

class CoreMLStatefulWrapper(nn.Module):
    """macOS 15+ Core ML MLState wrapper for StarryStream-SCNet v1."""

    def __init__(self, model: StarryStreamSCNet, unroll_gru: bool = True):
        super().__init__()
        self.model = copy.deepcopy(model).eval().cpu()
        self.unroll_gru = unroll_gru
        init_st = self.model.init_streaming_state(batch_size=1, device="cpu", dtype=torch.float32)
        for name in STATE_NAMES:
            self.register_buffer(f"state_{name}", init_st[name])

    def forward(self, stft: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        (
            voc_stft,
            vocal_prob,
            n_in,
            n_s1,
            n_s2,
            n_s3,
            n_bc,
            n_bg,
            n_lk,
            n_lv,
            n_lval,
        ) = self.model.forward_streaming_step(
            stft,
            self.state_in_delay,
            self.state_s1,
            self.state_s2,
            self.state_s3,
            self.state_bn_conv,
            self.state_bn_gru,
            self.state_la_k,
            self.state_la_v,
            self.state_la_valid,
            unroll_gru=self.unroll_gru,
        )
        self.state_in_delay[0:1] = n_in
        self.state_s1[0:1] = n_s1
        self.state_s2[0:1] = n_s2
        self.state_s3[0:1] = n_s3
        self.state_bn_conv[0:1] = n_bc
        self.state_bn_gru[0:1] = n_bg
        self.state_la_k[0:1] = n_lk
        self.state_la_v[0:1] = n_lv
        self.state_la_valid[0:1] = n_lval
        return voc_stft, vocal_prob


class CoreMLExplicitStateWrapper(nn.Module):
    """macOS 14+ explicit state Core ML wrapper for StarryStream-SCNet v1."""

    def __init__(self, model: StarryStreamSCNet, unroll_gru: bool = True):
        super().__init__()
        self.model = copy.deepcopy(model).eval().cpu()
        self.unroll_gru = unroll_gru

    def forward(
        self,
        stft: torch.Tensor,
        state_in_delay: torch.Tensor,
        state_s1: torch.Tensor,
        state_s2: torch.Tensor,
        state_s3: torch.Tensor,
        state_bn_conv: torch.Tensor,
        state_bn_gru: torch.Tensor,
        state_la_k: torch.Tensor,
        state_la_v: torch.Tensor,
        state_la_valid: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        return self.model.forward_streaming_step(
            stft,
            state_in_delay,
            state_s1,
            state_s2,
            state_s3,
            state_bn_conv,
            state_bn_gru,
            state_la_k,
            state_la_v,
            state_la_valid,
            unroll_gru=self.unroll_gru,
        )


STATE_NAMES = ("in_delay", "s1", "s2", "s3", "bn_conv", "bn_gru", "la_k", "la_v", "la_valid")


def _quantize_w8_protected(mlmodel: Any, weight_threshold: int = 4096) -> Any:
    """Protected INT8 symmetric per-channel quantization: keeps tiny sensitive mask/gate/output heads in FP16."""
    import coremltools.optimize.coreml as cto

    op_cfg = cto.OpLinearQuantizerConfig(
        mode="linear_symmetric",
        dtype="int8",
        granularity="per_channel",
        weight_threshold=weight_threshold,
    )
    q_cfg = cto.OptimizationConfig(global_config=op_cfg)
    return cto.linear_quantize_weights(mlmodel, config=q_cfg)


def export_coreml_stateful(
    model: StarryStreamSCNet,
    out_pkg: str | Any,
    *,
    w8_pkg: str | Any | None = None,
    unroll_gru: bool = True,
    w8_weight_threshold: int = 4096,
) -> Any:
    import pathlib
    import shutil
    import coremltools as ct

    _patch_coreml_cast()
    out_path = pathlib.Path(out_pkg)
    K = model.cfg.chunk_frames
    wrapper = CoreMLStatefulWrapper(model, unroll_gru=unroll_gru).eval()
    dummy = torch.randn(1, 4, BINS, K, dtype=torch.float32)

    with torch.no_grad():
        traced = torch.jit.trace(wrapper, dummy, check_trace=False)

    states = [
        ct.StateType(
            wrapped_type=ct.TensorType(shape=tuple(getattr(wrapper, f"state_{nm}").shape), dtype=np.float16),
            name=f"state_{nm}",
        )
        for nm in STATE_NAMES
    ]

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        inputs=[ct.TensorType(name="stft", shape=(1, 4, BINS, K), dtype=np.float32)],
        outputs=[
            ct.TensorType(name="vocals_stft", dtype=np.float32),
            ct.TensorType(name="vocal_prob", dtype=np.float32),
        ],
        states=states,
    )
    if out_path.exists():
        shutil.rmtree(out_path)
    mlmodel.save(str(out_path))

    if w8_pkg is not None:
        w8_path = pathlib.Path(w8_pkg)
        q_model = _quantize_w8_protected(mlmodel, weight_threshold=w8_weight_threshold)
        if w8_path.exists():
            shutil.rmtree(w8_path)
        q_model.save(str(w8_path))

    return mlmodel


def export_coreml_explicit(
    model: StarryStreamSCNet,
    out_pkg: str | Any,
    *,
    w8_pkg: str | Any | None = None,
    unroll_gru: bool = True,
    w8_weight_threshold: int = 4096,
) -> Any:
    import pathlib
    import shutil
    import coremltools as ct

    _patch_coreml_cast()
    out_path = pathlib.Path(out_pkg)
    K = model.cfg.chunk_frames
    wrapper = CoreMLExplicitStateWrapper(model, unroll_gru=unroll_gru).eval()
    st = model.init_streaming_state(batch_size=1, device="cpu", dtype=torch.float32)
    dummy_args = (torch.randn(1, 4, BINS, K, dtype=torch.float32), *(st[nm] for nm in STATE_NAMES))
    with torch.no_grad():
        traced = torch.jit.trace(wrapper, dummy_args, check_trace=False)

    inputs = [ct.TensorType(name="stft", shape=(1, 4, BINS, K), dtype=np.float32)] + [
        ct.TensorType(name=f"state_{nm}", shape=tuple(st[nm].shape), dtype=np.float16)
        for nm in STATE_NAMES
    ]
    outputs = [
        ct.TensorType(name="vocals_stft", dtype=np.float32),
        ct.TensorType(name="vocal_prob", dtype=np.float32),
    ] + [ct.TensorType(name=f"out_{nm}", dtype=np.float16) for nm in STATE_NAMES]

    mlmodel = ct.convert(
        traced,
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS14,
        compute_precision=ct.precision.FLOAT16,
        inputs=inputs,
        outputs=outputs,
    )
    if out_path.exists():
        shutil.rmtree(out_path)
    mlmodel.save(str(out_path))

    if w8_pkg is not None:
        w8_path = pathlib.Path(w8_pkg)
        q_model = _quantize_w8_protected(mlmodel, weight_threshold=w8_weight_threshold)
        if w8_path.exists():
            shutil.rmtree(w8_path)
        q_model.save(str(w8_path))

    return mlmodel


def count_parameters(model: StarryStreamSCNet) -> dict[str, int]:
    total = sum(p.numel() for p in model.parameters())
    enc = sum(p.numel() for m in (model.enc1, model.enc2, model.enc3) for p in m.parameters())
    la = sum(p.numel() for blk in model.bottleneck if blk.local_attn is not None for p in blk.local_attn.parameters())
    bn = sum(p.numel() for p in model.bottleneck.parameters())
    dec = sum(p.numel() for m in (model.dec3, model.dec2, model.dec1) for p in m.parameters())
    vad = sum(p.numel() for p in model.vad_head.parameters())
    return {
        "total": total,
        "inference_total": total,
        "encoder": enc,
        "bottleneck": bn,
        "local_attn": la,
        "decoder": dec,
        "vad_head": vad,
    }


def load_checkpoint(
    checkpoint_path: str | Any,
    *,
    map_location: str | torch.device = "cpu",
) -> StarryStreamSCNet:
    """Load a StarryStream v1 PyTorch checkpoint (FP32 or CUDA Protected-W8) into an eval-mode model."""
    from starry_stream.quant import PROTECTED_W8_FORMAT, apply_protected_w8_skeleton

    ckpt = torch.load(str(checkpoint_path), map_location=map_location, weights_only=True)
    cfg = StarryStreamConfig.from_dict(ckpt.get("cfg", {}))
    model = StarryStreamSCNet(cfg)
    if ckpt.get("format") == PROTECTED_W8_FORMAT:
        qmeta = ckpt.get("quantization", {})
        dtype_name = qmeta.get("compute_dtype", "float16")
        compute_dtype = getattr(torch, dtype_name, torch.float16)
        apply_protected_w8_skeleton(
            model,
            weight_threshold=int(qmeta.get("weight_threshold", 4096)),
            compute_dtype=compute_dtype,
            meta=qmeta,
        )
    model.load_state_dict(ckpt.get("state_dict", ckpt), strict=True)
    return model.to(map_location).eval()
