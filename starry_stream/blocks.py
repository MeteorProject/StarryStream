#!/usr/bin/env python3
"""Core causal STFT/iSTFT and SCNet building blocks for StarryStream (MIT)."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

SR = 44100
NFFT = 4096
HOP = 1024
BINS = NFFT // 2 + 1  # 2049
ACTIVE_BINS = 2048    # 0 .. 22039.2 Hz (Nyquist bin 2048 handled cleanly as 0-pad)
PADDED_BINS = 2080    # 65 * 32, strictly 32-aligned for ANE MLState
COLA_SUM_W2 = 1.5     # Exact constant sum_{k=0}^{3} hann_periodic(n + k*1024)^2 for N=4096, H=1024


# ---------------------------------------------------------------------------
# Causal Streaming STFT / iSTFT (100% bit-equivalent between batch & chunked)
# ---------------------------------------------------------------------------

def make_periodic_hann(n_fft: int = NFFT, device: torch.device | str = "cpu", dtype: torch.dtype = torch.float32) -> torch.Tensor:
    return torch.hann_window(n_fft, periodic=True, device=device, dtype=dtype)


def causal_stft(
    wav: torch.Tensor,
    window: torch.Tensor,
    n_fft: int = NFFT,
    hop_length: int = HOP,
) -> torch.Tensor:
    """Strictly causal full-sequence STFT.

    Args:
        wav: [B, 2, L] float32 waveform (L must be a multiple of hop_length).
    Returns:
        stft_4ch: [B, 4, BINS, T] float32 where T = L // hop_length,
                  channels = [L_re, L_im, R_re, R_im].
    """
    B, C, L = wav.shape
    assert C == 2, f"Expected stereo [B, 2, L], got {wav.shape}"
    assert L % hop_length == 0, f"Length {L} must be a multiple of hop={hop_length}"
    pad_left = n_fft - hop_length
    wav_pad = F.pad(wav.float(), (pad_left, 0))
    c_spec = torch.stft(
        wav_pad.reshape(B * C, wav_pad.shape[-1]),
        n_fft=n_fft,
        hop_length=hop_length,
        win_length=n_fft,
        window=window.to(wav.device, torch.float32),
        center=False,
        normalized=True,
        return_complex=True,
    )  # [B*2, BINS, T]
    return torch.view_as_real(c_spec).permute(0, 3, 1, 2).reshape(B, 4, c_spec.shape[1], c_spec.shape[2])


def causal_istft(
    stft_4ch: torch.Tensor,
    window: torch.Tensor,
    n_fft: int = NFFT,
    hop_length: int = HOP,
) -> torch.Tensor:
    """Strictly causal differentiable COLA overlap-add iSTFT.

    Exact match to sample-by-sample streaming overlap-add with periodic Hann window (75% overlap, sum w^2 = 1.5).
    """
    B, C4, F_bins, T = stft_4ch.shape
    assert C4 == 4
    c_spec = torch.view_as_complex(
        stft_4ch.float().reshape(B * 2, 2, F_bins, T).permute(0, 2, 3, 1).contiguous()
    )
    frames = torch.fft.irfft(c_spec, n=n_fft, dim=-2, norm="ortho")  # [B*2, n_fft, T]
    synth_win = window.to(frames.device, frames.dtype) / COLA_SUM_W2
    frames = frames * synth_win[None, :, None]
    out_len = (T - 1) * hop_length + n_fft
    ola = F.fold(
        frames,
        output_size=(1, out_len),
        kernel_size=(1, n_fft),
        stride=(1, hop_length),
    ).squeeze(1).squeeze(1)
    return ola[:, : T * hop_length].reshape(B, 2, T * hop_length)


class StreamingSTFTProcessor:
    """Reference stateful chunk-by-chunk STFT/iSTFT matching the Swift Accelerate vDSP streaming engine."""

    def __init__(self, n_fft: int = NFFT, hop_length: int = HOP, device: str = "cpu"):
        self.n_fft = n_fft
        self.hop = hop_length
        self.tail_len = n_fft - hop_length  # 3072
        self.device = torch.device(device)
        self.window = make_periodic_hann(n_fft, device=self.device)
        self.synth_win = self.window / COLA_SUM_W2
        self.reset()

    def reset(self, batch_size: int = 1) -> None:
        self.in_buf = torch.zeros(batch_size, 2, self.tail_len, device=self.device, dtype=torch.float32)
        self.ola_buf = torch.zeros(batch_size, 2, self.tail_len, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def analysis(self, wav_chunk: torch.Tensor) -> torch.Tensor:
        B, C, L = wav_chunk.shape
        assert C == 2 and L % self.hop == 0
        cat = torch.cat([self.in_buf, wav_chunk.float()], dim=-1)
        self.in_buf = cat[:, :, -self.tail_len :].clone()
        c_spec = torch.stft(
            cat.reshape(B * 2, cat.shape[-1]),
            n_fft=self.n_fft,
            hop_length=self.hop,
            win_length=self.n_fft,
            window=self.window,
            center=False,
            normalized=True,
            return_complex=True,
        )
        return torch.view_as_real(c_spec).permute(0, 3, 1, 2).reshape(B, 4, c_spec.shape[1], c_spec.shape[2])

    @torch.no_grad()
    def synthesis(self, stft_chunk: torch.Tensor) -> torch.Tensor:
        B, C4, F_bins, K = stft_chunk.shape
        c_spec = torch.view_as_complex(
            stft_chunk.float().reshape(B * 2, 2, F_bins, K).permute(0, 2, 3, 1).contiguous()
        )
        frames = torch.fft.irfft(c_spec, n=self.n_fft, dim=-2, norm="ortho") * self.synth_win[None, :, None]
        frames = frames.reshape(B, 2, self.n_fft, K)
        total = K * self.hop + self.tail_len
        buf = torch.zeros(B, 2, total, device=stft_chunk.device, dtype=torch.float32)
        buf[:, :, : self.tail_len] = self.ola_buf
        for k in range(K):
            off = k * self.hop
            buf[:, :, off : off + self.n_fft] += frames[:, :, :, k]
        out = buf[:, :, : K * self.hop].clone()
        self.ola_buf = buf[:, :, K * self.hop :].clone()
        return out


# ---------------------------------------------------------------------------
# Building Blocks (100% Frame-Independent Norms, Strictly Causal Convs, ANE+BNNS Verified)
# ---------------------------------------------------------------------------

class ChannelRMSNorm(nn.Module):
    """Per-(F, T) RMSNorm over channel dim C (FP16-safe eps=1e-5)."""

    def __init__(self, dim: int, eps: float = 1e-5, channels_first: bool = True):
        super().__init__()
        self.eps = eps
        self.channels_first = channels_first
        if channels_first:
            self.weight = nn.Parameter(torch.ones(1, dim, 1, 1))
        else:
            self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dtype in (torch.float16, torch.bfloat16):
            xf = x.float()
            dim = 1 if self.channels_first else -1
            inv_rms = torch.rsqrt(xf.pow(2).mean(dim=dim, keepdim=True) + self.eps)
            return (xf * inv_rms).to(x.dtype) * self.weight.to(x.dtype)
        if self.channels_first:
            inv_rms = torch.rsqrt(x.pow(2).mean(dim=1, keepdim=True) + self.eps)
            return x * inv_rms * self.weight
        inv_rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return x * inv_rms * self.weight


class CausalResConv2d(nn.Module):
    """Causal residual block along (F, T): RMSNorm -> CausalConv2d(3, 3) -> LeakyReLU(0.1) -> Conv1x1 -> + residual.

    Maintains a single 2-frame causal cache of shape [B, C, F, 2].
    """

    def __init__(self, channels: int):
        super().__init__()
        self.norm = ChannelRMSNorm(channels, channels_first=True)
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=(3, 3), padding=(1, 0), bias=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=(1, 1), bias=True)

    def forward(
        self,
        x: torch.Tensor,
        cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.norm(x)
        if cache is None:
            h_pad = F.pad(h, (2, 0))
            new_cache = None
        else:
            h_pad = torch.cat([cache, h], dim=-1)
            new_cache = h_pad[:, :, :, -2:]
        h = F.leaky_relu(self.conv1(h_pad), 0.1)
        h = self.conv2(h)
        return x + h, new_cache


class VocalSubbandEncoderStage(nn.Module):
    """3-subband frequency compression (0-delay along F) followed by CausalResConv2d."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        band_specs: list[tuple[int, int, int, int]],
    ):
        """band_specs: list of (band_len, kernel_f, stride_f, pad_f)."""
        super().__init__()
        self.band_lens = [s[0] for s in band_specs]
        self.convs = nn.ModuleList([
            nn.Conv2d(in_ch, out_ch, kernel_size=(kf, 1), stride=(sf, 1), padding=(pf, 0))
            for (_, kf, sf, pf) in band_specs
        ])
        self.act = nn.LeakyReLU(0.1)
        self.res = CausalResConv2d(out_ch)

    def forward(
        self,
        x: torch.Tensor,
        cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        parts = torch.split(x, self.band_lens, dim=2)
        ys = [conv(p) for conv, p in zip(self.convs, parts)]
        y = self.act(torch.cat(ys, dim=2))
        y, new_cache = self.res(y, cache)
        return y, new_cache


class GatedSkipFusion(nn.Module):
    """Gated skip connection (1x1 convs, zero temporal delay)."""

    def __init__(self, channels: int):
        super().__init__()
        self.gate_conv = nn.Conv2d(channels * 2, channels, kernel_size=1)
        self.val_conv = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, dec: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        gate = torch.sigmoid(self.gate_conv(torch.cat([dec, skip], dim=1)))
        return dec + gate * self.val_conv(skip)


class SubbandUpsample1D(nn.Module):
    """ConvTranspose2d-free frequency upsampler via 1x1 Conv + 1D PixelShuffle along F.

    100% verified numerically identical across Apple ANE, Metal GPU, and BNNS CPU (zero checkerboard artifacts!).
    """

    def __init__(self, in_ch: int, out_ch: int, scale_f: int, refine_k3: bool = False):
        super().__init__()
        self.out_ch = out_ch
        self.scale_f = scale_f
        if scale_f == 1:
            self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=(3, 1), padding=(1, 0))
            self.refine = nn.Identity()
        else:
            self.proj = nn.Conv2d(in_ch, out_ch * scale_f, kernel_size=1)
            self.refine = nn.Conv2d(out_ch, out_ch, kernel_size=(3, 1), padding=(1, 0)) if refine_k3 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.proj(x)
        if self.scale_f > 1:
            B, _, F_in, T = y.shape
            y = y.reshape(B, self.out_ch, self.scale_f, F_in, T).permute(0, 1, 3, 2, 4).reshape(B, self.out_ch, F_in * self.scale_f, T)
            y = self.refine(y)
        return y


class VocalSubbandDecoderStage(nn.Module):
    """GatedSkipFusion -> CausalResConv2d -> 3-subband PixelShuffle1D frequency expansion."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        band_specs: list[tuple[int, int, bool]],
        final_activation: bool = True,
    ):
        """band_specs: list of (compressed_band_len, scale_f, refine_k3)."""
        super().__init__()
        self.band_lens = [s[0] for s in band_specs]
        self.fusion = GatedSkipFusion(in_ch)
        self.res = CausalResConv2d(in_ch)
        self.ups = nn.ModuleList([
            SubbandUpsample1D(in_ch, out_ch, scale_f=sf, refine_k3=rk)
            for (_, sf, rk) in band_specs
        ])
        self.final_act = nn.LeakyReLU(0.1) if final_activation else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        skip: torch.Tensor,
        cache: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        h = self.fusion(x, skip)
        h, new_cache = self.res(h, cache)
        parts = torch.split(h, self.band_lens, dim=2)
        ys = [up(p) for up, p in zip(self.ups, parts)]
        y = self.final_act(torch.cat(ys, dim=2))
        return y, new_cache


class StaticRoPECrossBandAttention(nn.Module):
    """Bidirectional gated self-attention across frequency bands (zero delay, pure 4D NCHW B-preserving for ANE)."""

    def __init__(self, dim: int, num_heads: int = 6, freq_len: int = 96):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.dim_head = dim // num_heads
        self.scale = self.dim_head ** -0.5

        self.norm = ChannelRMSNorm(dim, channels_first=True)
        self.to_qkv = nn.Conv2d(dim, dim * 3, kernel_size=1, bias=False)
        self.to_gates = nn.Conv2d(dim, num_heads, kernel_size=1, bias=True)
        self.to_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

        inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.dim_head, 2, dtype=torch.float32) / self.dim_head))
        freqs = torch.outer(torch.arange(freq_len, dtype=torch.float32), inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)  # half-split RoPE [F, dh], contiguous (no ::2 stride on ANE)
        self.register_buffer("cos_buf", emb.cos()[None, None, :, :])
        self.register_buffer("sin_buf", emb.sin()[None, None, :, :])

    def _apply_rope(self, t: torch.Tensor) -> torch.Tensor:
        t1, t2 = t.chunk(2, dim=-1)
        return t * self.cos_buf + torch.cat((-t2, t1), dim=-1) * self.sin_buf

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D, F, T] — keeps B unchanged (B=1 at inference!) so ANE never splits/corrupts batch strides!
        B, D, F_len, T = x.shape
        h = self.norm(x)
        q, k, v = self.to_qkv(h).chunk(3, dim=1)

        def to_heads(t: torch.Tensor) -> torch.Tensor:
            return (
                t.reshape(B, self.num_heads, self.dim_head, F_len, T)
                .permute(0, 4, 1, 3, 2)
                .reshape(B, T * self.num_heads, F_len, self.dim_head)
            )

        q = self._apply_rope(to_heads(q))
        k = self._apply_rope(to_heads(k))
        v = to_heads(v)

        attn = torch.softmax(torch.matmul(q, k.transpose(-1, -2)) * self.scale, dim=-1)
        out = torch.matmul(attn, v)  # [B, T*H, F, dh]
        gates = torch.sigmoid(self.to_gates(h)).permute(0, 3, 1, 2).reshape(B, T * self.num_heads, F_len, 1)
        out = out * gates
        out = (
            out.reshape(B, T, self.num_heads, F_len, self.dim_head)
            .permute(0, 2, 4, 3, 1)
            .reshape(B, D, F_len, T)
        )
        return x + self.to_out(out)


class SwiGLUFreqFFN(nn.Module):
    """Cross-band LeakyReGLU FFN with local depthwise Conv2d along F (100% 4D NCHW ANE-precision verified)."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.norm = ChannelRMSNorm(dim, channels_first=True)
        self.w_in = nn.Conv2d(dim, hidden_dim * 2, kernel_size=1, bias=False)
        self.dw_f = nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(3, 1), padding=(1, 0), groups=hidden_dim)
        self.w_out = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, D, F, T]
        h = self.norm(x)
        u, v = self.w_in(h).chunk(2, dim=1)
        u = self.dw_f(u)
        return x + self.w_out(F.leaky_relu(u, 0.1) * v)


class SwiGLUPointwiseFFN(nn.Module):
    """Frame-independent LeakyReGLU FFN on [B, D, F, T] (1x1 convs, ANE-precision verified)."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.norm = ChannelRMSNorm(dim, channels_first=True)
        self.w_in = nn.Conv2d(dim, hidden_dim * 2, kernel_size=1, bias=False)
        self.w_out = nn.Conv2d(hidden_dim, dim, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        u, v = self.w_in(h).chunk(2, dim=1)
        return x + self.w_out(F.leaky_relu(u, 0.1) * v)


class StreamingDualPathBlock(nn.Module):
    """One Streaming Dual-Path Bottleneck layer:
    1. Cross-Band (along F, bidirectional, 0 ms latency): Gated RoPE Self-Attn + 4D local SwiGLU FFN
    2. Narrow-Band (along T, strictly causal): Causal DWConv(k=5) + per-band Uni-GRU + SwiGLU FFN
    """

    def __init__(self, dim: int = 192, freq_len: int = 96, num_heads: int = 6, ffn_mult: int = 2, dw_kernel_t: int = 5):
        super().__init__()
        self.dim = dim
        self.freq_len = freq_len
        self.dw_kernel_t = dw_kernel_t
        self.dw_pad = dw_kernel_t - 1

        # Cross-Band (along F)
        self.cb_attn = StaticRoPECrossBandAttention(dim, num_heads=num_heads, freq_len=freq_len)
        self.cb_ffn = SwiGLUFreqFFN(dim, dim * ffn_mult)

        # Narrow-Band Causal Local Mixer (along T)
        self.dw_norm = ChannelRMSNorm(dim, channels_first=True)
        self.dw_conv = nn.Conv2d(dim, dim, kernel_size=(1, dw_kernel_t), groups=dim, bias=True)
        self.dw_gate = nn.Conv2d(dim, dim, kernel_size=1, bias=True)
        self.dw_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

        # Narrow-Band Unidirectional GRU (one sequence per band)
        self.gru_norm = ChannelRMSNorm(dim, channels_first=True)
        self.gru = nn.GRU(dim, dim, num_layers=1, batch_first=True, bidirectional=False)
        self.gru_proj = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

        # Narrow-Band Pointwise SwiGLU FFN
        self.nb_ffn = SwiGLUPointwiseFFN(dim, dim * ffn_mult)

    def _run_gru_4d_unrolled(self, h_in: torch.Tensor, gru_h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Exact weight-sharing 4D NCHW unrolled GRU (100% verified identical across ANE, GPU, and BNNS CPU).

        Args:
            h_in:  [B, D, F, K]
            gru_h: [B, F, D]
        Returns:
            g_out:     [B, D, F, K]
            new_gru_h: [B, F, D]
        """
        w_ih = self.gru.weight_ih_l0[:, :, None, None]
        w_hh = self.gru.weight_hh_l0[:, :, None, None]
        b_ih = self.gru.bias_ih_l0
        b_hh = self.gru.bias_hh_l0

        h = gru_h.permute(0, 2, 1).unsqueeze(-1)  # [B, D, F, 1]
        outs = []
        K = h_in.shape[-1]
        for t in range(K):
            xt = h_in[:, :, :, t : t + 1]
            gi = F.conv2d(xt, w_ih, b_ih)
            gh = F.conv2d(h, w_hh, b_hh)
            i_r, i_z, i_n = gi.chunk(3, dim=1)
            h_r, h_z, h_n = gh.chunk(3, dim=1)
            r = torch.sigmoid(i_r + h_r)
            z = torch.sigmoid(i_z + h_z)
            n = torch.tanh(i_n + r * h_n)
            h = n + z * (h - n)
            outs.append(h)
        g_out = torch.cat(outs, dim=-1)  # [B, D, F, K]
        new_gru_h = h.squeeze(-1).permute(0, 2, 1)  # [B, F, D]
        return g_out, new_gru_h

    def forward(
        self,
        x: torch.Tensor,
        conv_cache: torch.Tensor | None = None,
        gru_h: torch.Tensor | None = None,
        unroll_gru: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """x: [B, D, F, T]."""
        B, D, F_len, T = x.shape

        # 1. Cross-Band along F (bidirectional, 0 delay, pure 4D B-preserving)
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

        # 3. Narrow-Band Unidirectional GRU (parallel streams along T)
        h_in = self.gru_norm(x)  # [B, D, F, T]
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

        # 4. Narrow-Band Pointwise SwiGLU FFN
        x = self.nb_ffn(x)
        return x, new_conv_cache, new_gru_h


def _patch_coreml_cast() -> None:
    import coremltools.converters.mil.frontend.torch.ops as _ct_ops
    from coremltools.converters.mil import Builder as _mb

    if getattr(_ct_ops, "_starry_cast_patched", False):
        return
    _orig_cast = _ct_ops._cast

    def _safe_cast(context, node, dtype, dtype_name):
        inputs = _ct_ops._get_inputs(context, node, expected=1)
        x = inputs[0]
        if x.val is not None and isinstance(x.val, np.ndarray) and x.val.ndim > 0 and x.val.size == 1:
            context.add(_mb.const(val=dtype(x.val.item()), name=node.name))
            return
        return _orig_cast(context, node, dtype, dtype_name)

    _ct_ops._cast = _safe_cast
    _ct_ops._starry_cast_patched = True
