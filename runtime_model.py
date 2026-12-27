"""自包含 PyTorch 图执行模型（仅依赖 torch）。支持 MiniMind V4/V5 键名兼容与权重继承。"""
from __future__ import annotations

import copy
import gc
import math
import os
import re
from pathlib import Path
from collections import deque

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        return (self.weight * (x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps)).type_as(x))


def precompute_freqs_cis(dim: int, end: int = 32768, rope_base: float = 1e6):
    freqs = 1.0 / (rope_base ** (torch.arange(0, dim, 2)[: (dim // 2)].float() / dim))
    t = torch.arange(end, device=freqs.device)
    freqs = torch.outer(t, freqs).float()
    freqs_cos = torch.cat([torch.cos(freqs), torch.cos(freqs)], dim=-1)
    freqs_sin = torch.cat([torch.sin(freqs), torch.sin(freqs)], dim=-1)
    return freqs_cos, freqs_sin


def apply_rotary_pos_emb(q, k, cos, sin):
    # q, k: [B, H, L, hd]; cos, sin: [L, hd] -> [1, 1, L, hd]
    def rotate_half(x):
        return torch.cat((-x[..., x.shape[-1] // 2:], x[..., : x.shape[-1] // 2]), dim=-1)
    c = cos[None, None, :, :].to(q.dtype)
    s = sin[None, None, :, :].to(q.dtype)
    return (q * c + rotate_half(q) * s).to(q.dtype), (k * c + rotate_half(k) * s).to(q.dtype)


def repeat_kv(x, n_rep: int):
    if n_rep == 1:
        return x
    b, h, s, d = x.shape
    return x[:, :, None, :, :].expand(b, h, n_rep, s, d).reshape(b, h * n_rep, s, d)


class Attention(nn.Module):
    def __init__(self, hidden_size, num_heads, num_kv_heads, head_dim, use_qk_norm=True, rms_eps=1e-6, dropout=0.0, mask_mode='causal', window_size=128):
        super().__init__()
        self.mask_mode = mask_mode
        self.window_size = int(window_size or 128)
        self.n_local_heads = num_heads
        self.n_local_kv_heads = num_kv_heads
        self.n_rep = num_heads // num_kv_heads
        self.head_dim = head_dim
        self.dropout = dropout
        self.q_proj = nn.Linear(hidden_size, num_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, num_kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(num_heads * head_dim, hidden_size, bias=False)
        if use_qk_norm:
            self.q_norm = RMSNorm(head_dim, eps=rms_eps)
            self.k_norm = RMSNorm(head_dim, eps=rms_eps)
        else:
            self.q_norm = None
            self.k_norm = None

    def forward(self, x, position_embeddings=None, attention_mask=None, rope_mode="rope"):
        bsz, seq_len, _ = x.shape
        xq = self.q_proj(x).view(bsz, seq_len, self.n_local_heads, self.head_dim).transpose(1, 2)
        xk = self.k_proj(x).view(bsz, seq_len, self.n_local_kv_heads, self.head_dim).transpose(1, 2)
        xv = self.v_proj(x).view(bsz, seq_len, self.n_local_kv_heads, self.head_dim).transpose(1, 2)
        if self.q_norm is not None:
            # RMSNorm 在最后一维
            xq = self.q_norm(xq)
            xk = self.k_norm(xk)
        if rope_mode != "nope" and position_embeddings is not None:
            cos, sin = position_embeddings
            xq, xk = apply_rotary_pos_emb(xq, xk, cos, sin)
        xk = repeat_kv(xk, self.n_rep)
        xv = repeat_kv(xv, self.n_rep)
        dp = self.dropout if self.training else 0.0
        is_causal_flag = (getattr(self, "mask_mode", "causal") != "bidirectional")
        if self.mask_mode == "sliding":
            w = max(1, int(self.window_size))
            idx = torch.arange(seq_len, device=x.device)
            keep = ((idx[None, :] <= idx[:, None]) & (idx[None, :] > idx[:, None] - w))[None, None, :, :]
            if attention_mask is not None:
                keep = keep & attention_mask[:, None, None, :].bool()
            out = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=keep, dropout_p=dp)
        elif attention_mask is None or bool(torch.all(attention_mask == 1)):
            out = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=dp, is_causal=is_causal_flag)
        else:
            if is_causal_flag:
                base_m = torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device).tril()
                keep = attention_mask[:, None, None, :].bool() & base_m[None, None, :, :]
            else:
                keep = attention_mask[:, None, None, :].bool().expand(bsz, 1, seq_len, seq_len)
            out = F.scaled_dot_product_attention(xq, xk, xv, attn_mask=keep, dropout_p=dp)
        out = out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(out)


class FeedForward(nn.Module):
    def __init__(self, hidden_size, intermediate_size, swiglu_clamp=True, gate_max=10.0, linear_max=10.0):
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.clamp = swiglu_clamp
        self.gate_max = gate_max
        self.linear_min = -linear_max
        self.linear_max = linear_max

    def forward(self, x):
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if self.clamp:
            gate = torch.clamp(gate, max=self.gate_max)
            up = torch.clamp(up, min=self.linear_min, max=self.linear_max)
        return self.down_proj(F.silu(gate) * up)


class MoEFeedForward(nn.Module):
    def __init__(self, hidden_size, num_experts, top_k, moe_inter, n_shared, shared_inter,
                 swiglu_clamp=True, norm_topk_prob=True, router_aux_loss_coef=5e-4, seq_balance_coef=1e-4):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.n_shared = n_shared
        self.norm_topk_prob = norm_topk_prob
        self.router_aux_loss_coef = router_aux_loss_coef
        self.seq_balance_coef = seq_balance_coef
        self.gate = nn.Linear(hidden_size, num_experts, bias=False)
        self.experts = nn.ModuleList([
            FeedForward(hidden_size, moe_inter, swiglu_clamp) for _ in range(num_experts)
        ])
        if n_shared > 0:
            self.shared_experts = nn.ModuleList([
                FeedForward(hidden_size, shared_inter, swiglu_clamp) for _ in range(n_shared)
            ])
        else:
            self.shared_experts = None
        self.aux_loss = None
        self.seq_balance_loss = None

    def forward(self, x):
        bsz, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        gate_logits = self.gate(x_flat)
        scores = F.softmax(torch.sqrt(F.softplus(gate_logits)), dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        if self.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (topk_idx == i)
            if mask.any():
                token_idx = mask.any(dim=-1).nonzero().flatten()
                weight = topk_weight[mask].view(-1, 1)
                y.index_add_(0, token_idx, (expert(x_flat[token_idx]) * weight).to(y.dtype))
        if self.shared_experts is not None:
            for shared_expert in self.shared_experts:
                y = y + shared_expert(x_flat)
        if self.training and self.router_aux_loss_coef > 0:
            load = F.one_hot(topk_idx, self.num_experts).float().mean(0)
            self.aux_loss = (load * scores.mean(0)).sum() * self.num_experts * self.router_aux_loss_coef
        else:
            self.aux_loss = scores.new_zeros(())
        if self.training and self.seq_balance_coef > 0:
            per_seq_load = F.one_hot(topk_idx, self.num_experts).float()
            seq_std = per_seq_load.std(dim=1).mean()
            self.seq_balance_loss = seq_std * self.seq_balance_coef * self.num_experts
        else:
            self.seq_balance_loss = scores.new_zeros(())
        return y.view(bsz, seq_len, hidden_dim)


class HashRoutedFFN(nn.Module):
    def __init__(self, hidden_size, num_experts, moe_inter, n_shared, shared_inter, swiglu_clamp=True):
        super().__init__()
        self.num_experts = num_experts
        self.n_shared = n_shared
        self.experts = nn.ModuleList([
            FeedForward(hidden_size, moe_inter, swiglu_clamp) for _ in range(num_experts)
        ])
        if n_shared > 0:
            self.shared_experts = nn.ModuleList([
                FeedForward(hidden_size, shared_inter, swiglu_clamp) for _ in range(n_shared)
            ])
        else:
            self.shared_experts = None
        self.aux_loss = None
        self.seq_balance_loss = None

    def forward(self, x, token_ids=None):
        bsz, seq_len, hidden_dim = x.shape
        x_flat = x.view(-1, hidden_dim)
        if token_ids is not None:
            expert_idx = (token_ids.view(-1) % self.num_experts).long()
        else:
            expert_idx = (x_flat.float().sum(dim=-1).abs().long() % self.num_experts)
        y = torch.zeros_like(x_flat)
        for i, expert in enumerate(self.experts):
            mask = (expert_idx == i)
            if mask.any():
                token_idx = mask.nonzero().flatten()
                y.index_add_(0, token_idx, expert(x_flat[token_idx]).to(y.dtype))
        if self.shared_experts is not None:
            for shared_expert in self.shared_experts:
                y = y + shared_expert(x_flat)
        self.aux_loss = y.new_zeros(())
        self.seq_balance_loss = y.new_zeros(())
        return y.view(bsz, seq_len, hidden_dim)



class Conv1dSeq(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, stride=1, dilation=1, bias=True, activation="silu"):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation
        self.activation = activation or "none"
        self.conv = nn.Conv1d(in_ch, out_ch, kernel_size=kernel_size, stride=stride, dilation=dilation, bias=bias, padding=0)

    def forward(self, x):
        # x: [B, L, C] -> [B, C, L]
        t = x.transpose(1, 2)
        total_pad = self.dilation * (self.kernel_size - 1)
        lp = (total_pad + 1) // 2
        rp = total_pad - lp
        if total_pad > 0:
            t = F.pad(t, (lp, rp))
        y = self.conv(t).transpose(1, 2)
        if self.activation == "silu":
            y = F.silu(y)
        elif self.activation == "gelu":
            y = F.gelu(y)
        elif self.activation == "relu":
            y = F.relu(y)
        elif self.activation == "tanh":
            y = torch.tanh(y)
        return y




class DeltaLinearBlock(nn.Module):
    """Gated DeltaNet 风格的门控 Delta 线性循环层（纯 PyTorch 序列递推参考实现）。"""

    def __init__(self, d, num_heads=4, head_dim=None, residual=True):
        super().__init__()
        self.d = int(d)
        self.h = max(1, int(num_heads or 4))
        self.hd = int(head_dim or max(1, self.d // self.h))
        self.residual = bool(residual)
        inner = self.h * self.hd
        self.norm = RMSNorm(self.d, eps=1e-6)
        self.q_proj = nn.Linear(self.d, inner, bias=False)
        self.k_proj = nn.Linear(self.d, inner, bias=False)
        self.v_proj = nn.Linear(self.d, inner, bias=False)
        self.beta_proj = nn.Linear(self.d, self.h, bias=False)
        self.decay_proj = nn.Linear(self.d, self.h, bias=False)
        self.gate_proj = nn.Linear(self.d, inner, bias=False)
        self.o_proj = nn.Linear(inner, self.d, bias=False)

    def forward(self, x):
        b, l, _ = x.shape
        h_in = self.norm(x)
        q = self.q_proj(h_in).view(b, l, self.h, self.hd).transpose(1, 2).float()
        k = F.normalize(self.k_proj(h_in).view(b, l, self.h, self.hd).transpose(1, 2).float(), dim=-1)
        v = self.v_proj(h_in).view(b, l, self.h, self.hd).transpose(1, 2).float()
        beta = torch.sigmoid(self.beta_proj(h_in)).view(b, l, self.h).transpose(1, 2).float()
        decay = torch.exp(-F.softplus(self.decay_proj(h_in))).view(b, l, self.h).transpose(1, 2).float()

        S = torch.zeros((b, self.h, self.hd, self.hd), device=x.device, dtype=torch.float32)
        outs = []
        for t in range(l):
            g_t = decay[:, :, t].view(b, self.h, 1, 1)
            S = g_t * S
            k_t = k[:, :, t, :]
            v_t = v[:, :, t, :]
            v_pred = torch.einsum("bhk,bhkv->bhv", k_t, S)
            err = v_t - v_pred
            S = S + beta[:, :, t].view(b, self.h, 1, 1) * k_t.unsqueeze(-1) * err.unsqueeze(-2)
            o_t = torch.einsum("bhk,bhkv->bhv", q[:, :, t, :], S)
            outs.append(o_t)
        o = torch.stack(outs, dim=2).transpose(1, 2).reshape(b, l, self.h * self.hd)
        y = self.o_proj(o.to(dtype=x.dtype) * torch.sigmoid(self.gate_proj(h_in)))
        return (x + y) if self.residual else y


class MatrixBlock(nn.Module):
    def __init__(self, d_in, d_mid, d_out, mode="mlp", act="silu", residual=True, pre_norm=True, dropout=0.0, eps=1e-6):
        super().__init__()
        self.mode = mode
        self.act = act
        self.residual = bool(residual)
        self.dropout = float(dropout or 0.0)
        self.norm = RMSNorm(d_in, eps=eps) if pre_norm else None
        if mode == "gated":
            self.gate_proj = nn.Linear(d_in, d_mid, bias=False)
            self.up_proj = nn.Linear(d_in, d_mid, bias=False)
            self.down_proj = nn.Linear(d_mid, d_out, bias=False)
        else:
            self.proj_in = nn.Linear(d_in, d_mid, bias=False)
            self.proj_out = nn.Linear(d_mid, d_out, bias=False)
        self.skip_proj = nn.Linear(d_in, d_out, bias=False) if (self.residual and d_in != d_out) else None

    def _act(self, x):
        if self.act == "gelu":
            return F.gelu(x)
        if self.act == "relu":
            return F.relu(x)
        if self.act == "tanh":
            return torch.tanh(x)
        return F.silu(x)

    def forward(self, x):
        h = self.norm(x) if self.norm is not None else x
        if self.mode == "gated":
            y = self.down_proj(self._act(self.gate_proj(h)) * self.up_proj(h))
        else:
            y = self.proj_out(self._act(self.proj_in(h)))
        if self.dropout > 0:
            y = F.dropout(y, self.dropout, self.training)
        if self.residual:
            sk = self.skip_proj(x) if self.skip_proj is not None else x
            return sk + y
        return y


class TimestepEmbed(nn.Module):
    def __init__(self, out_dim, mlp_hidden=None, use_loop_step=False, max_period=10000.0):
        super().__init__()
        self.freq_dim = 128
        self.max_period = float(max_period)
        self.out_dim = out_dim
        self.use_loop_step = bool(use_loop_step)
        h = int(mlp_hidden or out_dim)
        self.proj1 = nn.Linear(self.freq_dim, h, bias=True)
        self.proj2 = nn.Linear(h, out_dim, bias=True)

    def forward(self, timesteps=None, batch_size=1, device=None, step_idx=0):
        dev = device or next(self.parameters()).device
        if self.use_loop_step:
            t = torch.full((batch_size,), float(step_idx), device=dev, dtype=torch.float32)
        elif timesteps is not None:
            t = torch.as_tensor(timesteps, dtype=torch.float32, device=dev).flatten()
            if t.numel() == 1:
                t = t.repeat(batch_size)
            if t.numel() != batch_size:
                t = t[:batch_size]
        else:
            t = torch.zeros((batch_size,), device=dev, dtype=torch.float32)
        idx = torch.arange(0, self.freq_dim, 2, device=dev, dtype=torch.float32)
        freqs = torch.exp(-math.log(self.max_period) * idx / self.freq_dim)
        args = t[:, None] * freqs[None, :]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)  # [B, 128]
        y = self.proj2(F.silu(self.proj1(emb)))
        return y.unsqueeze(1)  # [B, 1, out_dim]


class LoopBlock(nn.Module):
    def __init__(self, inner_graph, hidden_dim, loop_count=4, share_weights=True, add_step_embed=True, globals_ref=None):
        super().__init__()
        import copy as _copy
        self.T = max(1, min(int(loop_count), 128))
        self.share = bool(share_weights)
        self.add_step = bool(add_step_embed)
        self.hidden_dim = int(hidden_dim)
        ig = _copy.deepcopy(inner_graph)
        ig.setdefault("globals", {})
        if globals_ref:
            base_g = dict(globals_ref)
            base_g.update(ig["globals"])
            base_g["hidden_size"] = self.hidden_dim
            ig["globals"] = base_g
        for n in ig["nodes"]:
            if n["type"] == "loop_in":
                n.setdefault("params", {})["dim"] = self.hidden_dim
        self.inner_graph = ig
        if self.share:
            self.body = GraphModel(ig, nested=True)
            self.bodies = None
        else:
            self.body = None
            self.bodies = nn.ModuleList([GraphModel(ig, nested=True) for _ in range(self.T)])
        self.step_scale = nn.Parameter(torch.ones(1)) if self.add_step else None
        if self.add_step:
            # 非持久正弦表 (T, D)
            d = self.hidden_dim
            pe = torch.zeros(self.T, d)
            pos = torch.arange(0, self.T, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, d, 2, dtype=torch.float32) * (-math.log(10000.0) / d))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div[: pe[:, 1::2].shape[1]])
            self.register_buffer("step_pe", pe, persistent=False)
        else:
            self.step_pe = None

    def forward(self, x, step_idx_offset=0, pixel_values=None, audio_mel=None, timesteps=None):
        for i in range(self.T):
            t_idx = step_idx_offset + i
            if self.add_step and self.step_scale is not None:
                pe_t = self.step_pe[i].view(1, 1, -1).to(device=x.device, dtype=x.dtype)
                x = x + self.step_scale.to(x.dtype) * pe_t
            net = self.body if self.share else self.bodies[i]
            out = net(input_hidden=x, step_idx=t_idx, pixel_values=pixel_values, audio_mel=audio_mel, timesteps=timesteps)
            nx = out.get("loop_out")
            if nx is None:
                raise RuntimeError("循环块内部缺少 loop_out 输出")
            x = nx
        return x


class NNTCellMLP(nn.Module):
    """无偏置 GELU 两层 MLP（命名对齐 V5 的 up_proj/down_proj 以便形状匹配时继承）。"""
    def __init__(self, d, inter):
        super().__init__()
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x):
        return self.down_proj(F.gelu(self.up_proj(x), approximate="tanh"))


class NNTCellBlock(nn.Module):
    """NNT 单元内的 pre-norm 无偏置 Transformer 块（RMSNorm + 因果 RoPE 自注意力 + GELU MLP）。"""
    def __init__(self, d, num_heads, head_dim, inter, rms_eps=1e-6, dropout=0.0):
        super().__init__()
        self.input_layernorm = RMSNorm(d, eps=rms_eps)
        self.self_attn = Attention(d, num_heads, num_heads, head_dim, use_qk_norm=False,
                                   rms_eps=rms_eps, dropout=dropout, mask_mode="causal", window_size=128)
        self.post_attention_layernorm = RMSNorm(d, eps=rms_eps)
        self.mlp = NNTCellMLP(d, inter)

    def forward(self, x, position_embeddings=None, attention_mask=None):
        h = x + self.self_attn(self.input_layernorm(x), position_embeddings, attention_mask, "rope")
        return h + self.mlp(self.post_attention_layernorm(h))


class NNTBlock(nn.Module):
    """Hamdi & Sasano《Neural Network of Transformers》同步递推网格（公式 1-2）。"""

    def __init__(self, d_in, params, globals_ref=None):
        super().__init__()
        from graph_schema import nnt_block_dims, nnt_channel_pairs
        g = globals_ref or {}
        nd = nnt_block_dims(params, d_in, g)
        self.d = nd["d"]
        self.rows = nd["rows"]
        self.cols = nd["cols"]
        self.N = nd["N"]
        self.passes = nd["passes"]
        self.share = nd["share"]
        self.channel_mode = nd["channel_mode"]
        self.rank = nd["rank"]
        self.rms_eps = float(g.get("rms_norm_eps", 1e-6) or 1e-6)
        drop = float(g.get("dropout", 0.0) or 0.0)
        n_blk = 1 if self.share else self.N
        self.cell_blocks = nn.ModuleList([
            NNTCellBlock(self.d, nd["h"], nd["hd"], nd["inter"], rms_eps=self.rms_eps, dropout=drop)
            for _ in range(n_blk)
        ])
        self.in_proj = nn.Linear(nd["d_in"], self.d, bias=False) if nd["d_in"] != self.d else None
        self.self_w = nn.Parameter(torch.ones(self.N))
        self.below_w = nn.Parameter(torch.ones(max(0, self.N - self.cols)))

        bot = torch.zeros(self.N, dtype=torch.bool)
        bot[:self.cols] = True
        self.register_buffer("bot_mask", bot.view(self.N, 1, 1, 1), persistent=False)

        if self.channel_mode == "subspace":
            sc_pairs, rk_pairs = nnt_channel_pairs(self.rows, self.cols)
            self.K_sc = len(sc_pairs)
            self.K_rk = len(rk_pairs)
            self.register_buffer("sc_flat_idx", torch.tensor([s * self.N + r for (s, r) in sc_pairs], dtype=torch.long), persistent=False)
            self.register_buffer("rk_s_idx", torch.tensor([s for (s, r) in rk_pairs], dtype=torch.long), persistent=False)
            self.register_buffer("rk_r_idx", torch.tensor([r for (s, r) in rk_pairs], dtype=torch.long), persistent=False)
            self.other_copy = nn.Parameter(torch.zeros(self.K_sc))
            self.rk_V = nn.Parameter(torch.randn(self.K_rk, self.d, self.rank) * 0.02)
            self.rk_U = nn.Parameter(torch.zeros(self.K_rk, self.rank, self.d))
            self.ch_q = None
        elif self.channel_mode == "attention":
            self.other_copy = None
            self.rk_V = None
            self.rk_U = None
            self.ch_q = nn.Linear(self.d, self.d, bias=False)
            self.ch_k = nn.Linear(self.d, self.d, bias=False)
            self.ch_v = nn.Linear(self.d, self.d, bias=False)
            self.ch_o = nn.Linear(self.d, self.d, bias=False)
        else:
            self.other_copy = None
            self.rk_V = None
            self.rk_U = None
            self.ch_q = None
        self.out_norm = RMSNorm(self.d, eps=self.rms_eps)

    def _unit_rms(self, h):
        normed = h * torch.rsqrt(h.float().pow(2).mean(-1, keepdim=True) + self.rms_eps).type_as(h)
        nz = h.abs().sum(-1, keepdim=True) > 0
        return torch.where(nz, normed, h)

    def _channel(self, H):
        N, B, L, d = H.shape
        if self.channel_mode == "subspace":
            m = torch.zeros_like(H)
            if self.K_sc > 0:
                M_mat = torch.zeros(self.N * self.N, dtype=H.dtype, device=H.device).index_copy(
                    0, self.sc_flat_idx, self.other_copy.to(H.dtype)
                ).view(self.N, self.N)
                m = torch.matmul(M_mat, H.reshape(self.N, B * L * d)).reshape(N, B, L, d)
            if self.K_rk > 0:
                hs = H[self.rk_s_idx]
                proj = torch.einsum("kbld,kdr->kblr", hs, self.rk_V.to(H.dtype))
                vals = torch.einsum("kblr,krd->kbld", proj, self.rk_U.to(H.dtype))
                m = m.index_add(0, self.rk_r_idx, vals)
            return m
        if self.channel_mode == "attention":
            Ht = H.permute(1, 2, 0, 3).reshape(B * L, self.N, d)
            q = self.ch_q(Ht).unsqueeze(1)
            k = self.ch_k(Ht).unsqueeze(1)
            v = self.ch_v(Ht).unsqueeze(1)
            att = F.scaled_dot_product_attention(q, k, v).squeeze(1)
            out = self.ch_o(att)
            return out.view(B, L, self.N, d).permute(2, 0, 1, 3).contiguous()
        return torch.zeros_like(H)

    def forward(self, x, position_embeddings=None, attention_mask=None):
        B, L, _ = x.shape
        x_emb = self.in_proj(x) if self.in_proj is not None else x
        H = x.new_zeros((self.N, B, L, self.d))
        in_term = self.bot_mask.to(dtype=x.dtype) * x_emb.unsqueeze(0)
        for _ in range(self.passes):
            below_term = torch.cat([
                H.new_zeros((self.cols, B, L, self.d)),
                self.below_w.view(-1, 1, 1, 1) * H[:self.N - self.cols],
            ], dim=0) if (self.N - self.cols) > 0 else torch.zeros_like(H)
            m = self._channel(H)
            u = self.self_w.view(self.N, 1, 1, 1) * H + below_term + in_term + m
            if self.share:
                out = self.cell_blocks[0](u.reshape(self.N * B, L, self.d), position_embeddings, attention_mask).view(self.N, B, L, self.d)
            else:
                out = torch.stack([
                    self.cell_blocks[j](u[j], position_embeddings, attention_mask) for j in range(self.N)
                ], dim=0)
            H = self._unit_rms(out)
        top_mean = H[-self.cols:].mean(dim=0)
        return self.out_norm(top_mean)


class CrossAttnAdapter(nn.Module):
    def __init__(self, hidden_size, context_dim, num_heads=8, gate_init=0.0, rms_eps=1e-6):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.norm_q = RMSNorm(hidden_size, eps=rms_eps)
        self.norm_kv = RMSNorm(context_dim, eps=rms_eps)
        self.q_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.k_proj = nn.Linear(context_dim, hidden_size, bias=False)
        self.v_proj = nn.Linear(context_dim, hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.gate = nn.Parameter(torch.tensor(float(gate_init)))

    def forward(self, x, context):
        if context is None:
            return x
        bsz, seq_len, _ = x.shape
        ctx_len = context.shape[1]
        q = self.q_proj(self.norm_q(x)).view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        c = self.norm_kv(context)
        k = self.k_proj(c).view(bsz, ctx_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(c).view(bsz, ctx_len, self.num_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = self.o_proj(out.transpose(1, 2).contiguous().view(bsz, seq_len, -1))
        return x + torch.tanh(self.gate) * out


class TransformerBlock(nn.Module):
    def __init__(self, layer_cfg):
        super().__init__()
        d = layer_cfg["hidden_size"]
        self.layer_id = layer_cfg.get("exec_index", 0)
        self.ffn_type = layer_cfg["ffn_type"]
        self.block_style = layer_cfg.get("block_style", "serial")
        self.norm_pos = layer_cfg.get("norm_pos", "pre")
        self.rope_mode = layer_cfg.get("rope_mode", "rope")
        self.self_attn = Attention(
            d, layer_cfg["num_attention_heads"], layer_cfg["num_key_value_heads"],
            layer_cfg["head_dim"], layer_cfg.get("use_qk_norm", True),
            layer_cfg.get("rms_norm_eps", 1e-6), layer_cfg.get("dropout", 0.0),
            layer_cfg.get("mask_mode", "causal"), layer_cfg.get("window_size", 128),
        )
        self.input_layernorm = RMSNorm(d, eps=layer_cfg.get("rms_norm_eps", 1e-6))
        self.post_attention_layernorm = RMSNorm(d, eps=layer_cfg.get("rms_norm_eps", 1e-6)) if self.ffn_type != "none" else None
        clamp = layer_cfg.get("swiglu_clamp", True)
        if self.ffn_type == "none":
            self.mlp = None
        elif self.ffn_type == "dense":
            self.mlp = FeedForward(d, layer_cfg["intermediate_size"], clamp)
        elif self.ffn_type == "hash_moe":
            self.mlp = HashRoutedFFN(d, layer_cfg["num_experts"], layer_cfg["moe_intermediate_size"],
                                     layer_cfg["n_shared_experts"], layer_cfg["shared_expert_intermediate_size"], clamp)
        else:
            self.mlp = MoEFeedForward(
                d, layer_cfg["num_experts"], layer_cfg["num_experts_per_tok"], layer_cfg["moe_intermediate_size"],
                layer_cfg["n_shared_experts"], layer_cfg["shared_expert_intermediate_size"], clamp,
            )
        if layer_cfg.get("ctx_dim") is not None:
            self.cross_attn = CrossAttnAdapter(d, layer_cfg["ctx_dim"], layer_cfg.get("ctx_heads", 8),
                                              layer_cfg.get("ctx_gate_init", 0.0), layer_cfg.get("rms_norm_eps", 1e-6))
        else:
            self.cross_attn = None

    def _mlp(self, h, token_ids):
        if isinstance(self.mlp, HashRoutedFFN):
            return self.mlp(h, token_ids=token_ids)
        return self.mlp(h)

    def forward(self, x, position_embeddings, attention_mask=None, token_ids=None, ctx=None):
        if self.ffn_type == "none":
            x = x + self.self_attn(self.input_layernorm(x), position_embeddings, attention_mask, self.rope_mode)
            if self.cross_attn is not None and ctx is not None:
                x = self.cross_attn(x, ctx)
            return x

        if self.block_style == "parallel":
            # PaLM 式并行：Attn 与 FFN 并联汇入残差
            a_out = self.self_attn(self.input_layernorm(x), position_embeddings, attention_mask, self.rope_mode)
            m_out = self._mlp(self.post_attention_layernorm(x), token_ids)
            x = x + a_out + m_out
            if self.cross_attn is not None and ctx is not None:
                x = self.cross_attn(x, ctx)
            return x

        if self.norm_pos == "post":
            x = self.input_layernorm(x + self.self_attn(x, position_embeddings, attention_mask, self.rope_mode))
            if self.cross_attn is not None and ctx is not None:
                x = self.cross_attn(x, ctx)
            x = self.post_attention_layernorm(x + self._mlp(x, token_ids))
            return x

        # 默认 Pre-Norm 串行
        x = x + self.self_attn(self.input_layernorm(x), position_embeddings, attention_mask, self.rope_mode)
        if self.cross_attn is not None and ctx is not None:
            x = self.cross_attn(x, ctx)
        x = x + self._mlp(self.post_attention_layernorm(x), token_ids)
        return x


class EncoderBlock(nn.Module):
    def __init__(self, dim, num_heads, mlp_ratio=4.0):
        super().__init__()
        mlp_dim = int(dim * mlp_ratio)
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)
        self.norm2 = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, mlp_dim, bias=True)
        self.fc2 = nn.Linear(mlp_dim, dim, bias=True)
        self.num_heads = num_heads

    def forward(self, x):
        b, s, e = x.shape
        qkv = self.qkv(self.norm1(x)).view(b, s, 3, self.num_heads, e // self.num_heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        o = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        x = x + self.proj(o.transpose(1, 2).contiguous().view(b, s, e))
        x = x + self.fc2(F.gelu(self.fc1(self.norm2(x))))
        return x


class VisionTower(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        e = cfg["embed_dim"]
        p = cfg["patch_size"]
        self.patch_size = p
        self.embed_dim = e
        self.include_cls = cfg.get("include_cls", False)
        npatch = max(1, (cfg["img_size"] // p) ** 2)
        npos = npatch + (1 if self.include_cls else 0)
        self.patch_embed = nn.Conv2d(3, e, kernel_size=p, stride=p)
        self.pos_embed = nn.Parameter(torch.randn(1, npos, e) * 0.02)
        if self.include_cls:
            self.cls_token = nn.Parameter(torch.zeros(1, 1, e))
        else:
            self.cls_token = None
        self.blocks = nn.ModuleList([EncoderBlock(e, cfg["num_heads"], 4.0) for _ in range(cfg["depth"])])
        self.norm = nn.LayerNorm(e)
        self.projector = nn.Sequential(
            nn.Linear(e, cfg["proj_hidden"]), nn.GELU(), nn.Linear(cfg["proj_hidden"], cfg["projector_out"])
        )

    def forward(self, pixel_values):
        x = self.patch_embed(pixel_values).flatten(2).transpose(1, 2)  # [B, N, E]
        if self.include_cls:
            cls = self.cls_token.expand(x.shape[0], -1, -1).to(x.dtype)
            x = torch.cat([cls, x], dim=1)
        if x.shape[1] != self.pos_embed.shape[1]:
            cls_part = self.pos_embed[:, :1] if self.include_cls else None
            patch_part = self.pos_embed[:, 1:] if self.include_cls else self.pos_embed
            patch_part = F.interpolate(patch_part.transpose(1, 2), size=x.shape[1] - (1 if self.include_cls else 0), mode="linear", align_corners=False).transpose(1, 2)
            pos = torch.cat([cls_part, patch_part], dim=1) if cls_part is not None else patch_part
        else:
            pos = self.pos_embed
        x = x + pos.to(x.dtype)
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        return self.projector(x)


class AudioTower(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        e = cfg["d_model"]
        self.n_mels = cfg["n_mels"]
        self.downsample = cfg["downsample"]
        self.conv = nn.Conv1d(self.n_mels, e, kernel_size=3, stride=self.downsample, padding=1)
        self.conv_norm = nn.LayerNorm(e)
        self.blocks = nn.ModuleList([EncoderBlock(e, cfg["num_heads"], 4.0) for _ in range(cfg["depth"])])
        self.norm = nn.LayerNorm(e)
        self.projector = nn.Sequential(
            nn.Linear(e, cfg["proj_hidden"]), nn.GELU(), nn.Linear(cfg["proj_hidden"], cfg["projector_out"])
        )

    def forward(self, audio_mel):
        # audio_mel: [B, n_mels, T] 或 [B, T, n_mels]（自动识别）
        if audio_mel.shape[1] != self.n_mels and audio_mel.shape[-1] == self.n_mels:
            audio_mel = audio_mel.transpose(1, 2)
        x = self.conv(audio_mel).transpose(1, 2)  # [B, T', E]
        x = self.conv_norm(x)
        e = x.shape[-1]
        s = x.shape[1]
        pos = torch.arange(s, device=x.device, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, e, 2, device=x.device, dtype=torch.float32) * (-math.log(10000.0) / e))
        pe = torch.zeros(1, s, e, device=x.device, dtype=torch.float32)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div[: pe[0, :, 1::2].shape[1]])
        x = x + pe.to(x.dtype)
        for blk in self.blocks:
            x = blk(x)
        return self.projector(self.norm(x))


class MTPModule(nn.Module):
    def __init__(self, hidden_size, depth, rms_eps=1e-6):
        super().__init__()
        self.depth = depth
        self.mtp_proj = nn.Linear(hidden_size, hidden_size * depth, bias=False)
        self.mtp_norm = RMSNorm(hidden_size, eps=rms_eps)

    def forward(self, hidden_states, embed_tokens_weight):
        b, s, h = hidden_states.shape
        mtp_hidden = self.mtp_proj(self.mtp_norm(hidden_states))
        mtp_hidden = mtp_hidden.view(b, s, self.depth, h).permute(2, 0, 1, 3).contiguous().view(b * self.depth, s, h)
        return F.linear(mtp_hidden, embed_tokens_weight)


class AddMerge(nn.Module):
    def __init__(self, dim_a, dim_b, scale_a=1.0, scale_b=1.0, auto_project=True):
        super().__init__()
        self.scale_a = scale_a
        self.scale_b = scale_b
        self.proj_b = nn.Linear(dim_b, dim_a, bias=False) if (auto_project and dim_a != dim_b) else None

    def forward(self, a, b):
        if b is None:
            return a
        if self.proj_b is not None:
            b = self.proj_b(b)
        return self.scale_a * a + self.scale_b * b


class TokenConcatInject(nn.Module):
    def __init__(self, dim_main, dim_prefix, position="prepend", project_dim=True):
        super().__init__()
        self.position = position
        self.proj_prefix = nn.Linear(dim_prefix, dim_main, bias=False) if (project_dim and dim_main != dim_prefix) else None

    def forward(self, main, prefix):
        if prefix is None:
            return main
        if self.proj_prefix is not None:
            prefix = self.proj_prefix(prefix)
        if self.position == "prepend":
            return torch.cat([prefix, main], dim=1)
        return torch.cat([main, prefix], dim=1)


class FusionModule(nn.Module):
    """多输入端口融合器：自动维度投影与序列位置对齐，支持 sum/mean/weighted/concat_proj 及多路 ctx 拼接。"""

    def __init__(self, plan):
        super().__init__()
        self.kind = plan["kind"]
        self.mode = plan.get("mode") or "sum"
        self.out_dim = plan["out_dim"]
        self.n_in = len(plan["inputs"])
        self.input_dims_list = [int(x["dim"]) for x in plan["inputs"]]
        if self.kind == "ctx_concat":
            self.ctx_proj = nn.ModuleList([
                nn.Linear(x["dim"], self.out_dim, bias=False) if x["dim"] != self.out_dim else nn.Identity()
                for x in plan["inputs"]
            ])
        elif self.mode == "concat_proj":
            sum_d = sum(x["dim"] for x in plan["inputs"])
            self.concat_proj = nn.Linear(sum_d, self.out_dim, bias=False)
        else:
            self.proj = nn.ModuleList([
                nn.Linear(x["dim"], self.out_dim, bias=False) if x["dim"] != self.out_dim else nn.Identity()
                for x in plan["inputs"]
            ])
            if self.mode == "weighted":
                self.mix_weights = nn.Parameter(torch.zeros(self.n_in))

    @staticmethod
    def _align_seq(x, L_ref, plen_ref, slen_ref, plen_x, slen_x):
        if x.shape[1] == L_ref:
            return x
        s_start = plen_x
        s_end = x.shape[1] - slen_x if slen_x > 0 else x.shape[1]
        body = x[:, s_start:s_end, :] if s_end > s_start else x[:, :0, :]
        b_start = plen_ref
        b_end = L_ref - slen_ref if slen_ref > 0 else L_ref
        if b_end <= b_start:
            b_start, b_end = 0, L_ref
        L_body = max(1, b_end - b_start)
        out = torch.zeros((x.shape[0], L_ref, x.shape[-1]), dtype=x.dtype, device=x.device)
        take = min(body.shape[1], L_body)
        if take > 0:
            out[:, b_end - take:b_end, :] = body[:, -take:, :]
        return out

    def forward(self, items):
        # items: [(tensor_or_None, plen_x, slen_x), ...] 与 plan['inputs'] 一一对应
        if self.kind == "ctx_concat":
            ctxs = []
            for i, (x, _pl, _sl) in enumerate(items):
                if x is not None:
                    ctxs.append(self.ctx_proj[i](x))
            if not ctxs:
                return None
            return torch.cat(ctxs, dim=1)

        valid = [(i, x, pl, sl) for i, (x, pl, sl) in enumerate(items) if x is not None]
        if not valid:
            return None
        if self.mode == "concat_proj":
            bsz = valid[0][1].shape[0]
            L_ref = valid[0][1].shape[1]
            plen_ref, slen_ref = valid[0][2], valid[0][3]
            vmap = {v[0]: v for v in valid}
            input_dims = self.input_dims_list
            aligned = []
            for i in range(self.n_in):
                v = vmap.get(i)
                if v is None:
                    aligned.append(torch.zeros((bsz, L_ref, input_dims[i]), dtype=valid[0][1].dtype, device=valid[0][1].device))
                else:
                    aligned.append(self._align_seq(v[1], L_ref, plen_ref, slen_ref, v[2], v[3]))
            return self.concat_proj(torch.cat(aligned, dim=-1))

        weights = torch.softmax(self.mix_weights, dim=0) if self.mode == "weighted" else None
        acc = None
        for idx, (x, pl, sl) in enumerate(items):
            if x is None:
                continue
            px = self.proj[idx](x)
            acc0 = valid[0][1]
            # 以第一条非空支路的实际长度与参考 plen 对齐
            L_ref = acc0.shape[1]
            plen_ref, slen_ref = valid[0][2], valid[0][3]
            px = self._align_seq(px, L_ref, plen_ref, slen_ref, pl, sl)
            if weights is not None:
                px = px * weights[idx].to(px.dtype)
            acc = px if acc is None else (acc + px)
        if self.mode == "mean":
            acc = acc / max(1, len(valid))
        return acc


class MotionBridge(nn.Module):
    def __init__(self, hidden_size, bridge_dim=64, num_motion_channels=9, num_emotions=16):
        super().__init__()
        self.bridge_dim = bridge_dim
        self.bridge_proj = nn.Linear(hidden_size, bridge_dim, bias=False)
        self.gru = nn.GRU(bridge_dim, bridge_dim, num_layers=1, batch_first=True)
        self.head_motion = nn.Linear(bridge_dim, num_motion_channels)
        self.head_emotion = nn.Linear(bridge_dim, num_emotions)

    def forward(self, x):
        b = self.bridge_proj(x)
        t, _ = self.gru(b)
        return {
            "bridge_features": b,
            "motion": torch.tanh(self.head_motion(t)),
            "emotion_logits": self.head_emotion(t),
        }


def _safe_key(nid, used):
    base = "n_" + re.sub(r"[^0-9a-zA-Z_]", "_", str(nid))
    k = base
    i = 1
    while k in used:
        k = f"{base}_{i}"
        i += 1
    used.add(k)
    return k


def _pval(params, key, g, default=None):
    v = params.get(key)
    if v is None or v == "":
        gv = g.get(key)
        return gv if gv not in (None, "") else default
    return v


def _topo_order(nodes, edges):
    ids = list(nodes.keys())
    indeg = {i: 0 for i in ids}
    adj = {i: [] for i in ids}
    for e in edges:
        s, t = e["source"], e["target"]
        if s in nodes and t in nodes:
            indeg[t] += 1
            adj[s].append(t)
    q = deque([i for i in ids if indeg[i] == 0])
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v in adj[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    for i in ids:
        if i not in order:
            order.append(i)
    return order



def _inner_key_variants(is_block, pname):
    """兼容 Mixtral block_sparse_moe (w1/w2/w3) 与本项目的 mlp.gate_proj/up_proj/down_proj 命名。"""
    out = [pname]
    if not is_block:
        return out
    if pname == "mlp.gate.weight":
        out.append("block_sparse_moe.gate.weight")
    elif pname.startswith("mlp.experts.") and "." in pname[len("mlp.experts."):]:
        rest = pname[len("mlp.experts."):]
        idx, _, leaf = rest.partition(".")
        mp = {"gate_proj.weight": "w1.weight", "up_proj.weight": "w3.weight", "down_proj.weight": "w2.weight"}
        if leaf in mp and idx.isdigit():
            out.append(f"block_sparse_moe.experts.{idx}.{mp[leaf]}")
    return out

class GraphModel(nn.Module):
    """按 graph dict 动态构建并在拓扑序上执行节点。"""

    def __init__(self, graph: dict, nested: bool = False):
        super().__init__()
        self.nested = bool(nested)
        from graph_schema import analyze_graph, block_spec_params, default_globals, num  # 内部引用（导出时内嵌替换）
        self.graph = copy.deepcopy(graph)
        self.g = default_globals(graph.get("globals"))
        self.nodes = {n["id"]: n for n in self.graph["nodes"]}
        self.edges = list(self.graph.get("edges") or [])
        analysis = analyze_graph(self.graph)
        self.exec_order = list(analysis["order"])
        self.in_edges = {nid: {} for nid in self.nodes}
        for e in self.edges:
            if e["target"] in self.nodes and e["source"] in self.nodes:
                self.in_edges[e["target"]][e["targetPort"]] = (e["source"], e["sourcePort"])
        self.topo_pos = {nid: i for i, nid in enumerate(self.exec_order)}

        used = set()
        self.id_to_key = {}
        self.key_to_id = {}
        mods = {}
        for nid in self.exec_order:
            n = self.nodes[nid]
            t = n["type"]
            p = n.get("params") or {}
            key = _safe_key(nid, used)
            self.id_to_key[nid] = key
            self.key_to_id[key] = nid
            mod = None
            if t == "embed_tokens":
                mod = nn.Embedding(num(_pval(p, "vocab_size", self.g, 64000)), num(_pval(p, "hidden_size", self.g, 1536)))
            elif t == "loop_block":
                m_in = self._input_meta(analysis, nid, "hidden")
                d_in = m_in["dim"] if m_in else num(self.g.get("hidden_size"), 512)
                ig_raw = p.get("inner_graph") or default_loop_inner_graph(d_in)
                mod = LoopBlock(ig_raw, d_in, num(p.get("loop_count"), 4), p.get("share_weights") is not False,
                                p.get("add_step_embed") is not False, globals_ref=self.g)
            elif t == "nnt_block":
                m_in = self._input_meta(analysis, nid, "hidden")
                d_in = m_in["dim"] if m_in else num(self.g.get("hidden_size"), 512)
                mod = NNTBlock(d_in, p, globals_ref=self.g)
            elif t == "delta_block":
                m_in = self._input_meta(analysis, nid, "hidden")
                d_in = m_in["dim"] if m_in else num(self.g.get("hidden_size"), 512)
                h_n = num(p.get("num_heads"), 4) if p.get("num_heads") not in (None, "") else 4
                hd_n = num(p.get("head_dim"), 0) if p.get("head_dim") not in (None, "") else max(1, d_in // h_n)
                mod = DeltaLinearBlock(d_in, h_n, hd_n, p.get("residual") is not False)
            elif t == "matrix_block":
                from graph_schema import matrix_block_dims
                m_in = self._input_meta(analysis, nid, "hidden")
                d_in0 = m_in["dim"] if m_in else num(self.g.get("hidden_size"), 512)
                d_in, d_mid, d_out = matrix_block_dims(p, d_in0, self.g)
                mod = MatrixBlock(d_in, d_mid, d_out, p.get("mode") or "mlp", p.get("act") or "silu",
                                  p.get("residual") is not False, p.get("pre_norm") is not False,
                                  float(p.get("dropout") or 0.0), float(self.g.get("rms_norm_eps", 1e-6)))
            elif t == "transformer_block":
                bp = block_spec_params(p, self.g)
                m_ctx = self._input_meta(analysis, nid, "ctx")
                eps = float(self.g.get("rms_norm_eps", 1e-6))
                mod = TransformerBlock({
                    "hidden_size": bp["d"], "ffn_type": bp["ffn_type"],
                    "intermediate_size": bp["inter"], "num_experts": bp["e"],
                    "num_experts_per_tok": bp["k"], "moe_intermediate_size": bp["mi"],
                    "n_shared_experts": bp["ns"], "shared_expert_intermediate_size": bp["si"],
                    "num_attention_heads": bp["h"], "num_key_value_heads": bp["kvh"], "head_dim": bp["hd"],
                    "use_qk_norm": bp["use_qk_norm"], "rope_mode": p.get("rope_mode", "rope"),
                    "swiglu_clamp": bool(p.get("swiglu_clamp") if p.get("swiglu_clamp") is not None else self.g.get("swiglu_clamp", True)),
                    "rms_norm_eps": eps, "dropout": float(self.g.get("dropout", 0.0)),
                    "ctx_dim": m_ctx["dim"] if m_ctx else None,
                    "mask_mode": p.get("mask_mode") or "causal", "window_size": num(p.get("window_size"), 128),
                    "block_style": p.get("block_style") or "serial",
                    "norm_pos": p.get("norm_pos") or "pre",
                    "ctx_heads": num(p.get("ctx_heads"), 8),
                    "ctx_gate_init": float(p.get("ctx_gate_init", 0.0) or 0.0),
                    "exec_index": analysis["nodes"][nid]["exec_index"],
                })
            elif t == "linear_proj":
                m_in = self._input_meta(analysis, nid, "in")
                d_in = m_in["dim"] if m_in else num(p.get("out_dim"), 64)
                mod = nn.Linear(d_in, num(p.get("out_dim"), 64), bias=bool(p.get("bias", False)))
            elif t == "rms_norm":
                m_in = self._input_meta(analysis, nid, "in")
                d = num(p.get("dim"), 0) if p.get("dim") not in (None, "") else (m_in["dim"] if m_in else num(self.g.get("hidden_size"), 1536))
                mod = RMSNorm(d, float(p.get("eps") if p.get("eps") not in (None, "") else self.g.get("rms_norm_eps", 1e-6)))
            elif t == "cross_attn_adapter":
                mh = self._input_meta(analysis, nid, "hidden")
                mc = self._input_meta(analysis, nid, "context")
                mod = CrossAttnAdapter(mh["dim"] if mh else 1, mc["dim"] if mc else 1,
                                       max(1, num(p.get("num_heads"), 8)), float(p.get("gate_init", 0.0) or 0.0),
                                       float(self.g.get("rms_norm_eps", 1e-6)))
            elif t == "merge_add":
                ma = self._input_meta(analysis, nid, "a")
                mb = self._input_meta(analysis, nid, "b")
                mod = AddMerge(ma["dim"] if ma else 1, mb["dim"] if mb else 1,
                               float(p.get("scale_a", 1.0)), float(p.get("scale_b", 1.0)), bool(p.get("auto_project", True)))
            elif t == "merge_concat":
                mod = nn.Identity()
            elif t == "token_concat_inject":
                mm = self._input_meta(analysis, nid, "main")
                mp = self._input_meta(analysis, nid, "prefix")
                mod = TokenConcatInject(mm["dim"] if mm else 1, mp["dim"] if mp else 1,
                                        p.get("position") or "prepend", bool(p.get("project_dim", True)))
            elif t == "vision_encoder":
                e = num(p.get("embed_dim"), 384)
                out_dim = num(_pval(p, "projector_out", self.g, self.g["hidden_size"]))
                proj_h = num(p.get("proj_hidden"), 2 * e) if p.get("proj_hidden") not in (None, "") else 2 * e
                mod = VisionTower({
                    "img_size": num(p.get("img_size"), 224), "patch_size": num(p.get("patch_size"), 16),
                    "embed_dim": e, "depth": num(p.get("depth"), 6), "num_heads": num(p.get("num_heads"), 6),
                    "include_cls": bool(p.get("include_cls", False)),
                    "proj_hidden": proj_h, "projector_out": out_dim,
                })
                if bool(p.get("freeze_encoder", True)):
                    for name, param in mod.named_parameters():
                        if not name.startswith("projector."):
                            param.requires_grad_(False)
            elif t == "audio_encoder":
                e = num(p.get("d_model"), 384)
                out_dim = num(_pval(p, "projector_out", self.g, self.g["hidden_size"]))
                proj_h = num(p.get("proj_hidden"), 2 * e) if p.get("proj_hidden") not in (None, "") else 2 * e
                mod = AudioTower({
                    "n_mels": num(p.get("n_mels"), 80), "downsample": num(p.get("downsample"), 4),
                    "d_model": e, "depth": num(p.get("depth"), 4), "num_heads": num(p.get("num_heads"), 6),
                    "proj_hidden": proj_h, "projector_out": out_dim,
                })
                if bool(p.get("freeze_encoder", False)):
                    for name, param in mod.named_parameters():
                        if not name.startswith("projector."):
                            param.requires_grad_(False)
            elif t == "lm_head":
                mh = self._input_meta(analysis, nid, "hidden")
                d = mh["dim"] if mh else num(self.g.get("hidden_size"), 1536)
                v = num(_pval(p, "vocab_size", self.g, self.g["vocab_size"]))
                mod = nn.Linear(d, v, bias=False)
            elif t in ("src_ids", "src_image", "src_audio", "input_latent"):
                mod = nn.Identity()
            elif t == "timestep_embed":
                d_out = num(_pval(p, "out_dim", self.g, self.g["hidden_size"]), self.g["hidden_size"])
                h_mid = num(p.get("mlp_hidden"), 0) if p.get("mlp_hidden") not in (None, "") else d_out
                mod = TimestepEmbed(d_out, h_mid, bool(p.get("use_loop_step", False)))
            elif t == "noise_pred_head":
                mh = self._input_meta(analysis, nid, "hidden")
                d_in = mh["dim"] if mh else num(self.g.get("hidden_size"), 64)
                c_out = num(p.get("out_channels"), 0) if p.get("out_channels") not in (None, "") else d_in
                mod = nn.Linear(d_in, c_out, bias=True)
            elif t in ("loop_in", "loop_out"):
                mod = nn.Identity()
            elif t == "layer_norm":
                m_in = self._input_meta(analysis, nid, "in")
                d = num(p.get("dim"), 0) if p.get("dim") not in (None, "") else (m_in["dim"] if m_in else num(self.g.get("hidden_size"), 1536))
                eps = float(p.get("eps") if p.get("eps") not in (None, "") else self.g.get("rms_norm_eps", 1e-6))
                mod = nn.LayerNorm(d, eps=eps, elementwise_affine=True)
            elif t == "activation":
                mod = nn.Identity()
            elif t == "dropout":
                mod = nn.Dropout(min(max(float(p.get("p", 0.1)), 0.0), 1.0))
            elif t == "conv1d_seq":
                m_in = self._input_meta(analysis, nid, "in")
                in_c = m_in["dim"] if m_in else 8
                out_c = num(p.get("out_dim"), 0) if p.get("out_dim") not in (None, "") else in_c
                mod = Conv1dSeq(in_c, out_c, num(p.get("kernel_size"), 3), num(p.get("stride"), 1), num(p.get("dilation"), 1),
                                bool(p.get("bias", True)), p.get("activation") or "silu")
            elif t in ("binary_op", "expr_node"):
                mod = nn.Identity()
            elif t == "mtp_head":
                mh = self._input_meta(analysis, nid, "hidden")
                d = mh["dim"] if mh else num(self.g.get("hidden_size"), 1536)
                mod = MTPModule(d, max(1, num(p.get("depth"), 1)), float(self.g.get("rms_norm_eps", 1e-6)))
            elif t == "motion_bridge":
                mh = self._input_meta(analysis, nid, "hidden")
                d = mh["dim"] if mh else num(self.g.get("hidden_size"), 1536)
                mod = MotionBridge(d, num(p.get("bridge_dim"), 64), num(p.get("num_motion_channels"), 9), num(p.get("num_emotions"), 16))
            if mod is not None:
                mods[key] = mod
        self.mods = nn.ModuleDict(mods)
        self.edges_by_id = {e["id"]: e for e in self.edges}
        self.fusions = nn.ModuleDict()
        self.fusion_by_node = {}
        self.fusion_eids = {}
        self.fusion_items_meta = {}
        self.fusion_cmap = {}
        for fnid, port_map in (analysis.get("fusions") or {}).items():
            if fnid not in self.id_to_key:
                continue
            base_key = self.id_to_key[fnid]
            self.fusion_by_node[fnid] = {}
            for fport, plan in port_map.items():
                fk = f"{base_key}__{fport}"
                self.fusions[fk] = FusionModule(plan)
                self.fusion_by_node[fnid][fport] = fk
                self.fusion_eids[fk] = list(plan["eids"])
                self.fusion_items_meta[fk] = list(plan["inputs"])
                self.fusion_cmap[fk] = f"fusion_modules.{fnid}.{fport}"

        # 最终 norm 与 tie 权重处理
        self.final_norm_id = None
        for nid in analysis["nodes"]:
            if analysis["nodes"][nid].get("is_final_norm"):
                self.final_norm_id = nid
                break
        self.tie_map = {}
        for nid in self.exec_order:
            if self.nodes[nid]["type"] == "lm_head" and (self.nodes[nid]["params"] or {}).get("tie_embeddings"):
                for enid, emod in self._embed_modules():
                    emb_w = emod.weight
                    self.mods[self.id_to_key[nid]].weight = emb_w
                    self.tie_map[nid] = enid
                    break
        self.canonical_map = self._build_canonical_map()
        self._out_meta_map = {nid: analysis["nodes"][nid]["outputs"] for nid in self.exec_order}
        self._expr_fns = {}
        for enid, enode in self.nodes.items():
            if enode["type"] == "expr_node":
                from graph_schema import compile_tensor_expr
                ep = enode.get("params") or {}
                self._expr_fns[enid] = compile_tensor_expr(ep.get("expr") or "a")
        self._rope_cache = {}

    def _embed_modules(self):
        out = []
        for nid in self.exec_order:
            if self.nodes[nid]["type"] == "embed_tokens":
                out.append((nid, self.mods[self.id_to_key[nid]]))
        return out

    @staticmethod
    def _input_meta(analysis, nid, port):
        for eid, ed in analysis["edges"].items():
            if ed["target"] == nid and ed["targetPort"] == port:
                src, sp = ed["source"], ed["sourcePort"]
                return analysis["nodes"][src]["outputs"].get(sp)
        return None

    def _build_canonical_map(self):
        cmap = {}
        for nid in self.exec_order:
            t = self.nodes[nid]["type"]
            if t == "embed_tokens":
                cmap[nid] = "model.embed_tokens"
            elif t == "transformer_block":
                idx = self._exec_block_index(nid)
                cmap[nid] = f"model.layers.{idx}"
            elif t == "rms_norm":
                cmap[nid] = "model.norm" if nid == self.final_norm_id else f"norm_extra.{nid}"
            elif t == "lm_head":
                cmap[nid] = "lm_head"
            elif t == "matrix_block":
                cmap[nid] = f"matrix_blocks.{nid}"
            elif t == "nnt_block":
                cmap[nid] = f"nnt_blocks.{nid}"
            elif t == "delta_block":
                cmap[nid] = f"delta_blocks.{nid}"
            elif t == "loop_block":
                cmap[nid] = f"loop_blocks.{nid}"
            elif t == "mtp_head":
                cmap[nid] = "mtp"
            elif t == "vision_encoder":
                cmap[nid] = f"vision_towers.{nid}"
            elif t == "audio_encoder":
                cmap[nid] = f"audio_towers.{nid}"
            else:
                cmap[nid] = f"aux_nodes.{nid}"
        return cmap

    def _exec_block_index(self, nid):
        k = 0
        for x in self.exec_order:
            if self.nodes[x]["type"] == "transformer_block":
                if x == nid:
                    return k
                k += 1
        return k

    def _get_rope(self, head_dim, start, end, device):
        key = (head_dim, end, str(device))
        if key not in self._rope_cache:
            self._rope_cache[key] = precompute_freqs_cis(
                head_dim, end=max(end, 1), rope_base=float(self.g.get("rope_theta", 1e6))
            )
        cos, sin = self._rope_cache[key]
        return cos[start:end].to(device), sin[start:end].to(device)

    def forward(self, input_ids=None, attention_mask=None, pixel_values=None, audio_mel=None, labels=None,
                input_hidden=None, step_idx=0, timesteps=None, latents=None, noise_target=None, **kwargs):
        if input_ids is None:
            if input_hidden is not None:
                bsz, seq_len = input_hidden.shape[0], input_hidden.shape[1]
            elif latents is not None and torch.is_tensor(latents) and latents.ndim >= 2:
                bsz, seq_len = latents.shape[0], latents.shape[1]
            else:
                bsz, seq_len = 1, min(int(self.g.get("seq_len", 64)), 64)
            input_ids = torch.zeros((bsz, seq_len), dtype=torch.long, device=next(self.parameters()).device)
        else:
            seq_len = input_ids.shape[1]
        values = {}
        mlp_modules = []
        lm_logits = None
        ce_loss = None
        mtp_losses = []
        aux = {}
        loop_out_tensor = None
        noise_pred_tensor = None

        for nid in self.exec_order:
            n = self.nodes[nid]
            t = n["type"]
            p = n.get("params") or {}
            mod = self.mods[self.id_to_key[nid]]
            in_v = {}
            for port, (src, sp) in self.in_edges[nid].items():
                in_v[port] = values.get((src, sp))
            for fport, fk in self.fusion_by_node.get(nid, {}).items():
                fmod = self.fusions[fk]
                items = []
                for idx_e, eid in enumerate(self.fusion_eids[fk]):
                    e = self.edges_by_id[eid]
                    val = values.get((e["source"], e["sourcePort"]))
                    im = self.fusion_items_meta[fk][idx_e]
                    items.append((val, im["plen"], im["slen"]))
                in_v[fport] = fmod(items)

            if t == "embed_tokens":
                ids = in_v.get("ids", input_ids)
                out = mod(ids)
                values[(nid, "out")] = out
            elif t == "loop_block":
                values[(nid, "out")] = mod(in_v.get("hidden"), 0, pixel_values, audio_mel, timesteps)
            elif t == "nnt_block":
                x = in_v.get("hidden")
                if x is None:
                    raise RuntimeError(f"节点 {nid} 缺少 hidden 输入（执行图未正确连通）")
                pos = self._get_rope(mod.cell_blocks[0].self_attn.head_dim, 0, x.shape[1], x.device)
                values[(nid, "out")] = mod(x, pos, attention_mask)
            elif t == "delta_block":
                values[(nid, "out")] = mod(in_v.get("hidden"))
            elif t == "matrix_block":
                values[(nid, "out")] = mod(in_v.get("hidden"))
            elif t == "transformer_block":
                x = in_v.get("hidden")
                if x is None:
                    raise RuntimeError(f"节点 {nid} 缺少 hidden 输入（执行图未正确连通）")
                L = x.shape[1]
                rope_mode = p.get("rope_mode", "rope")
                pos = None
                if rope_mode != "nope":
                    # 主序列起始位置对齐去掉前置注入 token 的偏移近似：直接使用 0..L 保持一致因果 RoPE
                    pos = self._get_rope(self.g_head_dim(nid), 0, L, x.device)
                ctx = in_v.get("ctx")
                tok_ids = input_ids
                if input_ids is not None and x.shape[1] != input_ids.shape[1]:
                    plen, slen = self._in_prefix_suffix(nid, "hidden")
                    bsz = x.shape[0]
                    pre = torch.zeros((bsz, plen), dtype=input_ids.dtype, device=input_ids.device)
                    post = torch.zeros((bsz, slen), dtype=input_ids.dtype, device=input_ids.device)
                    cand = torch.cat([pre, input_ids, post], dim=1)
                    tok_ids = cand if cand.shape[1] == x.shape[1] else None
                out = mod(x, pos, attention_mask, tok_ids, ctx)
                values[(nid, "out")] = out
                if mod.mlp is not None:
                    mlp_modules.append(mod.mlp)
            elif t == "linear_proj":
                x = in_v.get("in")
                out = mod(x)
                act = p.get("activation") or "none"
                if act == "silu":
                    out = F.silu(out)
                elif act == "gelu":
                    out = F.gelu(out)
                values[(nid, "out")] = out
            elif t == "rms_norm":
                out = mod(in_v.get("in"))
                values[(nid, "out")] = out
            elif t == "cross_attn_adapter":
                values[(nid, "out")] = mod(in_v.get("hidden"), in_v.get("context"))
            elif t == "merge_add":
                values[(nid, "out")] = mod(in_v.get("a"), in_v.get("b"))
            elif t == "merge_concat":
                a, b = in_v.get("a"), in_v.get("b")
                if a is None:
                    out = b
                elif b is None:
                    out = a
                else:
                    out = torch.cat([a, b], dim=-1)
                values[(nid, "out")] = out
            elif t == "token_concat_inject":
                values[(nid, "out")] = mod(in_v.get("main"), in_v.get("prefix"))
            elif t == "vision_encoder":
                px = in_v.get("pixels", pixel_values)
                values[(nid, "out")] = mod(px) if px is not None else None
            elif t == "audio_encoder":
                mel = in_v.get("mel", audio_mel)
                values[(nid, "out")] = mod(mel) if mel is not None else None
            elif t == "lm_head":
                x = in_v.get("hidden")
                strip = bool(p.get("strip_injected", True))
                plen, slen = self._in_prefix_suffix(nid, "hidden")
                s = x.shape[1]
                if strip and (plen > 0 or slen > 0):
                    end_idx = s - slen if slen > 0 else s
                    x = x[:, plen:end_idx, :]
                logits = mod(x)
                values[(nid, "logits")] = logits
                if lm_logits is None or self.topo_pos[nid] > self.topo_pos.get(self._last_lm_node, -1):
                    lm_logits = logits
                    self._last_lm_node = nid
            elif t == "loop_in":
                if input_hidden is None:
                    raise RuntimeError(f"loop_in 节点 {nid} 缺少外部传入的 input_hidden")
                values[(nid, "out")] = input_hidden
            elif t == "loop_out":
                y = in_v.get("hidden")
                values[(nid, "out")] = y
                loop_out_tensor = y
            elif t == "input_latent":
                zin = in_v.get("in") if in_v.get("in") is not None else latents
                if zin is None:
                    zin = torch.zeros((input_ids.shape[0], input_ids.shape[1], int(p.get("latent_channels") or 64)), device=input_ids.device)
                values[(nid, "out")] = zin
            elif t == "timestep_embed":
                values[(nid, "out")] = mod(timesteps, input_ids.shape[0], input_ids.device, step_idx)
            elif t == "noise_pred_head":
                values[(nid, "out")] = mod(in_v.get("hidden"))
            elif t == "src_ids":
                values[(nid, "out")] = input_ids
            elif t == "src_image":
                values[(nid, "out")] = pixel_values
            elif t == "src_audio":
                values[(nid, "out")] = audio_mel
            elif t == "layer_norm":
                values[(nid, "out")] = mod(in_v.get("in"))
            elif t == "activation":
                x = in_v.get("in")
                act = p.get("act") or "silu"
                if act == "relu":
                    y = F.relu(x)
                elif act == "gelu":
                    y = F.gelu(x)
                elif act == "tanh":
                    y = torch.tanh(x)
                elif act == "sigmoid":
                    y = torch.sigmoid(x)
                elif act == "softmax":
                    y = F.softmax(x, dim=int(p.get("softmax_dim", -1) or -1))
                else:
                    y = F.silu(x)
                values[(nid, "out")] = y
            elif t == "dropout":
                values[(nid, "out")] = mod(in_v.get("in"))
            elif t == "conv1d_seq":
                values[(nid, "out")] = mod(in_v.get("in"))
            elif t == "binary_op":
                from graph_schema import run_binary_op
                values[(nid, "out")] = run_binary_op(p.get("op") or "mul", in_v.get("a"), in_v.get("b"), bool(p.get("transpose_b", True)))
            elif t == "expr_node":
                a, b, c = in_v.get("a"), in_v.get("b"), in_v.get("c")
                values[(nid, "out")] = self._expr_fns[nid](
                    a, b, c,
                    float(p.get("p0", 0.0) or 0.0), float(p.get("p1", 0.0) or 0.0), float(p.get("p2", 0.0) or 0.0)
                )
            elif t == "mtp_head":
                h = in_v.get("hidden")
                plen, slen = self._in_prefix_suffix(nid, "hidden")
                emb_w = None
                if p.get("use_embed_weight", True):
                    for _, emod in self._embed_modules():
                        emb_w = emod.weight
                        break
                if emb_w is not None:
                    mtp_logits = mod(h, emb_w)
                    aux.setdefault("mtp_logits", []).append(mtp_logits)
                    if labels is not None:
                        bsz = h.shape[0]
                        depth = mod.depth
                        ml = mtp_logits.view(depth, bsz, h.shape[1], mtp_logits.shape[-1])
                        s_total = ml.shape[2]
                        end_idx = s_total - slen if slen > 0 else s_total
                        ml = ml[:, :, plen:end_idx, :]
                        tgt = labels[:, 1:].contiguous()
                        for di in range(depth):
                            pred = ml[di, :, :-1, :].contiguous()
                            L = min(pred.shape[1], tgt.shape[1])
                            if L > 0:
                                mtp_losses.append(F.cross_entropy(pred[:, :L].reshape(-1, pred.shape[-1]).float(), tgt[:, :L].reshape(-1), ignore_index=-100) * float(p.get("loss_weight", 0.3)))
            elif t == "motion_bridge":
                mout = mod(in_v.get("hidden"))
                aux.setdefault("motion", []).append(mout)
                aux["motion_latest"] = mout

        # 汇总 MoE 损失
        dev = lm_logits.device if lm_logits is not None else next(self.parameters()).device
        aux_loss = torch.zeros((), device=dev)
        seq_loss = torch.zeros((), device=dev)
        for mlp in mlp_modules:
            if getattr(mlp, "aux_loss", None) is not None:
                aux_loss = aux_loss + mlp.aux_loss.to(dev)
            if getattr(mlp, "seq_balance_loss", None) is not None:
                seq_loss = seq_loss + mlp.seq_balance_loss.to(dev)

        if lm_logits is not None and labels is not None:
            shift_logits = lm_logits[:, :-1, :].contiguous()
            shift_labels = labels[:, 1:].contiguous()
            L = min(shift_logits.shape[1], shift_labels.shape[1])
            ce_loss = F.cross_entropy(shift_logits[:, :L].reshape(-1, shift_logits.shape[-1]).float(), shift_labels[:, :L].reshape(-1), ignore_index=-100)
        total_loss = None
        diff_loss = None
        for nid, n in self.nodes.items():
            if n["type"] == "noise_pred_head":
                cand = values.get((nid, "out"))
                if cand is not None:
                    noise_pred_tensor = cand
        if noise_target is not None and noise_pred_tensor is not None:
            Lm = min(noise_pred_tensor.shape[1], noise_target.shape[1])
            diff_loss = F.mse_loss(noise_pred_tensor[:, -Lm:].float(), noise_target[:, -Lm:].float())
        if ce_loss is not None:
            total_loss = ce_loss + aux_loss + seq_loss + (sum(mtp_losses) if mtp_losses else torch.zeros((), device=dev))
        if diff_loss is not None:
            total_loss = (total_loss + diff_loss) if total_loss is not None else diff_loss

        # 避免跨 forward 状态泄漏
        self._last_lm_node = None
        return {
            "loop_out": loop_out_tensor,
            "noise_pred": noise_pred_tensor,
            "diffusion_loss": diff_loss,
            "logits": lm_logits,
            "loss": total_loss,
            "ce_loss": ce_loss,
            "aux_loss": aux_loss,
            "mtp_loss": sum(mtp_losses) if mtp_losses else None,
            "aux": aux,
        }

    def g_head_dim(self, nid):
        from graph_schema import block_spec_params
        return block_spec_params(self.nodes[nid].get("params") or {}, self.g)["hd"]

    def _in_prefix_suffix(self, nid, port):
        for e in self.edges:
            if e["target"] == nid and e["targetPort"] == port:
                m = self._out_meta_map.get(e["source"], {}).get(e.get("sourcePort", "out"))
                if m:
                    return m.get("prefix_len", 0), m.get("suffix_len", 0)
        return 0, 0

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens=32, temperature=0.8, top_p=0.9, eos_token_id=None, do_sample=True, **kwargs):
        """自回归生成（全前缀前向，无 KV cache 但位置与数值严格等价），返回完整 token 序列。"""
        was_training = self.training
        self.eval()
        try:
            out_ids = input_ids
            for _ in range(max(1, int(max_new_tokens))):
                out = self.forward(input_ids=out_ids, **kwargs)
                logits = out["logits"]
                if logits is None:
                    raise RuntimeError("图中没有 LM Head，无法生成 token")
                next_logit = logits[:, -1, :].float()
                if do_sample and temperature and float(temperature) > 0:
                    next_logit = next_logit / max(float(temperature), 1e-5)
                    if top_p and float(top_p) < 1.0:
                        sorted_logits, sorted_idx = torch.sort(next_logit, descending=True, dim=-1)
                        probs = F.softmax(sorted_logits, dim=-1)
                        cum = torch.cumsum(probs, dim=-1)
                        keep = cum <= float(top_p)
                        keep[:, 0] = True
                        filtered = torch.full_like(sorted_logits, float("-inf"))
                        filtered[keep] = sorted_logits[keep]
                        next_logit = torch.zeros_like(next_logit).scatter(-1, sorted_idx, filtered)
                    probs = F.softmax(next_logit, dim=-1)
                    nxt = torch.multinomial(probs, num_samples=1)
                else:
                    nxt = torch.argmax(next_logit, dim=-1, keepdim=True)
                out_ids = torch.cat([out_ids, nxt], dim=1)
                if eos_token_id is not None and bool(torch.all(nxt == eos_token_id)):
                    break
            return out_ids
        finally:
            if was_training:
                self.train()

    @torch.no_grad()
    def generate_diffusion(self, prompt_ids, mask_token_id, gen_length=32, steps=32, temperature=0.8, top_p=0.95):
        """掩码扩散语言模型迭代解掩码采样（LLaDA/Dream 思路，需配合双向注意力层）。"""
        was_training = self.training
        self.eval()
        try:
            bsz = prompt_ids.shape[0]
            dev = prompt_ids.device
            gen_len = max(1, int(gen_length))
            n_steps = max(1, min(int(steps), gen_len))
            resp = torch.full((bsz, gen_len), int(mask_token_id), dtype=prompt_ids.dtype, device=dev)
            cur = torch.cat([prompt_ids, resp], dim=1)
            plen = prompt_ids.shape[1]
            for st in range(n_steps):
                out = self.forward(input_ids=cur)
                logits = out["logits"][:, plen:plen + gen_len, :].float()
                if temperature and temperature > 0:
                    probs = F.softmax(logits / max(float(temperature), 1e-5), dim=-1)
                    if top_p and top_p < 1.0:
                        sp, si = torch.sort(probs, descending=True, dim=-1)
                        cum = torch.cumsum(sp, dim=-1)
                        keep = cum <= top_p
                        keep[..., 0] = True
                        sp = torch.where(keep, sp, torch.zeros_like(sp))
                        sp = sp / sp.sum(-1, keepdim=True).clamp_min(1e-12)
                        sample_sorted = torch.multinomial(sp.view(-1, sp.shape[-1]), 1).view(bsz, gen_len, 1)
                        chosen = si.gather(-1, sample_sorted).squeeze(-1)
                        conf = torch.gather(sp, -1, sample_sorted).squeeze(-1)
                    else:
                        chosen = torch.multinomial(probs.view(-1, probs.shape[-1]), 1).view(bsz, gen_len)
                        conf = probs.gather(-1, chosen.unsqueeze(-1)).squeeze(-1)
                else:
                    probs = F.softmax(logits, dim=-1)
                    conf, chosen = torch.max(probs, dim=-1)
                is_masked = (cur[:, plen:] == int(mask_token_id))
                conf = torch.where(is_masked, conf, torch.full_like(conf, -1.0))
                remain = int(is_masked.sum().item())
                if remain == 0:
                    break
                rem_steps = n_steps - st
                k = max(1, math.ceil(remain / rem_steps))
                flat_conf = conf.reshape(-1)
                k = min(k, flat_conf.numel())
                top_pos = torch.topk(flat_conf, k=k).indices
                mask_flat = torch.zeros_like(flat_conf, dtype=torch.bool)
                mask_flat[top_pos] = True
                mask2d = mask_flat.view(bsz, gen_len) & is_masked
                new_resp = torch.where(mask2d, chosen.to(cur.dtype), cur[:, plen:])
                cur = torch.cat([cur[:, :plen], new_resp], dim=1)
            return cur
        finally:
            if was_training:
                self.train()

    def _cos_alpha_bar(self, t_val):
        # t_val 在 [0, 1000] 区间（标准 DDPM t）
        x = (t_val / 1000.0 + 0.008) / 1.008
        return (torch.cos(x * math.pi / 2.0) ** 2).clamp_min(1e-5)

    @torch.no_grad()
    def sample_latents(self, shape, steps=24, max_t=1000):
        """序列/潜变量扩散 DDIM (eta=0) 去噪采样循环，使用 input_latent + noise_pred_head。"""
        steps = max(1, min(int(steps), 500))
        dev = next(self.parameters()).device
        z = torch.randn(tuple(shape), device=dev)
        ts = torch.linspace(max_t, 0, steps + 1, device=dev)
        for i in range(steps):
            t_cur, t_prev = ts[i], ts[i + 1]
            ab_t = self._cos_alpha_bar(t_cur)
            ab_prev = self._cos_alpha_bar(t_prev)
            tb = torch.full((z.shape[0],), float(t_cur.item()), device=dev)
            out = self.forward(latents=z, timesteps=tb)
            eps = out.get("noise_pred")
            if eps is None:
                raise RuntimeError("sample_latents 需要图中至少一个 noise_pred_head 输出")
            if tuple(eps.shape) != tuple(z.shape):
                raise RuntimeError(f"noise_pred 形状 {tuple(eps.shape)} 与潜变量形状 {tuple(z.shape)} 不一致，请对齐 noise_pred_head.out_channels")
            x0 = (z - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)
            z = torch.sqrt(ab_prev) * x0 + torch.sqrt(1.0 - ab_prev) * eps
        return z


    def canonical_state_dict(self):
        """导出与 MiniMind V4/V5 对齐的 state_dict 键名。"""
        out = {}
        for key, mod in self.mods.items():
            nid = self.key_to_id[key]
            cprefix = self.canonical_map[nid]
            if (self.nodes[nid]["params"] or {}).get("tie_embeddings") and nid in self.tie_map:
                # tie 时仍保存一份指向同一权重的 lm_head.weight（与 V5 ckpt 行为一致）
                pass
            for pname, param in mod.named_parameters(recurse=True):
                out[f"{cprefix}.{pname}"] = param
        for fk, fmod in self.fusions.items():
            cprefix = self.fusion_cmap[fk]
            for pname, param in fmod.named_parameters(recurse=True):
                out[f"{cprefix}.{pname}"] = param
        return out

    def load_minimind_state_dict(self, state_dict, strict=False):
        """把 V4/V5 或 canonical_state_dict() 保存的权重加载进模型。"""
        native_sd = {}
        for key, mod in self.mods.items():
            nid = self.key_to_id[key]
            cprefix = self.canonical_map[nid]
            p = self.nodes[nid].get("params") or {}
            is_blk = self.nodes[nid]["type"] == "transformer_block"
            for pname, param in mod.named_parameters(recurse=True):
                for cand_p in _inner_key_variants(is_blk, pname):
                    ck = f"{cprefix}.{cand_p}" if cand_p == pname else (
                        f"model.layers.{p.get('origin_layer_id') if p.get('origin_layer_id') not in (None, '') else self._exec_block_index(nid)}.{cand_p}"
                        if cand_p.startswith("block_sparse_moe") else f"{cprefix}.{cand_p}"
                    )
                    if ck in state_dict:
                        native_sd[f"mods.{key}.{pname}"] = state_dict[ck]
                        break
        for fk, fmod in self.fusions.items():
            cprefix = self.fusion_cmap[fk]
            for pname, param in fmod.named_parameters(recurse=True):
                ck = f"{cprefix}.{pname}"
                if ck in state_dict:
                    native_sd[f"fusions.{fk}.{pname}"] = state_dict[ck]
        # 先加载非共享副本，再让 embedding 权重覆盖（tie 时保证与 embed 一致）
        if self.tie_map:
            for lnid, enid in self.tie_map.items():
                ekey = f"{self.canonical_map[enid]}.weight"
                lkey = f"lm_head.weight"
                if ekey in native_sd and lkey in state_dict:
                    native_sd[f"mods.{self.id_to_key[lnid]}.weight"] = state_dict[ekey]
        missing, unexpected = self.load_state_dict(native_sd, strict=False)
        if strict and (missing or unexpected):
            raise RuntimeError(f"strict load failed: missing={len(missing)} unexpected={len(unexpected)}")
        return missing, unexpected


class WeightsReader:
    """统一惰性权重读取器：支持 .pth/.bin (mmap)、单个 .safetensors、含 .safetensors 或 .bin 的模型目录。
    形状查询不读取张量数据；get_rows 只读取指定行。"""

    def __init__(self, path):
        self.path = str(path)
        self._torch_map = None
        self._st_handles = []
        self._st_keys = set()
        self._key_map = {}
        p = Path(self.path)
        if p.is_dir():
            st_files = sorted(p.glob('*.safetensors'))
            if st_files:
                from safetensors import safe_open
                for fp in st_files:
                    h = safe_open(str(fp), framework='pt', device='cpu')
                    self._st_handles.append(h)
                    for k in h.keys():
                        self._st_keys.add(k)
                        self._key_map[k] = h
            else:
                # 查找目录下模型权重 .bin 文件
                bins = sorted(p.glob('*.bin'))
                model_bins = [b for b in bins if 'optimizer' not in b.name and 'training_args' not in b.name]
                if not model_bins:
                    raise ValueError(f'目录中未找到 .safetensors 或权重 .bin 文件: {self.path}')
                maps = [torch.load(str(b), map_location='cpu', mmap=True, weights_only=True) for b in model_bins]
                merged = {}
                for m in maps:
                    merged.update(m)
                self._torch_map = merged
        elif p.suffix == '.safetensors':
            from safetensors import safe_open
            h = safe_open(str(p), framework='pt', device='cpu')
            self._st_handles.append(h)
            for k in h.keys():
                self._st_keys.add(k)
                self._key_map[k] = h
        else:
            self._torch_map = torch.load(str(p), map_location='cpu', mmap=True, weights_only=True)
            if isinstance(self._torch_map, dict) and 'state_dict' in self._torch_map and isinstance(self._torch_map['state_dict'], dict):
                self._torch_map = self._torch_map['state_dict']

    def keys(self):
        if self._torch_map is not None:
            return list(self._torch_map.keys())
        return list(self._st_keys)

    def __len__(self):
        return len(self.keys())

    def __contains__(self, key):
        if self._torch_map is not None:
            return key in self._torch_map
        return key in self._st_keys

    def __getitem__(self, key):
        if self._torch_map is not None:
            return self._torch_map[key]
        h = self._key_map.get(key)
        if h is None:
            raise KeyError(key)
        return h.get_tensor(key)

    def shape_of(self, key):
        if self._torch_map is not None:
            return tuple(self._torch_map[key].shape)
        return tuple(self._key_map[key].get_slice(key).get_shape())

    def dtype_name_of(self, key):
        if self._torch_map is not None:
            return str(self._torch_map[key].dtype).replace('torch.', '')
        return str(self._key_map[key].get_slice(key).get_dtype()).lower()

    def numel_of(self, key):
        return int(math.prod(self.shape_of(key)))

    def get_rows(self, key, idx_tensor):
        idx_list = [int(x) for x in idx_tensor.view(-1).tolist()]
        if self._torch_map is not None:
            t = self._torch_map[key]
            return t.index_select(0, idx_tensor.to(dtype=torch.long)).clone()
        sl = self._key_map[key].get_slice(key)
        if not idx_list:
            return torch.zeros((0, *self.shape_of(key)[1:]), dtype=torch.float32)
        lo, hi = min(idx_list), max(idx_list)
        span = sl[lo:hi + 1]
        offsets = torch.tensor([i - lo for i in idx_list], dtype=torch.long)
        return span.index_select(0, offsets)


def load_checkpoint_mmap(path):
    return WeightsReader(path)


def save_model_weights(model, out_path, fmt=None):
    """把模型 canonical 权重原子写入 .pth 或 .safetensors。"""
    out_path = str(out_path)
    if fmt is None:
        fmt = 'safetensors' if out_path.lower().endswith('.safetensors') else 'pth'
    state = {k: v.detach().cpu() for k, v in model.canonical_state_dict().items()}
    if fmt == 'safetensors':
        from safetensors.torch import save_file
        # safetensors 不支持共享存储张量与非连续视图，clone + contiguous 处理 tie 权重
        state_clean = {k: v.contiguous().clone() for k, v in state.items()}
        tmp = out_path + '.part.safetensors'
        save_file(state_clean, tmp)
        import os as _os
        _os.replace(tmp, out_path)
    else:
        import os as _os
        tmp = out_path + '.tmp'
        torch.save(state, tmp)
        _os.replace(tmp, out_path)


def inherit_weights(model: GraphModel, source, mode="origin", dtype=torch.float16, _used_src=None, _seen_ptr=None, _matched=None, _new=None):
    """
    把 source (.pth/.safetensors/目录路径、WeightsReader 或 state_dict) 的权重继承到新模型。
    支持普通层、融合模块与 loop_block 内部层（含共享与独立循环权重）。
    """
    if source is None:
        src = {}
    elif isinstance(source, (str, bytes, Path)):
        src = load_checkpoint_mmap(source)
    else:
        src = source
    src_keys = set(src.keys()) if hasattr(src, "keys") else set(src.keys())
    used_src = _used_src if _used_src is not None else set()
    seen_ptr = _seen_ptr if _seen_ptr is not None else set()
    matched_tensors = _matched if _matched is not None else []
    new_tensors = _new if _new is not None else []

    def try_copy(param, candidates, ck, label):
        found_key = None
        for cand in candidates:
            if cand in src_keys and tuple(src[cand].shape) == tuple(param.shape):
                found_key = cand
                break
        ptr = param.data_ptr()
        if ptr in seen_ptr:
            if found_key:
                used_src.add(found_key)
            return
        seen_ptr.add(ptr)
        if found_key is not None:
            param.data.copy_(src[found_key].to(dtype=param.dtype, device=param.device))
            used_src.add(found_key)
            matched_tensors.append({"key": found_key, "target": label, "shape": list(param.shape), "numel": param.numel()})
        else:
            new_tensors.append({"key": label, "shape": list(param.shape), "numel": param.numel()})

    with torch.no_grad():
        for nid in model.exec_order:
            n = model.nodes[nid]
            t = n["type"]
            p = n.get("params") or {}
            key = model.id_to_key[nid]
            cprefix = model.canonical_map[nid]
            mod = model.mods[key]
            if t == "loop_block":
                # 递归继承循环体内部层（共享权重只遍历 body，独立权重遍历 bodies 中每个子模型）
                nets = [mod.body] if mod.share else list(mod.bodies)
                for net in nets:
                    if net is not None:
                        inherit_weights(net, source=src, mode=mode, dtype=dtype, _used_src=used_src, _seen_ptr=seen_ptr, _matched=matched_tensors, _new=new_tensors)
                continue
            if t == "transformer_block":
                src_prefix = f"model.layers.{int(p['origin_layer_id'])}" if (mode == "origin" and p.get("origin_layer_id") not in (None, "")) else f"model.layers.{model._exec_block_index(nid)}"
            else:
                src_prefix = cprefix
            for pname, param in mod.named_parameters(recurse=True):
                variants = _inner_key_variants(t == "transformer_block", pname)
                if t == "nnt_block":
                    candidates = [f"{cprefix}.{pname}"]
                    if pname.startswith("cell_blocks.") and p.get("origin_layer_id") not in (None, ""):
                        parts = pname.split(".", 2)
                        inner_p = parts[2] if len(parts) == 3 else pname
                        s_layer = int(p["origin_layer_id"]) if mode == "origin" else model._exec_block_index(nid)
                        src_cands = [f"model.layers.{s_layer}.{vp}" for vp in _inner_key_variants(True, inner_p)]
                        candidates.extend(src_cands)
                    candidates.append(f"{cprefix}.{pname}")
                else:
                    candidates = [f"{src_prefix}.{vp}" for vp in variants] + [f"{cprefix}.{pname}"]
                try_copy(param, candidates, f"{cprefix}.{pname}", f"{cprefix}.{pname}")

        for fk, fmod in model.fusions.items():
            cprefix = model.fusion_cmap[fk]
            for pname, param in fmod.named_parameters(recurse=True):
                ck = f"{cprefix}.{pname}"
                try_copy(param, [ck, f"fusions.{fk}.{pname}"], ck, ck)

    if isinstance(src, WeightsReader):
        total_src_numel = sum(src.numel_of(k) for k in src_keys)
    else:
        total_src_numel = sum(src[k].numel() for k in src_keys) if src_keys else 0
    skipped_src = [k for k in sorted(src_keys) if k not in used_src]
    return {
        "mode": mode,
        "matched_tensors": len(matched_tensors),
        "new_tensors": len(new_tensors),
        "skipped_source_tensors": len(skipped_src),
        "matched_param_ratio": round(matched_numel / total_numel, 6) if total_numel else 0.0,
        "matched_params": matched_numel,
        "total_model_params": total_numel,
        "matched_params_in_source_ratio": round(min(total_src_numel, sum(x["numel"] for x in matched_tensors)) / total_src_numel, 6) if total_src_numel else 0.0,
        "new_list": new_tensors[:80],
        "new_list_total": len(new_tensors),
        "skipped_source_sample": skipped_src[:40],
    }
