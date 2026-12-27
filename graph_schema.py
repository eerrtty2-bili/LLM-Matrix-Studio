"""节点规格、端口定义、形状推导、参数量/显存估算与图校验（纯 Python，无重型依赖）。"""
from __future__ import annotations

import ast
import math
from collections import deque

import torch
import torch.nn.functional as F

DEFAULT_GLOBALS = {
    "hidden_size": 1536,
    "vocab_size": 64000,
    "seq_len": 2048,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 96,
    "intermediate_size": 4096,
    "num_experts": 8,
    "num_experts_per_tok": 2,
    "moe_intermediate_size": 2048,
    "n_shared_experts": 1,
    "shared_expert_intermediate_size": 2048,
    "max_position_embeddings": 32768,
    "rope_theta": 1000000.0,
    "rms_norm_eps": 1e-6,
    "swiglu_clamp": True,
    "dropout": 0.0,
    "gpu_mem_gb": 16.0,
    "micro_batch_size": 1,
    "optimizer": "muon",
    "muon_momentum_cpu": True,
    "gradient_checkpointing": False,
}

MULTI_INPUT_PORTS = {
    ("transformer_block", "hidden"),
    ("transformer_block", "ctx"),
    ("linear_proj", "in"),
    ("matrix_block", "hidden"),
    ("delta_block", "hidden"),
    ("cross_attn_adapter", "hidden"),
    ("cross_attn_adapter", "context"),
}

FUSION_MODE_OPTIONS = [
    {"value": "sum", "label": "残差求和 (各支路相加)"},
    {"value": "weighted", "label": "可学习权重加权 (Softmax 混合)"},
    {"value": "mean", "label": "平均融合"},
    {"value": "concat_proj", "label": "通道拼接后线性投影回目标维度"},
]

FFN_OPTIONS = [
    {"value": "moe", "label": "MoE 混合专家 (可学习路由)"},
    {"value": "hash_moe", "label": "Hash MoE (token_id 确定性哈希路由)"},
    {"value": "dense", "label": "Dense 稠密 FFN (SwiGLU)"},
    {"value": "none", "label": "纯自注意力层 (仅 Attention，无 FFN)"},
]

NODE_SPECS = {
    "embed_tokens": {
        "label": "词嵌入 Embedding",
        "category": "input",
        "color": "#38bdf8",
        "desc": "将 input_ids [B, L] 映射为 [B, L, D] 隐藏状态。可接多个源或作为唯一文本入口。",
        "inputs": [{"id": "ids", "label": "ids (可选, 默认 input_ids)", "side": "left", "required": False}],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "hidden_size", "label": "输出维度 hidden_size", "type": "number", "nullable": True, "default": None, "hint": "留空跟随全局"},
            {"key": "vocab_size", "label": "词表大小 vocab_size", "type": "number", "nullable": True, "default": None, "hint": "留空跟随全局"},
        ],
    },
    "transformer_block": {
        "label": "Transformer 主干层",
        "category": "backbone",
        "color": "#22d3ee",
        "desc": "Pre-Norm 因果自注意力 + FFN。左侧 ctx 端口接视觉/音频编码器时会自动加入门控交叉注意力子层。",
        "inputs": [
            {"id": "hidden", "label": "hidden (主干输入)", "side": "top", "required": True},
            {"id": "ctx", "label": "ctx (外挂上下文·可选)", "side": "left", "required": False},
        ],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "ffn_type", "label": "FFN 类型", "type": "select", "options": FFN_OPTIONS, "default": "moe"},
            {"key": "mask_mode", "label": "注意力掩码 (因果/双向/滑窗)", "type": "select", "default": "causal", "options": [{"value": "causal", "label": "因果单向 Causal"}, {"value": "bidirectional", "label": "双向 Bidirectional (扩散)"}, {"value": "sliding", "label": "滑动窗口因果 Sliding Window"}]},
            {"key": "window_size", "label": "滑窗大小 window_size (仅 sliding 时)", "type": "number", "default": 128},
            {"key": "block_style", "label": "块内连接方式 (串行 / 并行残差)", "type": "select", "default": "serial", "options": [{"value": "serial", "label": "串行残差 (标准 Transformer)"}, {"value": "parallel", "label": "并行残差 (Attn 与 FFN 并联, PaLM 风格)"}]},
            {"key": "norm_pos", "label": "Norm 位置 (Pre / Post)", "type": "select", "default": "pre", "options": [{"value": "pre", "label": "Pre-Norm 前置归一化 (主流)"}, {"value": "post", "label": "Post-Norm 后置归一化 (原版 GPT)"}]},
            {"key": "fusion_mode", "label": "多路输入融合方式 (hidden 接多根线时)", "type": "select", "options": FUSION_MODE_OPTIONS, "default": "sum"},
            {"key": "hidden_size", "label": "隐藏维度 D", "type": "number", "nullable": True, "default": None, "hint": "留空跟随全局；需与输入一致"},
            {"key": "intermediate_size", "label": "Dense 中间维", "type": "number", "nullable": True, "default": None, "hint": "dense 模式，留空跟随全局"},
            {"key": "num_experts", "label": "专家数 E", "type": "number", "nullable": True, "default": None},
            {"key": "num_experts_per_tok", "label": "每 token 激活专家 top_k", "type": "number", "nullable": True, "default": None},
            {"key": "moe_intermediate_size", "label": "专家中间维", "type": "number", "nullable": True, "default": None},
            {"key": "n_shared_experts", "label": "共享专家数 (始终激活)", "type": "number", "nullable": True, "default": None},
            {"key": "shared_expert_intermediate_size", "label": "共享专家中间维", "type": "number", "nullable": True, "default": None},
            {"key": "num_attention_heads", "label": "注意力头数 Q", "type": "number", "nullable": True, "default": None},
            {"key": "num_key_value_heads", "label": "KV 头数 (GQA)", "type": "number", "nullable": True, "default": None},
            {"key": "head_dim", "label": "每头维度 head_dim", "type": "number", "nullable": True, "default": None},
            {"key": "ctx_heads", "label": "交叉注意力头数 (接 ctx 时)", "type": "number", "default": 8},
            {"key": "ctx_gate_init", "label": "交叉注意力门控初值 (0=零初始化)", "type": "number", "step": 0.01, "default": 0.0},
            {"key": "rope_mode", "label": "位置编码", "type": "select", "default": "rope", "options": [{"value": "rope", "label": "RoPE 旋转位置编码"}, {"value": "nope", "label": "NoPE (无位置编码)"}]},
            {"key": "use_qk_norm", "label": "启用 QK-Norm", "type": "boolean", "default": True},
            {"key": "swiglu_clamp", "label": "SwiGLU Clamp (DeepSeek-V4 稳定技巧)", "type": "boolean", "nullable": True, "default": None, "hint": "留空跟随全局"},
            {"key": "origin_layer_id", "label": "权重继承层身份 origin_layer_id", "type": "number", "nullable": True, "default": None, "hint": "用于从 V5 第 N 层继承权重，拖动重排后保持不变"},
        ],
    },
    "linear_proj": {
        "label": "线性投影 / 降维 (Linear)",
        "category": "transform",
        "color": "#818cf8",
        "desc": "Y = x W (+ b)，改变隐藏维度。连接线的粗细会随输出维度同步变化。",
        "inputs": [{"id": "in", "label": "in", "side": "top", "required": True}],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "out_dim", "label": "输出维度 out_dim", "type": "number", "default": 768},
            {"key": "fusion_mode", "label": "多路输入融合方式 (in 接多根线时)", "type": "select", "options": FUSION_MODE_OPTIONS, "default": "sum"},
            {"key": "activation", "label": "激活函数", "type": "select", "default": "none", "options": [{"value": "none", "label": "无 (纯线性)"}, {"value": "silu", "label": "SiLU"}, {"value": "gelu", "label": "GELU"}]},
            {"key": "bias", "label": "使用偏置 bias", "type": "boolean", "default": False},
        ],
    },
    "rms_norm": {
        "label": "RMSNorm 归一化",
        "category": "transform",
        "color": "#94a3b8",
        "desc": "均方根归一化。连接到 lm_head 前的最后一个 RMSNorm 会自动对应权重键 model.norm。",
        "inputs": [{"id": "in", "label": "in", "side": "top", "required": True}],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "dim", "label": "维度 (留空=输入维度)", "type": "number", "nullable": True, "default": None},
            {"key": "eps", "label": "eps", "type": "number", "step": 1e-6, "nullable": True, "default": None},
        ],
    },
    "cross_attn_adapter": {
        "label": "交叉注意力适配器 (外挂接入)",
        "category": "fusion",
        "color": "#a78bfa",
        "desc": "用主干 hidden 作 Query 去关注 context (图像/音频特征)。tanh(gate) 零初始化保证接入瞬间不破坏预训练输出。",
        "inputs": [
            {"id": "hidden", "label": "hidden (Query 主干)", "side": "top", "required": True},
            {"id": "context", "label": "context (K/V 外挂特征)", "side": "left", "required": True},
        ],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "num_heads", "label": "注意力头数", "type": "number", "default": 8},
            {"key": "gate_init", "label": "门控初值 (推荐 0.0)", "type": "number", "step": 0.01, "default": 0.0},
            {"key": "fusion_mode", "label": "多路输入融合方式 (hidden 接多根线时)", "type": "select", "options": FUSION_MODE_OPTIONS, "default": "sum"},
        ],
    },
    "merge_add": {
        "label": "残差相加 (Add)",
        "category": "fusion",
        "color": "#4ade80",
        "desc": "out = scale_a·a + scale_b·b。两路维度必须相同；勾选自动投影时可将 b 线性投影到 a 的维度。",
        "inputs": [
            {"id": "a", "label": "a (主路)", "side": "top", "required": True},
            {"id": "b", "label": "b (支路)", "side": "left", "required": True},
        ],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "scale_a", "label": "主路缩放", "type": "number", "step": 0.1, "default": 1.0},
            {"key": "scale_b", "label": "支路缩放", "type": "number", "step": 0.1, "default": 1.0},
            {"key": "auto_project", "label": "维度不同时自动投影 b→a", "type": "boolean", "default": True},
        ],
    },
    "merge_concat": {
        "label": "通道拼接 (Concat)",
        "category": "fusion",
        "color": "#4ade80",
        "desc": "沿最后一维拼接：输出维度 = dim_a + dim_b。常配合后面的线性投影降回主干维度。",
        "inputs": [
            {"id": "a", "label": "a", "side": "top", "required": True},
            {"id": "b", "label": "b", "side": "left", "required": True},
        ],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [],
    },
    "token_concat_inject": {
        "label": "Token 序列拼接注入",
        "category": "fusion",
        "color": "#c084fc",
        "desc": "LLaVA 式注入：把视觉/音频 token 拼到文本序列前面/后面，后续层一起处理，lm_head 自动裁掉非文本部分。",
        "inputs": [
            {"id": "main", "label": "main (文本主干)", "side": "top", "required": True},
            {"id": "prefix", "label": "prefix (外挂 token 序列)", "side": "left", "required": True},
        ],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "position", "label": "拼接位置", "type": "select", "default": "prepend", "options": [{"value": "prepend", "label": "前置 prepend (拼在文本前)"}, {"value": "append", "label": "后置 append (拼在文本后)"}]},
            {"key": "project_dim", "label": "外挂维度不同时自动线性投影", "type": "boolean", "default": True},
        ],
    },
    "vision_encoder": {
        "label": "视觉编码器外挂 (ViT)",
        "category": "vision",
        "color": "#a78bfa",
        "desc": "内置可离线训练的 ViT + MLP 投影器。默认吃 forward(pixel_values=[B,3,H,W])，输出 [B, N_patch, projector_out] 图像 token。",
        "inputs": [{"id": "pixels", "label": "pixels (可选, 默认 pixel_values)", "side": "left", "required": False}],
        "outputs": [{"id": "out", "label": "img_tokens", "side": "right"}],
        "params": [
            {"key": "img_size", "label": "输入图像尺寸 img_size", "type": "number", "default": 224},
            {"key": "patch_size", "label": "Patch 大小 patch_size", "type": "number", "default": 16},
            {"key": "embed_dim", "label": "ViT 内部维度", "type": "number", "default": 384},
            {"key": "depth", "label": "ViT 层数 depth", "type": "number", "default": 6},
            {"key": "num_heads", "label": "ViT 注意力头数", "type": "number", "default": 6},
            {"key": "include_cls", "label": "输出包含 CLS token", "type": "boolean", "default": False},
            {"key": "proj_hidden", "label": "投影器中间维 (留空=2×embed_dim)", "type": "number", "nullable": True, "default": None},
            {"key": "projector_out", "label": "投影输出维度 (留空=全局 hidden_size)", "type": "number", "nullable": True, "default": None},
            {"key": "freeze_encoder", "label": "冻结 ViT 主干 (只训投影层, 省显存)", "type": "boolean", "default": True},
        ],
    },
    "audio_encoder": {
        "label": "音频编码器外挂 (Mel 音频塔)",
        "category": "audio",
        "color": "#fbbf24",
        "desc": "Conv1d 时域下采样 + Transformer 编码器 + 投影器。默认吃 forward(audio_mel=[B, n_mels, T])，输出音频 token。",
        "inputs": [{"id": "mel", "label": "mel (可选, 默认 audio_mel)", "side": "left", "required": False}],
        "outputs": [{"id": "out", "label": "audio_tokens", "side": "right"}],
        "params": [
            {"key": "n_mels", "label": "梅尔频谱维数 n_mels", "type": "number", "default": 80},
            {"key": "audio_frames", "label": "参考输入帧数 T (用于推算 token 数)", "type": "number", "default": 1500},
            {"key": "downsample", "label": "时域下采样倍率 stride", "type": "number", "default": 4},
            {"key": "d_model", "label": "音频塔内部维度", "type": "number", "default": 384},
            {"key": "depth", "label": "Transformer 层数", "type": "number", "default": 4},
            {"key": "num_heads", "label": "注意力头数", "type": "number", "default": 6},
            {"key": "proj_hidden", "label": "投影器中间维 (留空=2×d_model)", "type": "number", "nullable": True, "default": None},
            {"key": "projector_out", "label": "投影输出维度 (留空=全局 hidden_size)", "type": "number", "nullable": True, "default": None},
            {"key": "freeze_encoder", "label": "冻结音频塔主干", "type": "boolean", "default": False},
        ],
    },
    "mtp_head": {
        "label": "MTP 多 Token 预测头 (外挂)",
        "category": "head",
        "color": "#34d399",
        "desc": "对应 Nightmare V4 MTPModule：预测额外 depth 个未来 token，训练辅助损失、推理可关闭。键名与 mtp.mtp_proj 兼容。",
        "inputs": [{"id": "hidden", "label": "hidden (接最终 norm 后)", "side": "top", "required": True}],
        "outputs": [],
        "params": [
            {"key": "depth", "label": "额外预测深度 depth", "type": "number", "default": 1},
            {"key": "loss_weight", "label": "MTP 损失权重", "type": "number", "step": 0.05, "default": 0.3},
            {"key": "use_embed_weight", "label": "共享词嵌入矩阵做输出投影", "type": "boolean", "default": True},
        ],
    },
    "motion_bridge": {
        "label": "64D 层桥 / VRM 动作表情头 (外挂)",
        "category": "head",
        "color": "#4ade80",
        "desc": "对应 Nightmare V4.X 64D 层桥思路：从任意中间层引出 hidden → 压缩到 bridge_dim → GRU 时序头 → 连续动作通道 + 表情 logits。",
        "inputs": [{"id": "hidden", "label": "hidden (从某一层引出)", "side": "top", "required": True}],
        "outputs": [],
        "params": [
            {"key": "bridge_dim", "label": "层桥维度 bridge_dim (V4.X 为 64)", "type": "number", "default": 64},
            {"key": "num_motion_channels", "label": "连续动作通道数 (V4.X 为 9)", "type": "number", "default": 9},
            {"key": "num_emotions", "label": "表情类别数", "type": "number", "default": 16},
            {"key": "loss_weight", "label": "动作辅助损失权重 (有标签时)", "type": "number", "step": 0.05, "default": 0.1},
        ],
    },
    "lm_head": {
        "label": "语言模型输出头 (LM Head)",
        "category": "head",
        "color": "#f472b6",
        "desc": "映射到 vocab_size logits [B, L_text, V]。默认自动裁掉前置/后置注入的非文本 token，并在传入 labels 时计算交叉熵损失。",
        "inputs": [{"id": "hidden", "label": "hidden", "side": "top", "required": True}],
        "outputs": [{"id": "logits", "label": "logits", "side": "bottom"}],
        "params": [
            {"key": "vocab_size", "label": "输出词表 vocab_size", "type": "number", "nullable": True, "default": None},
            {"key": "tie_embeddings", "label": "与 Embedding 共享权重 (tie)", "type": "boolean", "default": False},
            {"key": "strip_injected", "label": "裁掉拼接注入的非文本 token (推荐)", "type": "boolean", "default": True},
        ],
    },
}



NODE_SPECS.update({
    "src_ids": {
        "label": "输入源 · Token IDs",
        "category": "input", "color": "#38bdf8",
        "desc": "显式表示模型原始输入 input_ids [B, L] (int64)。可连到 Embedding 的 ids 端口。",
        "inputs": [], "outputs": [{"id": "out", "label": "ids", "side": "bottom"}],
        "params": [],
    },
    "src_image": {
        "label": "输入源 · 图像张量",
        "category": "input", "color": "#a78bfa",
        "desc": "显式表示模型原始输入 pixel_values [B, C, H, W]，可连到视觉编码器的 pixels 端口。",
        "inputs": [], "outputs": [{"id": "out", "label": "pixels", "side": "bottom"}],
        "params": [
            {"key": "channels", "label": "通道数 C", "type": "number", "default": 3},
            {"key": "img_h", "label": "参考高度 H", "type": "number", "default": 224},
        ],
    },
    "src_audio": {
        "label": "输入源 · 音频 Mel",
        "category": "input", "color": "#fbbf24",
        "desc": "显式表示模型原始输入 audio_mel [B, n_mels, T]，可连到音频编码器的 mel 端口。",
        "inputs": [], "outputs": [{"id": "out", "label": "mel", "side": "bottom"}],
        "params": [
            {"key": "n_mels", "label": "梅尔维数 n_mels", "type": "number", "default": 80},
        ],
    },
    "layer_norm": {
        "label": "LayerNorm 归一化",
        "category": "transform", "color": "#94a3b8",
        "desc": "标准 LayerNorm（含 weight 与 bias，参数 2×D）。与 RMSNorm 互补，适合从零拼自己的层。",
        "inputs": [{"id": "in", "label": "in", "side": "top", "required": True}],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "dim", "label": "维度 (留空=输入维度)", "type": "number", "nullable": True, "default": None},
            {"key": "eps", "label": "eps", "type": "number", "step": 1e-6, "nullable": True, "default": None},
        ],
    },
    "activation": {
        "label": "激活函数 Activation",
        "category": "transform", "color": "#818cf8",
        "desc": "对张量做逐元素激活或 softmax。0 参数，不改变维度。",
        "inputs": [{"id": "in", "label": "in", "side": "top", "required": True}],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "act", "label": "激活类型", "type": "select", "default": "silu", "options": [
                {"value": "silu", "label": "SiLU / Swish"}, {"value": "gelu", "label": "GELU"},
                {"value": "relu", "label": "ReLU"}, {"value": "tanh", "label": "Tanh"},
                {"value": "sigmoid", "label": "Sigmoid"}, {"value": "softmax", "label": "Softmax"},
            ]},
            {"key": "softmax_dim", "label": "Softmax 维度轴 (act=softmax 时)", "type": "number", "default": -1},
        ],
    },
    "dropout": {
        "label": "Dropout 正则",
        "category": "transform", "color": "#64748b",
        "desc": "训练态随机丢弃，推理态自动关闭。0 参数。",
        "inputs": [{"id": "in", "label": "in", "side": "top", "required": True}],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [{"key": "p", "label": "丢弃概率 p", "type": "number", "step": 0.05, "default": 0.1}],
    },
    "conv1d_seq": {
        "label": "时序卷积 Conv1D",
        "category": "transform", "color": "#2dd4bf",
        "desc": "沿序列维做 1D 卷积（自动对称补零保持长度=ceil(L/stride)），可搭 TCN / 卷积混合块 / 自定义块。",
        "inputs": [{"id": "in", "label": "in", "side": "top", "required": True}],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "out_dim", "label": "输出通道数 (留空=输入维度)", "type": "number", "nullable": True, "default": None},
            {"key": "kernel_size", "label": "卷积核大小 k", "type": "number", "default": 3},
            {"key": "stride", "label": "步长 stride (1=不变长, 2=减半)", "type": "number", "default": 1},
            {"key": "dilation", "label": "膨胀率 dilation", "type": "number", "default": 1},
            {"key": "bias", "label": "使用偏置 bias", "type": "boolean", "default": True},
            {"key": "activation", "label": "卷积后激活", "type": "select", "default": "silu", "options": [
                {"value": "silu", "label": "SiLU"}, {"value": "gelu", "label": "GELU"},
                {"value": "relu", "label": "ReLU"}, {"value": "tanh", "label": "Tanh"}, {"value": "none", "label": "无"},
            ]},
        ],
    },
    "binary_op": {
        "label": "二元运算 / 矩阵乘",
        "category": "fusion", "color": "#4ade80",
        "desc": "两路张量做 add / mul / sub / matmul（矩阵乘默认转置 b 的最后两维，可直接算 Q·Kᵀ）。形状由真实张量试算推导。",
        "inputs": [
            {"id": "a", "label": "a (左操作数)", "side": "top", "required": True},
            {"id": "b", "label": "b (右操作数)", "side": "left", "required": True},
        ],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "op", "label": "运算类型", "type": "select", "default": "mul", "options": [
                {"value": "mul", "label": "逐元素相乘 a * b (门控常用)"},
                {"value": "add", "label": "逐元素相加 a + b"},
                {"value": "sub", "label": "相减 a - b"},
                {"value": "matmul", "label": "矩阵乘 a @ b (注意最后两维)"},
                {"value": "div", "label": "相除 a / b"},
            ]},
            {"key": "transpose_b", "label": "matmul 时转置 b 最后两维 (Q·Kᵀ 推荐)", "type": "boolean", "default": True},
        ],
    },
    "expr_node": {
        "label": "自定义张量表达式 (图形化编程)",
        "category": "fusion", "color": "#e879f9",
        "desc": "用 Python 张量表达式自由组合 a/b/c 与系数 p0..p2。例: a + p0 * torch.tanh(b)；支持 cat/matmul/einsum/slice 等白名单算子。",
        "inputs": [
            {"id": "a", "label": "a (x 别名, 主输入)", "side": "top", "required": True},
            {"id": "b", "label": "b (y 别名, 可选支路)", "side": "left", "required": False},
            {"id": "c", "label": "c (可选第3路)", "side": "left", "required": False},
        ],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "expr", "label": "张量表达式", "type": "text", "default": "a", "hint": "示例: a + p0 * b · a * torch.sigmoid(b) · torch.cat([a, b], dim=-1) · x + p0 * torch.tanh(y)（b/c 需连线后使用）"},
            {"key": "p0", "label": "标量系数 p0", "type": "number", "step": 0.05, "default": 0.0},
            {"key": "p1", "label": "标量系数 p1", "type": "number", "step": 0.05, "default": 0.0},
            {"key": "p2", "label": "标量系数 p2", "type": "number", "step": 0.05, "default": 0.0},
        ],
    },
})



# 中层块、循环块接口与扩散专用积木
NODE_SPECS.update({
    "matrix_block": {
        "label": "矩阵权重块 (宽度可调 Linear/SwiGLU)",
        "category": "backbone", "color": "#60a5fa",
        "desc": "中层矩阵块：Linear→激活→Linear 或 SwiGLU 三矩阵（gate/up/down）。可独立设输入/中间/输出宽度与残差连接，hidden 端口支持多线并联。",
        "inputs": [{"id": "hidden", "label": "hidden (可接多条入线)", "side": "top", "required": True}],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "mode", "label": "矩阵结构模式", "type": "select", "default": "mlp", "options": [
                {"value": "mlp", "label": "两层矩阵 MLP: Linear→Act→Linear"},
                {"value": "gated", "label": "门控三矩阵 SwiGLU: gate/up→相乘→down"},
            ]},
            {"key": "out_dim", "label": "输出宽度 D_out (留空=输入宽)", "type": "number", "nullable": True, "default": None},
            {"key": "inner_dim", "label": "中间宽度 D_mid (留空=按膨胀比)", "type": "number", "nullable": True, "default": None},
            {"key": "expand_ratio", "label": "膨胀比 (inner_dim 留空时生效)", "type": "number", "step": 0.5, "default": 2.0},
            {"key": "act", "label": "激活函数", "type": "select", "default": "silu", "options": [
                {"value": "silu", "label": "SiLU"}, {"value": "gelu", "label": "GELU"},
                {"value": "relu", "label": "ReLU"}, {"value": "tanh", "label": "Tanh"},
            ]},
            {"key": "residual", "label": "残差连接 (宽度不同时自动投影)", "type": "boolean", "default": True},
            {"key": "pre_norm", "label": "块前 RMSNorm", "type": "boolean", "default": True},
            {"key": "dropout", "label": "Dropout", "type": "number", "step": 0.05, "default": 0.0},
            {"key": "fusion_mode", "label": "多路输入融合方式", "type": "select", "options": FUSION_MODE_OPTIONS, "default": "sum"},
        ],
    },
    "loop_in": {
        "label": "循环体输入接口 (loop_in)", "category": "backbone", "color": "#f59e0b",
        "desc": "循环迭代体内部入口：接收每次迭代传入的 hidden 张量。",
        "inputs": [], "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [{"key": "dim", "label": "接口维度", "type": "number", "nullable": True, "default": None}],
    },
    "loop_out": {
        "label": "循环体输出接口 (loop_out)", "category": "backbone", "color": "#f59e0b",
        "desc": "循环迭代体内部出口：每次迭代的输出由此传给下一次迭代。",
        "inputs": [{"id": "hidden", "label": "hidden", "side": "top", "required": True}],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}], "params": [],
    },
    "loop_block": {
        "label": "循环迭代块 (Looped Block · LoopLM 式)",
        "category": "backbone", "color": "#f59e0b",
        "desc": "把内部一段子图循环执行 T 次：可共享同一组权重（Universal Transformer / LoopLM 式）或每步独立权重；可叠加步序正弦编码。外部只画一条前向连线。",
        "inputs": [{"id": "hidden", "label": "hidden", "side": "top", "required": True}],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "loop_count", "label": "循环迭代次数 T", "type": "number", "default": 4},
            {"key": "share_weights", "label": "共享权重循环 (同一子模块跑 T 次)", "type": "boolean", "default": True},
            {"key": "add_step_embed", "label": "加步序位置编码 (共享权重时推荐)", "type": "boolean", "default": True},
        ],
    },
    "nnt_block": {
        "label": "NNT 单元网络块 (Neural Network of Transformers)",
        "category": "backbone", "color": "#fb923c",
        "desc": "名古屋大学 NNT：rows×cols 个 Transformer 单元网格，每个单元保留独立 token 状态，迭代 passes 轮；每轮底部注入输入，单元汇总自身/下层/通道消息后过共享(或独立)块并做无参数 RMS 重缩放，顶层取平均。对应 Hamdi & Sasano 2026。",
        "inputs": [{"id": "hidden", "label": "hidden (嵌入输入 x)", "side": "top", "required": True}],
        "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
        "params": [
            {"key": "hidden_size", "label": "隐藏宽度 D (留空跟随输入)", "type": "number", "nullable": True, "default": None},
            {"key": "grid_rows", "label": "网格层数 rows (论文主模型 8)", "type": "number", "default": 4},
            {"key": "grid_cols", "label": "每层单元数 cols (论文主模型 8)", "type": "number", "default": 4},
            {"key": "passes", "label": "同步迭代轮数 passes P (需 ≥ 层数，论文 12)", "type": "number", "default": 8},
            {"key": "num_heads", "label": "单元内注意力头数", "type": "number", "default": 4},
            {"key": "head_dim", "label": "每头维度 head_dim (留空=D/heads)", "type": "number", "nullable": True, "default": None},
            {"key": "cell_inter_dim", "label": "单元 GELU MLP 中间维 (留空=4D)", "type": "number", "nullable": True, "default": None},
            {"key": "share_weights", "label": "所有单元共享同一个 Transformer 块", "type": "boolean", "default": True},
            {"key": "channel_mode", "label": "单元间通信通道模式", "type": "select", "default": "subspace", "options": [
                {"value": "subspace", "label": "通信子空间 (缩放拷贝 + 秩一修正，论文主模型)"},
                {"value": "attention", "label": "同位置注意力通道 (论文对照组)"},
                {"value": "none", "label": "无跨单元通道 (仅自身+下层，消融)"},
            ]},
            {"key": "rank", "label": "秩一修正的秩 r (论文 r=1)", "type": "number", "default": 1},
            {"key": "origin_layer_id", "label": "继承源权重层号 origin_layer_id (留空=新层)", "type": "number", "nullable": True, "default": None},
        ],
    },
    "input_latent": {
        "label": "输入源 · 连续潜变量/噪声 z_t", "category": "input", "color": "#38bdf8",
        "desc": "扩散/连续序列模型的输入噪声 latent z_t（默认取 forward(latents=...)）。",
        "inputs": [{"id": "in", "label": "z_t (可选, 默认 latents)", "side": "left", "required": False}],
        "outputs": [{"id": "out", "label": "z_t", "side": "bottom"}],
        "params": [{"key": "latent_channels", "label": "潜变量通道数 C", "type": "number", "default": 64}],
    },
    "timestep_embed": {
        "label": "时间步/条件嵌入 (t → 条件向量)",
        "category": "input", "color": "#c084fc",
        "desc": "把扩散步 t 或循环步 idx 编码为正弦特征再过两层 MLP 输出 [B, 1, D]，可经残差相加或表达式广播注入主干。",
        "inputs": [], "outputs": [{"id": "out", "label": "cond_vec", "side": "bottom"}],
        "params": [
            {"key": "out_dim", "label": "输出条件维度 D (留空=全局)", "type": "number", "nullable": True, "default": None},
            {"key": "mlp_hidden", "label": "MLP 隐藏宽 (留空=输出维度)", "type": "number", "nullable": True, "default": None},
            {"key": "use_loop_step", "label": "使用循环步序号 (在循环块内按第几步编码)", "type": "boolean", "default": False},
        ],
    },
    "noise_pred_head": {
        "label": "噪声预测头 (扩散 ε 预测)",
        "category": "head", "color": "#f472b6",
        "desc": "把隐藏状态映射回噪声/潜变量通道维，forward 传入 noise_target 时自动计算 MSE 去噪损失。配合 input_latent + 双向注意力 + timestep_embed。",
        "inputs": [{"id": "hidden", "label": "hidden", "side": "top", "required": True}],
        "outputs": [{"id": "out", "label": "noise_pred", "side": "bottom"}],
        "params": [{"key": "out_channels", "label": "输出噪声通道数 (留空=输入维)", "type": "number", "nullable": True, "default": None}],
    },
})


def matrix_block_dims(params, m_in_dim, g):
    d_in = int(m_in_dim or g.get("hidden_size") or 512)
    d_out = num(params.get("out_dim"), 0) if params.get("out_dim") not in (None, "") else d_in
    if params.get("inner_dim") not in (None, ""):
        d_mid = num(params.get("inner_dim"), 0)
    else:
        ratio = flt(params.get("expand_ratio"), 2.0)
        d_mid = max(1, int(round(d_in * ratio)))
    return d_in, d_mid, max(1, d_out)


def nnt_block_dims(params, d_in, g):
    d_in = max(2, int(d_in or g.get("hidden_size") or 512))
    p = params or {}
    d = num(p.get("hidden_size"), d_in) if p.get("hidden_size") not in (None, "") else d_in
    rows = max(1, min(num(p.get("grid_rows"), 4), 16))
    cols = max(1, min(num(p.get("grid_cols"), 4), 16))
    N = rows * cols
    passes = max(1, min(num(p.get("passes"), 8), 64))
    h = max(1, min(num(p.get("num_heads"), 4), 32))
    raw_hd = p.get("head_dim") if p.get("head_dim") not in (None, "") else (d // max(h, 1))
    hd = max(2, (max(2, num(raw_hd, max(2, d // h))) // 2) * 2)
    inter = num(p.get("cell_inter_dim"), 4 * d) if p.get("cell_inter_dim") not in (None, "") else 4 * d
    inter = max(1, inter)
    share = p.get("share_weights") is not False
    cm = p.get("channel_mode") or "subspace"
    if cm not in ("subspace", "attention", "none"):
        cm = "subspace"
    rank = max(1, min(num(p.get("rank"), 1), 16))
    return {"d": d, "d_in": d_in, "rows": rows, "cols": cols, "N": N, "passes": passes,
            "h": h, "hd": hd, "inter": inter, "share": share, "channel_mode": cm, "rank": rank}


def nnt_channel_pairs(rows, cols):
    """返回缩放拷贝有向对列表与秩一修正有向对列表，元素均为 (sender_i, receiver_j)，顺序确定。"""
    N = rows * cols
    sc_pairs = []
    rk_pairs = []
    for j in range(N):
        rj, cj = divmod(j, cols)
        below_j = (j - cols) if rj > 0 else -1
        for i in range(N):
            ri = i // cols
            if i != j and i != below_j:
                sc_pairs.append((i, j))
            if i != j and abs(ri - rj) <= 1:
                rk_pairs.append((i, j))
    return sc_pairs, rk_pairs


def nnt_cell_params(d, h, hd, inter):
    attn = d * h * hd * 4  # q, k, v, o 无偏置 Linear（MHA: kvh=h）
    norms = 2 * d
    mlp = 2 * d * inter     # GELU MLP 两层无偏置
    return attn + norms + mlp


def nnt_block_param_calc(params, m_in_dim, g):
    nd = nnt_block_dims(params, m_in_dim, g)
    d, N, cols = nd["d"], nd["N"], nd["cols"]
    cell_p = nnt_cell_params(d, nd["h"], nd["hd"], nd["inter"])
    blocks_p = cell_p * (1 if nd["share"] else N)
    rec_p = N + (N - cols)  # self_w (N) + below_w (N - cols)
    cm = nd["channel_mode"]
    extra_c = {"K_sc": 0, "K_rk": 0}
    if cm == "subspace":
        sc_pairs, rk_pairs = nnt_channel_pairs(nd["rows"], nd["cols"])
        k_sc, k_rk = len(sc_pairs), len(rk_pairs)
        chan_p = k_sc + 2 * k_rk * d * nd["rank"]
        extra_c.update({"K_sc": k_sc, "K_rk": k_rk})
    elif cm == "attention":
        chan_p = 4 * d * d
    else:
        chan_p = 0
    in_p = d * nd["d_in"] if nd["d_in"] != d else 0
    out_p = d
    total = blocks_p + rec_p + chan_p + in_p + out_p
    active = cell_p * N * nd["passes"]
    return total, active, dict(nd, cell_params=cell_p, **extra_c)


def matrix_block_params(params, m_in_dim, g):
    d_in, d_mid, d_out = matrix_block_dims(params, m_in_dim, g)
    mode = params.get("mode") or "mlp"
    pre_norm = params.get("pre_norm") is not False
    residual = params.get("residual") is not False
    norm_p = d_in if pre_norm else 0
    if mode == "gated":
        body_p = 2 * d_in * d_mid + d_mid * d_out
    else:
        body_p = d_in * d_mid + d_mid * d_out
    skip_p = (d_in * d_out) if (residual and d_in != d_out) else 0
    return norm_p + body_p + skip_p


def timestep_params(params, g):
    d = num(pval(params, "out_dim", g, g["hidden_size"]), g["hidden_size"])
    h = num(params.get("mlp_hidden"), 0) if params.get("mlp_hidden") not in (None, "") else d
    return (128 * h + h) + (h * d + d)


def default_loop_inner_graph(d=None):
    dd = d or 512
    ig = {
        "name": "默认循环体",
        "globals": dict(DEFAULT_GLOBALS, hidden_size=dd),
        "nodes": [
            {"id": "_in", "type": "loop_in", "name": "循环输入", "x": 500, "y": 0, "params": {"dim": dd}},
            {"id": "body_blk", "type": "transformer_block", "name": "循环体主干层", "x": 500, "y": 140, "params": dict(default_params("transformer_block"), ffn_type="dense", hidden_size=None, origin_layer_id=0, use_qk_norm=False, swiglu_clamp=False)},
            {"id": "_out", "type": "loop_out", "name": "循环输出", "x": 500, "y": 300, "params": {}},
        ],
        "edges": [
            {"id": "li_1", "source": "_in", "sourcePort": "out", "target": "body_blk", "targetPort": "hidden"},
            {"id": "li_2", "source": "body_blk", "sourcePort": "out", "target": "_out", "targetPort": "hidden"},
        ],
    }
    return ig


NODE_SPECS["delta_block"] = {
    "label": "线性循环层 Gated DeltaNet (无FFN)",
    "category": "backbone", "color": "#2dd4bf",
    "desc": "Gated DeltaNet 风格门控 Delta 线性循环注意力（自带残差，无 FFN）。固定大小矩阵状态 S，适合与 Softmax 层混排成混合架构（参考 BabyLM Gated DeltaNet 对比思路）。纯 PyTorch 参考实现，无外部核依赖。",
    "inputs": [{"id": "hidden", "label": "hidden", "side": "top", "required": True}],
    "outputs": [{"id": "out", "label": "out", "side": "bottom"}],
    "params": [
        {"key": "hidden_size", "label": "隐藏维度 D (留空跟随输入)", "type": "number", "nullable": True, "default": None},
        {"key": "num_heads", "label": "循环头数 heads", "type": "number", "nullable": True, "default": 4},
        {"key": "head_dim", "label": "每头 K/Q/V 维度", "type": "number", "nullable": True, "default": None},
        {"key": "residual", "label": "残差连接", "type": "boolean", "default": True},
    ],
}


def delta_block_params(p, in_d, g):
    d = num(p.get("hidden_size"), 0) if p.get("hidden_size") not in (None, "") else int(in_d or g.get("hidden_size", 512))
    h = num(p.get("num_heads"), 4) if p.get("num_heads") not in (None, "") else 4
    hd = num(p.get("head_dim"), 0) if p.get("head_dim") not in (None, "") else max(1, d // max(1, h))
    # q/k/v/gate 四个 d→inner 投影 + beta/decay 两个 d→h 投影 + o_proj (inner→d) + norm(D)，全部 bias=False
    inner = h * hd
    return (d * inner) * 4 + (d * h) * 2 + (inner * d) + d


def default_globals(overrides=None):
    g = dict(DEFAULT_GLOBALS)
    if overrides:
        g.update(overrides)
    return g


def default_params(node_type, g=None):
    g = g or DEFAULT_GLOBALS
    spec = NODE_SPECS[node_type]
    out = {}
    for field in spec["params"]:
        v = field.get("default")
        out[field["key"]] = v
    return out


def create_node(node_type, node_id, x=0, y=0, name=None, params=None, g=None):
    p = default_params(node_type, g)
    if params:
        p.update(params)
    if node_type == "loop_block" and not p.get("inner_graph"):
        p["inner_graph"] = default_loop_inner_graph(None)
    spec = NODE_SPECS[node_type]
    return {
        "id": node_id,
        "type": node_type,
        "name": name or spec["label"],
        "x": float(x),
        "y": float(y),
        "params": p,
    }


def pval(params, key, g, default=None):
    v = params.get(key)
    if v is None or v == "":
        gv = g.get(key)
        if gv is not None and gv != "":
            return gv
        return default
    return v


def num(v, default=0, cast=int):
    if v is None or v == "":
        return cast(default)
    try:
        return cast(float(v))
    except (TypeError, ValueError):
        return cast(default)


def flt(v, default=0.0):
    if v is None or v == "":
        return float(default)
    try:
        return float(v)
    except (TypeError, ValueError):
        return float(default)


def linear_params(din, dout, bias=False):
    return din * dout + (dout if bias else 0)


def enc_block_params(e_dim, mlp_ratio=4.0):
    mlp_e = int(e_dim * mlp_ratio)
    return (
        2 * e_dim + 2 * e_dim
        + linear_params(e_dim, 3 * e_dim, True)
        + linear_params(e_dim, e_dim, True)
        + linear_params(e_dim, mlp_e, True)
        + linear_params(mlp_e, e_dim, True)
    )


def cross_attn_params(d, d_ctx):
    return d + d_ctx + linear_params(d, d, False) + linear_params(d_ctx, d, False) * 2 + linear_params(d, d, False) + 1


def block_spec_params(params, g):
    d = num(pval(params, "hidden_size", g, g["hidden_size"]))
    ffn_type = params.get("ffn_type") or "moe"
    h = num(pval(params, "num_attention_heads", g, 16))
    kvh = num(pval(params, "num_key_value_heads", g, h))
    hd = num(pval(params, "head_dim", g, None) or (d // max(h, 1)))
    inter = num(pval(params, "intermediate_size", g, 4096))
    e = num(pval(params, "num_experts", g, 8))
    k = num(pval(params, "num_experts_per_tok", g, 2))
    mi = num(pval(params, "moe_intermediate_size", g, inter))
    ns = num(pval(params, "n_shared_experts", g, 0))
    raw_si = params.get("shared_expert_intermediate_size")
    if raw_si not in (None, ""):
        si = num(raw_si, default=mi)
    elif g.get("shared_expert_intermediate_size") not in (None, ""):
        si = num(g.get("shared_expert_intermediate_size"), default=mi)
    else:
        si = mi
    qk_norm = params.get("use_qk_norm")
    if qk_norm is None:
        qk_norm = True
    use_qk = bool(qk_norm)
    return {
        "d": d, "ffn_type": ffn_type, "h": h, "kvh": kvh, "hd": hd,
        "inter": inter, "e": e, "k": k, "mi": mi, "ns": ns, "si": si,
        "use_qk_norm": use_qk,
    }


def transformer_params_calc(params, g, ctx_dim=None):
    bp = block_spec_params(params, g)
    d, h, kvh, hd = bp["d"], bp["h"], bp["kvh"], bp["hd"]
    attn = linear_params(d, h * hd) + 2 * linear_params(d, kvh * hd) + linear_params(h * hd, d)
    if bp["use_qk_norm"]:
        attn += 2 * hd
    norms = d if bp["ffn_type"] == "none" else 2 * d
    expert_ffn = 3 * d * bp["mi"]
    shared_ffn = bp["ns"] * (3 * d * bp["si"])
    if bp["ffn_type"] == "none":
        mlp_total = 0
        mlp_active = 0
    elif bp["ffn_type"] == "dense":
        mlp_total = 3 * d * bp["inter"]
        mlp_active = mlp_total
    elif bp["ffn_type"] == "hash_moe":
        mlp_total = bp["e"] * expert_ffn + shared_ffn
        mlp_active = expert_ffn + shared_ffn
    else:
        mlp_total = linear_params(d, bp["e"]) + bp["e"] * expert_ffn + shared_ffn
        mlp_active = linear_params(d, bp["e"]) + max(1, min(bp["k"], max(bp["e"], 1))) * expert_ffn + shared_ffn
    cross = cross_attn_params(d, ctx_dim) if ctx_dim is not None else 0
    return {
        "total": attn + norms + mlp_total + cross,
        "active": attn + norms + mlp_active + cross,
        "attn": attn, "mlp_total": mlp_total, "mlp_active": mlp_active, "cross": cross,
    }


def encoder_params_calc(ntype, params, g):
    out_dim = num(pval(params, "projector_out", g, g["hidden_size"]))
    if ntype == "vision_encoder":
        e = num(params.get("embed_dim"), 384)
        p = num(params.get("patch_size"), 16)
        img = num(params.get("img_size"), 224)
        depth = num(params.get("depth"), 6)
        heads = num(params.get("num_heads"), 6)
        include_cls = bool(params.get("include_cls", False))
        npatch = max(1, (img // max(p, 1)) ** 2)
        npos = npatch + (1 if include_cls else 0)
        proj_h = num(params.get("proj_hidden"), 0) if params.get("proj_hidden") not in (None, "") else 2 * e
        patch_params = linear_params(3 * p * p, e, True)  # Conv2d 参数等价
        pos_params = npos * e + (e if include_cls else 0)
        trunk = patch_params + pos_params + depth * enc_block_params(e, 4.0) + 2 * e
        proj = linear_params(e, proj_h, True) + linear_params(proj_h, out_dim, True)
        seq_tokens = npos
    else:
        e = num(params.get("d_model"), 384)
        n_mels = num(params.get("n_mels"), 80)
        stride = max(1, num(params.get("downsample"), 4))
        frames = num(params.get("audio_frames"), 1500)
        depth = num(params.get("depth"), 4)
        heads = num(params.get("num_heads"), 6)
        proj_h = num(params.get("proj_hidden"), 0) if params.get("proj_hidden") not in (None, "") else 2 * e
        conv_params = e * n_mels * 3 + e
        trunk = conv_params + 2 * e + depth * enc_block_params(e, 4.0) + 2 * e
        proj = linear_params(e, proj_h, True) + linear_params(proj_h, out_dim, True)
        seq_tokens = (frames + stride - 1) // stride
    freeze = bool(params.get("freeze_encoder", ntype == "vision_encoder"))
    if freeze:
        trainable = proj
        total = trunk + proj
    else:
        trainable = trunk + proj
        total = trainable
    return {
        "total": total, "trainable": trainable, "trunk": trunk, "proj": proj,
        "out_dim": out_dim, "seq_tokens": seq_tokens, "embed_dim": e,
    }


def meta(kind, dim, seq=None, modality="text", prefix_len=0, suffix_len=0, label=None):
    return {
        "kind": kind, "dim": int(dim or 0), "seq": seq,
        "modality": modality, "prefix_len": int(prefix_len or 0), "suffix_len": int(suffix_len or 0),
        "label": label,
    }


def meta_shape_str(m):
    if not m:
        return "?"
    if m.get("label") and m.get("kind") in ("ids", "image", "mel", "latent", "noise") or (m.get("label") and str(m["label"]).startswith("[B, 1,")):
        return m["label"]
    if m["kind"] == "vector":
        return f"[B, {m['dim']}]"
    if m["kind"] == "ids":
        return "[B, L] (ids)"
    if m["kind"] == "logits":
        return f"[B, L_text, {m['dim']}]"
    if m["kind"] == "motion":
        return f"[B, L, {m['dim']}]"
    seq = m.get("seq")
    seq_s = str(seq) if seq else "L"
    return f"[B, {seq_s}, {m['dim']}]"



# ---------- 安全张量表达式 AST 白名单与试算形状推导 ----------
_TORCH_FUNCS = {
    "sin", "cos", "tan", "tanh", "sigmoid", "exp", "log", "log1p", "sqrt", "rsqrt", "abs",
    "floor", "ceil", "round", "sign", "neg", "clamp", "cat", "concat", "stack", "matmul", "bmm",
    "einsum", "where", "minimum", "maximum", "mean", "sum", "pow", "square", "softmax",
    "log_softmax", "gelu", "silu", "relu", "leaky_relu", "prelu", "hardtanh", "norm", "flatten",
    "unsqueeze", "squeeze", "transpose", "permute", "reshape", "zeros_like", "ones_like", "roll", "chunk", "flip",
}
_F_FUNCS = {"gelu", "silu", "relu", "leaky_relu", "tanh", "sigmoid", "softmax", "log_softmax", "interpolate", "pad", "normalize", "dropout", "linear"}
_TENSOR_METHODS = {
    "view", "reshape", "transpose", "permute", "unsqueeze", "squeeze", "flatten", "contiguous",
    "mean", "sum", "norm", "float", "half", "bfloat16", "t", "clone", "expand", "repeat", "roll", "abs", "pow", "sqrt", "rsqrt", "exp",
}
_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.MatMult)
_ALLOWED_UNARY = (ast.UAdd, ast.USub)
_ALLOWED_CMP = (ast.Lt, ast.Gt, ast.LtE, ast.GtE, ast.Eq, ast.NotEq)
_BARE_FUNCS = {
    "sin": torch.sin, "cos": torch.cos, "tan": torch.tan, "tanh": torch.tanh, "sigmoid": torch.sigmoid,
    "exp": torch.exp, "sqrt": torch.sqrt, "rsqrt": torch.rsqrt, "abs": torch.abs, "softmax": torch.softmax,
    "gelu": F.gelu, "silu": F.silu, "relu": F.relu, "clamp": torch.clamp, "cat": torch.cat, "stack": torch.stack,
    "matmul": torch.matmul, "einsum": torch.einsum, "where": torch.where, "minimum": torch.minimum, "maximum": torch.maximum,
}
_EXPR_CACHE = {}


def compile_tensor_expr(expr_str):
    expr_str = (expr_str or "a").strip()
    if not expr_str:
        raise ValueError("表达式不能为空（例如写 a）")
    if expr_str in _EXPR_CACHE:
        return _EXPR_CACHE[expr_str]
    tree = ast.parse(expr_str, mode="eval")

    def check(node):
        if isinstance(node, ast.Expression):
            return check(node.body)
        if isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise ValueError(f"不支持的运算符: {type(node.op).__name__}")
            check(node.left); check(node.right)
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARY):
                raise ValueError(f"不支持的一元运算符: {type(node.op).__name__}")
            check(node.operand)
        elif isinstance(node, ast.Compare):
            if not all(isinstance(op, _ALLOWED_CMP) for op in node.ops):
                raise ValueError("比较运算符仅支持 <, >, <=, >=, ==, !=")
            check(node.left)
            for c in node.comparators:
                check(c)
        elif isinstance(node, ast.Name):
            if node.id.startswith("_"):
                raise ValueError("变量名不允许以 _ 开头")
            allowed_names = set(["a", "b", "c", "x", "y", "p0", "p1", "p2", "torch", "F", "math"]) | set(_BARE_FUNCS.keys())
            if node.id not in allowed_names:
                raise ValueError(f"未识别的名字 '{node.id}'（可用输入 a/b/c、别名 x/y、系数 p0..p2、torch/F/math）")
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, str):
                if len(node.value) > 200 or any(ch not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789,->._ " for ch in node.value):
                    raise ValueError("字符串常量仅允许用于 einsum 等简短下标描述")
            elif not isinstance(node.value, (int, float, bool, type(None), type(Ellipsis))):
                raise ValueError(f"不支持的常量类型: {type(node.value).__name__}")
        elif isinstance(node, (ast.Tuple, ast.List)):
            for e in node.elts:
                check(e)
        elif isinstance(node, ast.Slice):
            if node.lower: check(node.lower)
            if node.upper: check(node.upper)
            if node.step: check(node.step)
        elif isinstance(node, ast.Subscript):
            check(node.value)
            check(node.slice)
        elif isinstance(node, ast.Attribute):
            attr = node.attr
            if attr.startswith("_"):
                raise ValueError(f"不允许访问私有/特殊属性: {attr}")
            if isinstance(node.value, ast.Name) and node.value.id == "torch":
                if attr not in _TORCH_FUNCS:
                    raise ValueError(f"torch.{attr} 不在允许算子列表中")
            elif isinstance(node.value, ast.Name) and node.value.id == "F":
                if attr not in _F_FUNCS:
                    raise ValueError(f"F.{attr} 不在允许算子列表中")
            elif isinstance(node.value, ast.Name) and node.value.id == "math":
                if attr not in ("pi", "e", "sqrt", "exp", "log", "sin", "cos"):
                    raise ValueError(f"math.{attr} 不在允许列表中")
            else:
                if attr not in _TENSOR_METHODS:
                    raise ValueError(f"不允许的张量方法 .{attr}()")
                check(node.value)
        elif isinstance(node, ast.Call):
            # 函数名必须先通过 check（检查白名单），禁止在任意对象上乱调
            if isinstance(node.func, ast.Name) and node.func.id not in _BARE_FUNCS:
                raise ValueError(f"不允许直接调用函数 {node.func.id}()")
            if isinstance(node.func, ast.Attribute):
                attr = node.func.attr
                if isinstance(node.func.value, ast.Name) and node.func.value.id in ("torch", "F"):
                    check(node.func.value)
                    if node.func.value.id == "torch" and attr not in _TORCH_FUNCS:
                        raise ValueError(f"torch.{attr} 不在允许算子列表中")
                    if node.func.value.id == "F" and attr not in _F_FUNCS:
                        raise ValueError(f"F.{attr} 不在允许算子列表中")
                elif attr in _TENSOR_METHODS:
                    check(node.func.value)
                else:
                    raise ValueError(f"不允许的方法调用 .{attr}()")
            else:
                raise ValueError("仅支持调用白名单函数或张量方法")
            for arg in node.args:
                check(arg)
            for kw in node.keywords:
                if kw.arg is None or kw.arg.startswith("_"):
                    raise ValueError("关键字参数名不合法")
                check(kw.value)
        else:
            raise ValueError(f"表达式含不支持的结构: {type(node).__name__}（禁止导入/循环/赋值/函数定义，只用张量运算）")

    check(tree)
    code_obj = compile(tree, "<tensor_expr>", "eval")

    def runner(a, b=None, c=None, p0=0.0, p1=0.0, p2=0.0):
        ns = {
            "__builtins__": {},
            "a": a, "x": a, "p0": float(p0), "p1": float(p1), "p2": float(p2),
            "torch": torch, "F": F, "math": math,
        }
        if b is not None:
            ns["b"] = b
            ns["y"] = b
        if c is not None:
            ns["c"] = c
        full_ns = dict(_BARE_FUNCS)
        full_ns.update(ns)
        return eval(code_obj, full_ns, {})

    _EXPR_CACHE[expr_str] = runner
    return runner


def run_binary_op(op, a, b, transpose_b=True):
    if a is None or b is None:
        return None
    if op == "add":
        return a + b
    if op == "sub":
        return a - b
    if op == "div":
        return a / b
    if op == "matmul":
        bb = b.transpose(-2, -1) if transpose_b else b
        return torch.matmul(a, bb)
    return a * b


def _probe_tensor(m, fallback_dim, seq_override=None):
    d = max(1, min(int(m["dim"] or fallback_dim or 8), 65536)) if m else int(fallback_dim or 8)
    seq_m = m.get("seq") if m else None
    sq = int(seq_override) if seq_override else max(2, min(int(seq_m) if seq_m else 4, 8))
    return torch.randn((1, max(1, sq), d), dtype=torch.float32)


def probe_out_meta_from_tensor(out, ref_meta):
    if not isinstance(out, torch.Tensor):
        raise ValueError(f"输出不是张量（得到 {type(out).__name__}），请确保表达式返回单个张量")
    sh = tuple(out.shape)
    if len(sh) == 3:
        keep_meta = ref_meta is not None
        plen = int(ref_meta.get("prefix_len", 0)) if keep_meta else 0
        slen = int(ref_meta.get("suffix_len", 0)) if keep_meta else 0
        return meta("hidden", sh[-1], None, ref_meta.get("modality", "text") if keep_meta else "mixed", plen, slen)
    if len(sh) == 2:
        return meta("vector", sh[-1], None, "control", 0, 0)
    if len(sh) == 4:
        mm = meta("context", sh[-1], sh[2], "mixed", 0, 0)
        mm["label"] = f"[B, {sh[1]}, L, {sh[-1]}]"
        mm["kind"] = "hidden4d"
        return mm
    raise ValueError(f"暂不支持 {len(sh)} 维输出形状 {sh}（建议通过 squeeze/flatten 保持 3 维 [B,L,D]）")


def analyze_graph(graph):
    g = default_globals(graph.get("globals"))
    raw_nodes = graph.get("nodes") or []
    raw_edges = graph.get("edges") or []
    nodes = {n["id"]: n for n in raw_nodes}
    edges = {e["id"]: e for e in raw_edges if e.get("source") in nodes and e.get("target") in nodes}

    issues = []
    # 重复端口单输入校验：hidden/in/main/a/hidden 等单输入端口只允许一条入边
    incoming = {}
    outgoing = {}
    for nid in nodes:
        incoming[nid] = []
        outgoing[nid] = []
    spec_in = {}
    for ntype, spec in NODE_SPECS.items():
        spec_in[ntype] = {p["id"]: p for p in spec["inputs"]}

    for eid, e in edges.items():
        s, t = e["source"], e["target"]
        sp, tp = e.get("sourcePort", "out"), e.get("targetPort", "hidden")
        e["sourcePort"], e["targetPort"] = sp, tp
        if sp not in {p["id"] for p in NODE_SPECS[nodes[s]["type"]]["outputs"]}:
            issues.append({"level": "error", "node_id": s, "edge_id": eid, "message": f"源端口 {sp} 不存在"})
            continue
        tp_spec = spec_in[nodes[t]["type"]].get(tp)
        if tp_spec is None:
            issues.append({"level": "error", "node_id": t, "edge_id": eid, "message": f"目标端口 {tp} 不存在"})
            continue
        incoming[t].append(eid)
        outgoing[s].append(eid)
        if tp_spec.get("required", True) is False and tp in ("pixels", "mel", "ids"):
            pass
        # 单输入端口去重检查（多输入融合端口允许多根线并联/跳连）
        same_port = [x for x in incoming[t] if edges[x]["targetPort"] == tp]
        if len(same_port) > 1 and (nodes[t]["type"], tp) not in MULTI_INPUT_PORTS:
            issues.append({"level": "error", "node_id": t, "edge_id": eid, "message": f"输入端口「{tp_spec['label']}」只能连接一条线，当前有 {len(same_port)} 条"})

    # 拓扑排序 (Kahn)
    indeg = {nid: 0 for nid in nodes}
    adj = {nid: [] for nid in nodes}
    for eid, e in edges.items():
        if e["source"] in nodes and e["target"] in nodes and e["sourcePort"] in {p["id"] for p in NODE_SPECS[nodes[e["source"]]["type"]]["outputs"]} and e["targetPort"] in spec_in[nodes[e["target"]]["type"]]:
            # 只在有效端口方向时计一次 (即使多入边报错也计入度，死循环仍能被捕获)
            indeg[e["target"]] += 1
            adj[e["source"]].append((e["target"], eid))

    # 按画布 y 坐标作为拓扑平局参考，保证主干顺序符合视觉直觉
    q = deque(sorted([nid for nid, d in indeg.items() if d == 0], key=lambda x: (nodes[x].get("y", 0), x)))
    order = []
    while q:
        u = q.popleft()
        order.append(u)
        for v, _ in sorted(adj[u], key=lambda item: (nodes[item[0]].get("y", 0), item[0])):
            indeg[v] -= 1
            if indeg[v] == 0:
                q.append(v)
    if len(order) != len(nodes):
        cyclic = [nid for nid, d in indeg.items() if d > 0]
        issues.append({"level": "error", "node_id": cyclic[0] if cyclic else None, "edge_id": None, "message": "连接图中存在环路（循环依赖），无法确定执行顺序"})
        for nid in nodes:
            if nid not in order:
                order.append(nid)

    out_meta = {nid: {} for nid in nodes}
    node_stats = {nid: {"params_total": 0, "params_trainable": 0, "active_params": 0, "extra": {}} for nid in nodes}
    exec_block_ids = [nid for nid in order if nodes[nid]["type"] == "transformer_block"]
    exec_index_of = {nid: i for i, nid in enumerate(exec_block_ids)}

    # 确定最终 model.norm：lm_head 直接输入来源的 rms_norm
    final_norm_id = None
    lm_nodes = [nid for nid in order if nodes[nid]["type"] == "lm_head"]
    for lnid in lm_nodes:
        for eid in incoming[lnid]:
            s = edges[eid]["source"]
            if nodes[s]["type"] == "rms_norm":
                final_norm_id = s
    if final_norm_id is None:
        norms = [nid for nid in order if nodes[nid]["type"] == "rms_norm"]
        if norms:
            final_norm_id = norms[-1]

    fusion_plans = {}

    def first_in(nid, port):
        for eid in incoming[nid]:
            if edges[eid]["targetPort"] == port:
                return out_meta[edges[eid]["source"]].get(edges[eid]["sourcePort"])
        return None

    def add_fusion_plan(nid, port, kind, mode, target_dim=None):
        eids = [eid for eid in incoming[nid] if edges[eid]["targetPort"] == port]
        ms = [out_meta.get(edges[eid]["source"], {}).get(edges[eid]["sourcePort"]) for eid in eids]
        pairs = [(eid, m) for eid, m in zip(eids, ms) if m is not None]
        if not pairs:
            return 0
        eids_v = [x[0] for x in pairs]
        dims = [int(m["dim"]) for _, m in pairs]
        if kind == "ctx_concat":
            needed = len(eids_v) > 1
            out_dim = dims[0]
            p_cnt = sum(d * out_dim for d in dims if d != out_dim) if needed else 0
        else:
            out_dim = int(target_dim if target_dim is not None else dims[0])
            needed = (len(eids_v) > 1) or any(d != out_dim for d in dims)
            if not needed:
                return 0
            if mode == "concat_proj":
                p_cnt = sum(dims) * out_dim
            else:
                p_cnt = sum(d * out_dim for d in dims if d != out_dim) + (len(eids_v) if mode == "weighted" else 0)
        if not needed:
            return 0
        plan = {
            "kind": kind, "mode": mode or "sum", "out_dim": out_dim,
            "eids": eids_v,
            "inputs": [{"dim": dims[i], "plen": int(pairs[i][1].get("prefix_len", 0)), "slen": int(pairs[i][1].get("suffix_len", 0))} for i in range(len(dims))],
        }
        fusion_plans.setdefault(nid, {})[port] = plan
        return p_cnt

    for nid in order:
        n = nodes[nid]
        t = n["type"]
        p = n.get("params") or {}
        ns = node_stats[nid]
        ns["exec_index"] = exec_index_of.get(nid)
        if t == "embed_tokens":
            d = num(pval(p, "hidden_size", g, g["hidden_size"]))
            v = num(pval(p, "vocab_size", g, g["vocab_size"]))
            seq = g["seq_len"]
            out_meta[nid]["out"] = meta("hidden", d, seq, "text", 0, 0)
            params_total = d * v
            ns.update(params_total=params_total, params_trainable=params_total, active_params=0)
        elif t == "transformer_block":
            m_in = first_in(nid, "hidden")
            m_ctx = first_in(nid, "ctx")
            bp = block_spec_params(p, g)
            d = bp["d"]
            fusion_p = 0
            if m_in is None:
                for req in NODE_SPECS[t]["inputs"]:
                    if req["id"] == "hidden":
                        issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "主干输入端口 hidden 尚未连接"})
            else:
                seq = m_in["seq"]
                plen, slen, mod = m_in["prefix_len"], m_in["suffix_len"], m_in["modality"]
            if m_in is None:
                seq, plen, slen, mod = g["seq_len"], 0, 0, "text"
            fusion_p += add_fusion_plan(nid, "hidden", "mix", p.get("fusion_mode") or "sum", target_dim=d)
            fusion_p += add_fusion_plan(nid, "ctx", "ctx_concat", "ctx_concat", target_dim=None)
            if m_ctx is not None and m_ctx["dim"] <= 0:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "ctx 上下文维度非法"})
            ctx_dim = m_ctx["dim"] if m_ctx else None
            if m_ctx is not None:
                cheads = num(p.get("ctx_heads"), 8)
                if cheads <= 0 or d % cheads != 0:
                    issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"交叉注意力头数 {cheads} 不能整除隐藏维度 {d}"})
            if bp["h"] <= 0 or bp["kvh"] <= 0 or bp["h"] % bp["kvh"] != 0:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"Q 头数 {bp['h']} 必须能被 KV 头数 {bp['kvh']} 整除"})
            if bp["ffn_type"] in ("moe", "hash_moe"):
                if bp["e"] < 1 or bp["k"] < 1 or (bp["ffn_type"] == "moe" and bp["k"] > bp["e"]):
                    issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"MoE 参数不合法：专家数 {bp['e']}，top_k {bp['k']}（需满足 1 ≤ top_k ≤ E）"})
            calc = transformer_params_calc(p, g, ctx_dim)
            calc["fusion_params"] = fusion_p
            ns.update(params_total=calc["total"] + fusion_p, params_trainable=calc["total"] + fusion_p, active_params=calc["active"] + fusion_p, extra=calc)
            out_meta[nid]["out"] = meta("hidden", d, seq, mod, plen, slen)
            ns["block_bp"] = bp
        elif t == "linear_proj":
            m_in = first_in(nid, "in")
            d_out = num(p.get("out_dim"), 0)
            if d_out <= 0:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "线性投影 out_dim 必须大于 0"})
            d_in = m_in["dim"] if m_in else d_out
            if m_in is None:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "线性投影输入 in 未连接"})
            bias = bool(p.get("bias", False))
            fusion_p = add_fusion_plan(nid, "in", "mix", p.get("fusion_mode") or "sum", target_dim=d_in)
            pt = linear_params(max(d_in, 0), max(d_out, 0), bias) + fusion_p
            ns.update(params_total=pt, params_trainable=pt, active_params=pt)
            out_meta[nid]["out"] = meta(m_in["kind"] if m_in else "hidden", d_out, m_in["seq"] if m_in else None, m_in["modality"] if m_in else "text", m_in["prefix_len"] if m_in else 0, m_in["suffix_len"] if m_in else 0)
        elif t == "rms_norm":
            m_in = first_in(nid, "in")
            d = num(p.get("dim"), 0) if p.get("dim") not in (None, "") else (m_in["dim"] if m_in else 0)
            if m_in is None:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "RMSNorm 输入 in 未连接"})
            elif m_in["dim"] != d:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"RMSNorm 设定维度 {d} 与输入维度 {m_in['dim']} 不一致"})
            ns.update(params_total=max(d, 0), params_trainable=max(d, 0), active_params=max(d, 0))
            out_meta[nid]["out"] = meta(m_in["kind"] if m_in else "hidden", d, m_in["seq"] if m_in else None, m_in["modality"] if m_in else "text", m_in["prefix_len"] if m_in else 0, m_in["suffix_len"] if m_in else 0)
        elif t == "cross_attn_adapter":
            mh = first_in(nid, "hidden")
            mc = first_in(nid, "context")
            for pname, m in (("hidden", mh), ("context", mc)):
                if m is None:
                    issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"交叉注意力适配器输入 {pname} 未连接"})
            d = mh["dim"] if mh else 0
            dc = mc["dim"] if mc else 0
            heads = num(p.get("num_heads"), 8)
            if mh and (heads <= 0 or d % heads != 0):
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"交叉注意力头数 {heads} 不能整除隐藏维度 {d}"})
            fusion_p = add_fusion_plan(nid, "hidden", "mix", p.get("fusion_mode") or "sum", target_dim=d)
            fusion_p += add_fusion_plan(nid, "context", "ctx_concat", "ctx_concat", target_dim=None)
            pt = (cross_attn_params(d, dc) if mh and mc else 0) + fusion_p
            ns.update(params_total=pt, params_trainable=pt, active_params=pt)
            out_meta[nid]["out"] = meta("hidden", d, mh["seq"] if mh else None, "mixed", mh["prefix_len"] if mh else 0, mh["suffix_len"] if mh else 0)
        elif t == "merge_add":
            ma, mb = first_in(nid, "a"), first_in(nid, "b")
            auto_proj = bool(p.get("auto_project", True))
            for pname, m in (("a", ma), ("b", mb)):
                if m is None:
                    issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"残差相加输入 {pname} 未连接"})
            proj_params = 0
            if ma and mb:
                if ma["dim"] != mb["dim"]:
                    if auto_proj:
                        proj_params = linear_params(mb["dim"], ma["dim"], False)
                    else:
                        issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"残差相加维度不同：a={ma['dim']}, b={mb['dim']}（可勾选自动投影或先加线性投影）"})
                if ma.get("seq") and mb.get("seq") and ma["seq"] not in (1,) and mb["seq"] not in (1,) and ma["seq"] != mb["seq"]:
                    issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"残差相加序列长度不同：a={ma['seq']}, b={mb['seq']}（条件向量 [B,1,D] 可广播；交叉特征请用交叉注意力）"})
            ns.update(params_total=proj_params, params_trainable=proj_params, active_params=proj_params)
            da = ma["dim"] if ma else (mb["dim"] if mb else 0)
            out_meta[nid]["out"] = meta("hidden", da, ma["seq"] if ma else None, ma["modality"] if ma and mb and ma["modality"] == mb["modality"] else "mixed", ma["prefix_len"] if ma else 0, ma["suffix_len"] if ma else 0)
        elif t == "merge_concat":
            ma, mb = first_in(nid, "a"), first_in(nid, "b")
            for pname, m in (("a", ma), ("b", mb)):
                if m is None:
                    issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"通道拼接输入 {pname} 未连接"})
            da, db = (ma["dim"] if ma else 0), (mb["dim"] if mb else 0)
            if ma and mb and ma.get("seq") and mb.get("seq") and ma["seq"] != mb["seq"]:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "通道拼接要求两路序列长度一致（若要沿序列维拼接请用 Token 序列拼接注入）"})
            out_meta[nid]["out"] = meta("hidden", da + db, ma["seq"] if ma else None, "mixed")
        elif t == "token_concat_inject":
            mm, mp = first_in(nid, "main"), first_in(nid, "prefix")
            for pname, m in (("main", mm), ("prefix", mp)):
                if m is None:
                    issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"Token 拼接注入输入 {pname} 未连接"})
            pos = p.get("position") or "prepend"
            auto_proj = bool(p.get("project_dim", True))
            proj_p = 0
            dm = mm["dim"] if mm else 0
            dp = mp["dim"] if mp else 0
            if mm and mp and dm != dp and not auto_proj:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"拼接的维度不同：主干 {dm} vs 外挂 {dp}（可勾选自动投影）"})
            if mm and mp and dm != dp and auto_proj:
                proj_p = linear_params(dp, dm, False)
            ns.update(params_total=proj_p, params_trainable=proj_p, active_params=proj_p)
            sq_m = mm["seq"] if mm else None
            sq_p = mp["seq"] if mp else 0
            tot_seq = (sq_m + sq_p) if sq_m is not None else None
            plen = mm["prefix_len"] if mm else 0
            slen = mm["suffix_len"] if mm else 0
            if pos == "prepend":
                plen += sq_p or 0
            else:
                slen += sq_p or 0
            out_meta[nid]["out"] = meta("hidden", dm, tot_seq, "mixed", plen, slen)
        elif t in ("vision_encoder", "audio_encoder"):
            calc = encoder_params_calc(t, p, g)
            ns.update(params_total=calc["total"], params_trainable=calc["trainable"], active_params=calc["total"], extra=calc)
            out_meta[nid]["out"] = meta("context", calc["out_dim"], calc["seq_tokens"], "vision" if t == "vision_encoder" else "audio", calc["seq_tokens"], 0)
        elif t == "lm_head":
            mh = first_in(nid, "hidden")
            v = num(pval(p, "vocab_size", g, g["vocab_size"]))
            tie = bool(p.get("tie_embeddings", False))
            strip = bool(p.get("strip_injected", True))
            if mh is None:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "LM Head 输入 hidden 未连接"})
            d = mh["dim"] if mh else 0
            pt = 0 if tie else linear_params(d, v, False)
            ns.update(params_total=pt, params_trainable=pt, active_params=pt)
            sq = mh["seq"] if mh else g["seq_len"]
            out_seq = sq
            if mh and strip and sq is not None:
                out_seq = max(1, sq - mh["prefix_len"] - mh["suffix_len"])
            out_meta[nid]["logits"] = meta("logits", v, out_seq, "text", 0, 0)
            ns["extra"] = {"out_seq": out_seq}
        elif t in ("src_ids", "src_image", "src_audio"):
            if t == "src_ids":
                mm = meta("ids", 1, g["seq_len"], "text")
                mm["label"] = "[B, L] (ids)"
            elif t == "src_image":
                ch = num(p.get("channels"), 3)
                mm = meta("image", ch, num(p.get("img_h"), 224), "vision")
                mm["label"] = f"[B, {ch}, H, W]"
            else:
                nm = num(p.get("n_mels"), 80)
                mm = meta("mel", nm, None, "audio")
                mm["label"] = f"[B, {nm}, T]"
            out_meta[nid]["out"] = mm
            ns.update(params_total=0, params_trainable=0, active_params=0)
        elif t == "layer_norm":
            m_in = first_in(nid, "in")
            d = num(p.get("dim"), 0) if p.get("dim") not in (None, "") else (m_in["dim"] if m_in else 0)
            if m_in is None:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "LayerNorm 输入 in 未连接"})
            elif m_in["dim"] != d:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"LayerNorm 设定维度 {d} 与输入维度 {m_in['dim']} 不一致"})
            pt = 2 * max(d, 0)
            ns.update(params_total=pt, params_trainable=pt, active_params=pt)
            out_meta[nid]["out"] = meta("hidden", d, m_in["seq"] if m_in else None, m_in["modality"] if m_in else "text", m_in["prefix_len"] if m_in else 0, m_in["suffix_len"] if m_in else 0)
        elif t in ("activation", "dropout"):
            m_in = first_in(nid, "in")
            if m_in is None:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"{t} 输入 in 未连接"})
            ns.update(params_total=0, params_trainable=0, active_params=0)
            out_meta[nid]["out"] = dict(m_in) if m_in else meta("hidden", 0)
        elif t == "conv1d_seq":
            m_in = first_in(nid, "in")
            if m_in is None:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "Conv1D 输入 in 未连接"})
            in_c = m_in["dim"] if m_in else 1
            out_c = num(p.get("out_dim"), 0) if p.get("out_dim") not in (None, "") else in_c
            k = num(p.get("kernel_size"), 3)
            stride = num(p.get("stride"), 1)
            dil = num(p.get("dilation"), 1)
            if k < 1 or stride < 1 or dil < 1 or out_c < 1:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "Conv1D 的通道数、卷积核、步长、膨胀率均需 ≥ 1"})
                k, stride, dil, out_c = max(k, 1), max(stride, 1), max(dil, 1), max(out_c, 1)
            bias = bool(p.get("bias", True))
            pt = linear_params(in_c * k, out_c, False) + (out_c if bias else 0)
            # 上式等价 out_c*in_c*k + bias*out_c，直接用显式公式避免误解：
            pt = out_c * in_c * k + (out_c if bias else 0)
            ns.update(params_total=pt, params_trainable=pt, active_params=pt)
            sq_in = m_in["seq"] if m_in else None
            sq_out = (sq_in + stride - 1) // stride if isinstance(sq_in, int) and stride > 1 else (sq_in if stride == 1 else None)
            plen = m_in["prefix_len"] if (m_in and stride == 1) else 0
            slen = m_in["suffix_len"] if (m_in and stride == 1) else 0
            out_meta[nid]["out"] = meta("hidden", out_c, sq_out, m_in["modality"] if m_in else "text", plen, slen)
        elif t == "binary_op":
            ma, mb = first_in(nid, "a"), first_in(nid, "b")
            if ma is None or mb is None:
                for pn, mm in (("a", ma), ("b", mb)):
                    if mm is None:
                        issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"二元运算输入 {pn} 未连接"})
            if ma is not None and mb is not None:
                try:
                    sq_ref = max(2, min(int(ma.get("seq") or 4), 8))
                    ta, tb = _probe_tensor(ma, 8, sq_ref), _probe_tensor(mb, 8, sq_ref)
                    out_t = run_binary_op(p.get("op") or "mul", ta, tb, bool(p.get("transpose_b", True)))
                    out_meta[nid]["out"] = probe_out_meta_from_tensor(out_t, ma)
                except Exception as e:
                    issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"二元运算形状不匹配：{str(e).splitlines()[0][:120]}"})
                    out_meta[nid]["out"] = meta("hidden", ma["dim"], ma["seq"], ma["modality"])
            else:
                out_meta[nid]["out"] = meta("hidden", (ma or mb or {}).get("dim", 64) if (ma or mb) else 64)
            ns.update(params_total=0, params_trainable=0, active_params=0)
        elif t == "expr_node":
            ma, mb, mc = first_in(nid, "a"), first_in(nid, "b"), first_in(nid, "c")
            if ma is None:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "自定义表达式主输入 a 未连接"})
            ex_str = str(p.get("expr") or "a")
            if ma is not None:
                try:
                    runner = compile_tensor_expr(ex_str)
                    sq_ref = max(2, min(int(ma.get("seq") or 4), 8))
                    ta = _probe_tensor(ma, 8, sq_ref)
                    tb = _probe_tensor(mb, ma["dim"], sq_ref) if mb is not None else None
                    tc = _probe_tensor(mc, ma["dim"], sq_ref) if mc is not None else None
                    out_t = runner(ta, tb, tc, flt(p.get("p0"), 0.0), flt(p.get("p1"), 0.0), flt(p.get("p2"), 0.0))
                    out_meta[nid]["out"] = probe_out_meta_from_tensor(out_t, ma)
                except Exception as e:
                    msg = str(e).splitlines()[0][:120]
                    if isinstance(e, NameError):
                        msg = f"表达式引用了未连接的输入变量（请先连线 b / c 端口）: {e.name if hasattr(e, 'name') else msg}"
                    issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"表达式运行失败: {msg}"})
                    out_meta[nid]["out"] = meta("hidden", ma["dim"], ma["seq"], ma["modality"])
            else:
                out_meta[nid]["out"] = meta("hidden", 64)
            ns.update(params_total=0, params_trainable=0, active_params=0)
        elif t == "delta_block":
            m_in = first_in(nid, "hidden")
            d_in = m_in["dim"] if m_in else num(g["hidden_size"])
            d_out = num(p.get("hidden_size"), 0) if p.get("hidden_size") not in (None, "") else d_in
            if d_out != d_in:
                issues.append({"level": "warning", "node_id": nid, "edge_id": None, "message": f"线性循环层残差要求输入输出同宽：当前输入 {d_in} 设定输出 {d_out}，已按输入宽 {d_in} 对齐"})
                d_out = d_in
            h_n = num(p.get("num_heads"), 4) if p.get("num_heads") not in (None, "") else 4
            fusion_p = add_fusion_plan(nid, "hidden", "mix", p.get("fusion_mode") or "sum", target_dim=d_in) 
            # delta_block 参数引用用 pval 映射 hidden_size 显式值，运行时对齐
            pt = delta_block_params(dict(p, hidden_size=d_out), d_in, g) + fusion_p
            ns.update(params_total=pt, params_trainable=pt, active_params=pt, extra={"delta_heads": h_n, "d_out": d_out})
            out_meta[nid]["out"] = meta("hidden", d_out, m_in["seq"] if m_in else None, m_in["modality"] if m_in else "text", m_in["prefix_len"] if m_in else 0, m_in["suffix_len"] if m_in else 0)
        elif t == "matrix_block":
            m_in = first_in(nid, "hidden")
            d_in = m_in["dim"] if m_in else num(g["hidden_size"])
            d_in, d_mid, d_out = matrix_block_dims(p, d_in, g)
            fusion_p = add_fusion_plan(nid, "hidden", "mix", p.get("fusion_mode") or "sum", target_dim=d_in)
            pt = matrix_block_params(p, m_in["dim"] if m_in else d_in, g) + fusion_p
            ns.update(params_total=pt, params_trainable=pt, active_params=pt, extra={"d_in": d_in, "d_mid": d_mid, "d_out": d_out})
            out_meta[nid]["out"] = meta("hidden", d_out, m_in["seq"] if m_in else None, m_in["modality"] if m_in else "text", m_in["prefix_len"] if m_in else 0, m_in["suffix_len"] if m_in else 0)
            # hidden 必需输入通用检查在下面统一处理
        elif t == "loop_in":
            d = num(p.get("dim"), 0) if p.get("dim") not in (None, "") else num(g["hidden_size"])
            out_meta[nid]["out"] = meta("hidden", d, g["seq_len"], "text")
            ns.update(params_total=0, params_trainable=0, active_params=0)
        elif t == "loop_out":
            m_in = first_in(nid, "hidden")
            out_meta[nid]["out"] = m_in or meta("hidden", num(g["hidden_size"]))
            ns.update(params_total=0, params_trainable=0, active_params=0)
        elif t == "loop_block":
            import copy as _copy
            m_in = first_in(nid, "hidden")
            d = m_in["dim"] if m_in else num(g["hidden_size"])
            ig = _copy.deepcopy(p.get("inner_graph") or default_loop_inner_graph(d))
            # 内层 loop_in 与跟随全局的隐藏维度对齐到外层输入宽度 d
            ig.setdefault("globals", {})["hidden_size"] = d
            for in_n in ig.get("nodes", []):
                if in_n.get("type") == "loop_in":
                    in_n.setdefault("params", {})["dim"] = d
            if any(n.get("type") == "loop_block" for n in ig.get("nodes", [])):
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "循环体内部暂不支持再嵌套循环块（可改用 share_weights=False 多层串联）"})
            inner_an = analyze_graph(ig)
            for iss in inner_an["issues"]:
                if iss["level"] == "error":
                    issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"循环体内部错误：{iss['message']}"})
            inner_p = inner_an["stats"]["total_params"]
            T = max(1, min(num(p.get("loop_count"), 4), 128))
            share = p.get("share_weights") is not False
            step_p = 1 if p.get("add_step_embed") is not False else 0
            pt = inner_p * (1 if share else T) + step_p
            act_p = (inner_an["stats"]["active_params"] or inner_p) * T + step_p
            ns.update(params_total=pt, params_trainable=pt, active_params=act_p,
                      extra={"T": T, "share_weights": share, "inner_params": inner_p})
            out_meta[nid]["out"] = meta("hidden", d, m_in["seq"] if m_in else None, m_in["modality"] if m_in else "text", m_in["prefix_len"] if m_in else 0, m_in["suffix_len"] if m_in else 0)
        elif t == "nnt_block":
            m_in = first_in(nid, "hidden")
            d_in = m_in["dim"] if m_in else num(g["hidden_size"])
            hd_raw = p.get("head_dim")
            if hd_raw not in (None, "") and num(hd_raw, 2) % 2 != 0:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "NNT 单元的 head_dim 需为偶数以兼容 RoPE"})
            if num(p.get("grid_rows"), 4) < 1 or num(p.get("grid_cols"), 4) < 1:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "NNT 网格行数与列数必须 ≥ 1"})
            p_n = max(1, num(p.get("passes"), 8))
            r_n = max(1, num(p.get("grid_rows"), 4))
            if p_n < r_n:
                issues.append({"level": "warning", "node_id": nid, "edge_id": None, "message": f"NNT 迭代轮数 passes ({p_n}) 小于网格层数 ({r_n})，信号尚未传到顶层单元，建议 passes ≥ rows（论文 8×8 用 12 轮）"})
            pt, act_p, nx = nnt_block_param_calc(p, d_in, g)
            ns.update(params_total=pt, params_trainable=pt, active_params=act_p,
                      extra={"N": nx["N"], "passes": nx["passes"], "share_weights": nx["share"],
                             "cell_params": nx["cell_params"], "channel_mode": nx["channel_mode"],
                             "K_sc": nx["K_sc"], "K_rk": nx["K_rk"], "inner_params": nx["cell_params"]})
            seq_out = m_in["seq"] if m_in else None
            out_meta[nid]["out"] = meta("hidden", nx["d"], seq_out, "text")
        elif t == "input_latent":
            c = num(p.get("latent_channels"), 64)
            out_meta[nid]["out"] = meta("latent", c, None, "context")
            out_meta[nid]["out"]["label"] = f"[B, L, {c}] (z_t)"
            ns.update(params_total=0, params_trainable=0, active_params=0)
        elif t == "timestep_embed":
            d = num(pval(p, "out_dim", g, g["hidden_size"]))
            pt = timestep_params(p, g)
            out_meta[nid]["out"] = meta("hidden", d, 1, "context", 0, 0)
            out_meta[nid]["out"]["label"] = f"[B, 1, {d}] cond"
            ns.update(params_total=pt, params_trainable=pt, active_params=pt)
        elif t == "noise_pred_head":
            mh = first_in(nid, "hidden")
            d_in = mh["dim"] if mh else num(g["hidden_size"])
            c_out = num(p.get("out_channels"), 0) if p.get("out_channels") not in (None, "") else d_in
            pt = linear_params(d_in, c_out, True)
            ns.update(params_total=pt, params_trainable=pt, active_params=0, extra={"out_channels": c_out})
            out_meta[nid]["out"] = meta("noise", c_out, mh["seq"] if mh else None, "context", 0, 0)
            out_meta[nid]["out"]["label"] = f"[B, L, {c_out}] ε"
        elif t == "mtp_head":
            mh = first_in(nid, "hidden")
            if mh is None:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "MTP 头的 hidden 输入未连接"})
            d = mh["dim"] if mh else 0
            depth = num(p.get("depth"), 1)
            pt = d + linear_params(d, d * depth, False)
            ns.update(params_total=pt, params_trainable=pt, active_params=0)
            out_meta[nid]["out"] = None
        elif t == "motion_bridge":
            mh = first_in(nid, "hidden")
            if mh is None:
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "动作层桥的 hidden 输入未连接"})
            d = mh["dim"] if mh else 0
            b = num(p.get("bridge_dim"), 64)
            cm = num(p.get("num_motion_channels"), 9)
            ce = num(p.get("num_emotions"), 16)
            gru = 3 * (b * b + b * b + 2 * b)
            pt = linear_params(d, b, False) + gru + linear_params(b, cm, True) + linear_params(b, ce, True)
            ns.update(params_total=pt, params_trainable=pt, active_params=pt)
            out_meta[nid]["out"] = meta("motion", b, mh["seq"] if mh else None, "control")
        # 通用输入缺失检查（上面未显式报错的 required 端口）
        for inp in spec_in.get(t, {}).values():
            if inp.get("required"):
                if not any(edges[eid]["targetPort"] == inp["id"] for eid in incoming[nid]):
                    if not any(msg["node_id"] == nid and inp["id"] in msg["message"] for msg in issues if msg["level"] == "error"):
                        issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": f"必需输入端口「{inp['label']}」未连接"})

    # 辅助检查：lm_head 数量与 MTP 权重共享依赖
    if not lm_nodes:
        issues.append({"level": "warning", "node_id": None, "edge_id": None, "message": "图中没有 LM Head：模型将只输出最后一层隐藏特征，不计算语言建模 logits/loss"})
    if len(lm_nodes) > 1:
        issues.append({"level": "warning", "node_id": lm_nodes[1], "edge_id": None, "message": "存在多个 LM Head，最后拓扑序的那个将作为主 logits 输出"})
    for nid, n in nodes.items():
        if n["type"] == "mtp_head" and (n.get("params") or {}).get("use_embed_weight", True):
            if not any(x["type"] == "embed_tokens" for x in nodes.values()):
                issues.append({"level": "error", "node_id": nid, "edge_id": None, "message": "MTP 头勾选了共享词嵌入权重，但图中没有 Embedding 节点（可取消勾选改用独立 lm_head 投影）"})

    # 汇总统计
    total_params = sum(node_stats[nid]["params_total"] for nid in node_stats)
    trainable_params = sum(node_stats[nid]["params_trainable"] for nid in node_stats)
    frozen_params = total_params - trainable_params
    active_params = sum(node_stats[nid]["active_params"] for nid in node_stats if nodes[nid]["type"] in ("transformer_block", "matrix_block", "loop_block", "nnt_block", "rms_norm", "layer_norm", "cross_attn_adapter", "merge_add", "linear_proj", "conv1d_seq", "expr_node", "binary_op"))

    edge_info = {}
    for eid, e in edges.items():
        om = out_meta.get(e["source"], {}).get(e.get("sourcePort", "out"))
        t = nodes[e["target"]]
        tp = e["targetPort"]
        # 标记维度不匹配的边
        node_errs = [i for i in issues if i["level"] == "error" and i["node_id"] == e["target"]]
        dim_mismatch = any(("不一致" in i["message"] or "维度不同" in i["message"] or "序列长度不同" in i["message"]) and (i.get("edge_id") in (None, eid)) for i in node_errs)
        width_dim = om["dim"] if om else 64
        kind = om["kind"] if om else "hidden"
        modality = om["modality"] if om else "text"
        if t["type"] in ("cross_attn_adapter", "token_concat_inject") and tp in ("context", "prefix"):
            width_dim = om["dim"] if om else width_dim
        is_fusion_port = (t["type"], tp) in MULTI_INPUT_PORTS
        # 跨层跳连判定：block -> block 的非相邻执行位置连线，或并联支路汇入 block hidden
        is_skip = False
        if t["type"] == "transformer_block" and tp == "hidden":
            if nodes[e["source"]]["type"] == "transformer_block":
                si = exec_index_of.get(e["source"])
                ti_idx = exec_index_of.get(e["target"])
                if si is not None and ti_idx is not None and (ti_idx - si) != 1:
                    is_skip = True
            h_cnt = len([x for x in incoming[e["target"]] if edges[x]["targetPort"] == "hidden"])
            if h_cnt > 1:
                si = exec_index_of.get(e["source"])
                ti_idx = exec_index_of.get(e["target"])
                if not (si is not None and ti_idx is not None and si == ti_idx - 1):
                    is_skip = True
        edge_info[eid] = {
            "source": e["source"], "sourcePort": e.get("sourcePort", "out"),
            "target": e["target"], "targetPort": tp,
            "dim": width_dim, "kind": kind, "modality": modality,
            "seq": om.get("seq") if om else None,
            "shape": meta_shape_str(om), "mismatch": (False if is_fusion_port else bool(dim_mismatch)),
            "skip": is_skip,
        }

    # 显存估算（训练态）
    bs = max(1, flt(g.get("micro_batch_size"), 1))
    seq_ref = max(1, num(g.get("seq_len"), 2048))
    weight_bf16 = total_params * 2
    grad_bf16 = trainable_params * 2
    opt = g.get("optimizer") or "muon"
    if opt == "muon":
        opt_gpu = 0 if bool(g.get("muon_momentum_cpu", True)) else trainable_params * 4
        opt_cpu_ram = trainable_params * 4 if bool(g.get("muon_momentum_cpu", True)) else 0
    else:
        opt_gpu = trainable_params * 12  # m + v + fp32 master
        opt_cpu_ram = 0
    # 主干激活估算：按 transformer 层数与串行有效序列长度
    n_blocks = len(exec_block_ids)
    s_eff = seq_ref + sum(node_stats[nid]["extra"].get("seq_tokens", 0) for nid in node_stats if nodes[nid]["type"] == "vision_encoder" and bool(node_stats[nid]["extra"]))
    gc = bool(g.get("gradient_checkpointing", False))
    act_bytes = bs * s_eff * num(g.get("hidden_size"), 1536) * max(n_blocks, 1) * (6 if gc else 34)
    logits_bytes = bs * seq_ref * num(g.get("vocab_size"), 64000) * 4 * 3  # fp32 logits + softmax 反传缓冲估算
    vram_total_bytes = weight_bf16 + grad_bf16 + opt_gpu + act_bytes + logits_bytes
    budget_bytes = flt(g.get("gpu_mem_gb"), 16.0) * (1024 ** 3)
    vram_est = {
        "weight_bf16_gb": weight_bf16 / 1024 ** 3,
        "grad_gb": grad_bf16 / 1024 ** 3,
        "optimizer_gpu_gb": opt_gpu / 1024 ** 3,
        "optimizer_cpu_ram_gb": opt_cpu_ram / 1024 ** 3,
        "activation_gb": (act_bytes + logits_bytes) / 1024 ** 3,
        "total_gb": vram_total_bytes / 1024 ** 3,
        "budget_gb": flt(g.get("gpu_mem_gb"), 16.0),
        "ratio": (vram_total_bytes / budget_bytes) if budget_bytes else 0,
        "fits": vram_total_bytes < budget_bytes * 0.95,
        "note": "经验估算：bf16 权重/梯度 + Muon/AdamW 状态 + SDPA 激活与 64k 词表 logits 反传缓冲；不含碎片与临时工作区峰值。",
    }

    error_count = sum(1 for i in issues if i["level"] == "error")
    warn_count = sum(1 for i in issues if i["level"] == "warning")

    # 节点规范化参数摘要（供前端渲染矩阵小图与详情）
    node_view = {}
    for nid in nodes:
        ns = node_stats[nid]
        entry = {
            "params_total": ns["params_total"],
            "params_trainable": ns["params_trainable"],
            "active_params": ns["active_params"],
            "exec_index": ns.get("exec_index"),
            "extra": ns.get("extra") or {},
            "outputs": {k: v for k, v in out_meta[nid].items() if v is not None},
            "is_final_norm": (nid == final_norm_id),
        }
        node_view[nid] = entry

    return {
        "ok": error_count == 0,
        "error_count": error_count,
        "warn_count": warn_count,
        "issues": issues,
        "order": order,
        "block_order": exec_block_ids,
        "nodes": node_view,
        "edges": edge_info,
        "fusions": fusion_plans,
        "stats": {
            "total_params": total_params,
            "trainable_params": trainable_params,
            "frozen_params": frozen_params,
            "active_params": active_params,
            "block_count": n_blocks,
            "weight_bf16_gb": weight_bf16 / 1024 ** 3,
            "vram": vram_est,
        },
    }


def build_canonical_map(graph):
    """返回 {node_id: canonical_prefix}，用于 V4/V5 state_dict 双向映射。"""
    analysis = analyze_graph(graph)
    nodes = {n["id"]: n for n in graph.get("nodes", [])}
    cmap = {}
    for nid, nv in analysis["nodes"].items():
        t = nodes[nid]["type"]
        if t == "embed_tokens":
            cmap[nid] = "model.embed_tokens"
        elif t == "transformer_block":
            cmap[nid] = f"model.layers.{nv['exec_index']}"
        elif t == "rms_norm":
            cmap[nid] = "model.norm" if nv["is_final_norm"] else f"norm_extra.{nid}"
        elif t == "lm_head":
            cmap[nid] = "lm_head"
        elif t == "mtp_head":
            cmap[nid] = "mtp"
        elif t == "vision_encoder":
            cmap[nid] = f"vision_towers.{nid}"
        elif t == "audio_encoder":
            cmap[nid] = f"audio_towers.{nid}"
        else:
            cmap[nid] = f"aux_nodes.{nid}"
    return cmap, analysis
