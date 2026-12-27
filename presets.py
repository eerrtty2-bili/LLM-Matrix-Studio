"""预设模型设计与从真实权重反向构建图结构。"""
from __future__ import annotations

import math

from graph_schema import create_node, default_globals

import os
from pathlib import Path


def _first_existing(paths):
    for item in paths:
        if item and Path(item).is_file():
            return str(Path(item))
    return ""


V5_SFT_PATH = _first_existing([
    os.environ.get("NIGHTMARE_V5_SFT"),
    str(Path.cwd() / "checkpoints" / "sft_v2_1536_moe.pth"),
    r"I:\Nightmare\sft_v5\weights\sft_v2_1536_moe.pth",
])
V5_PRE_PATH = _first_existing([
    os.environ.get("NIGHTMARE_V5_PRE"),
    str(Path.cwd() / "checkpoints" / "v5_pre2_1536_moe.pth"),
    r"I:\Nightmare\v5_build\weights\v5_pre2_1536_moe.pth",
])


def find_tokenizer_dir(vocab_size):
    cands = [
        os.environ.get("TOKENIZER_PATH", ""),
        str(Path.cwd() / "tokenizer"),
        str(Path.cwd() / "model"),
    ]
    if int(vocab_size or 0) >= 32000:
        cands.append(r"I:\Nightmare\v5_build\tokenizer_v5_64k")
    for c in cands:
        if c and Path(c).is_dir() and (Path(c) / "tokenizer.json").is_file():
            return c
    return ""


class GraphBuilder:
    def __init__(self, g_overrides=None, name="自定义模型"):
        self.g = default_globals(g_overrides)
        self.nodes = []
        self.edges = []
        self.name = name
        self._eid = 0

    def add(self, t, nid, x, y, params=None, name=None):
        n = create_node(t, nid, x, y, name=name, params=params, g=self.g)
        self.nodes.append(n)
        return nid

    def link(self, s, sp, t, tp):
        self._eid += 1
        self.edges.append({
            "id": f"e{self._eid}_{s}_{t}",
            "source": s, "sourcePort": sp,
            "target": t, "targetPort": tp,
        })

    def build(self):
        return {"name": self.name, "globals": self.g, "nodes": self.nodes, "edges": self.edges}


def _build_nightmare_backbone(b: GraphBuilder, num_layers=16, vocab=64000, hash_layers=3, x=620, y0=190, dy=148, origin_offset=0):
    emb = b.add("embed_tokens", "emb", x, 20, name="Embedding 词嵌入")
    prev = emb
    block_ids = []
    for i in range(num_layers):
        ffn = "hash_moe" if i < hash_layers else "moe"
        bid = f"blk_{i}"
        b.add("transformer_block", bid, x, y0 + i * dy, params={
            "ffn_type": ffn,
            "origin_layer_id": origin_offset + i,
            "ctx_heads": 8,
            "ctx_gate_init": 0.0,
        }, name=f"第 {i + 1} 层 ({'Hash-MoE' if ffn == 'hash_moe' else 'MoE'})")
        b.link(prev, "out", bid, "hidden")
        prev = bid
        block_ids.append(bid)
    norm = b.add("rms_norm", "final_norm", x, y0 + num_layers * dy + 8, name="最终 RMSNorm")
    lm = b.add("lm_head", "lm_head", x, y0 + num_layers * dy + 150, params={"tie_embeddings": False}, name="LM Head (输出头)")
    b.link(prev, "out", norm, "in")
    b.link(norm, "out", lm, "hidden")
    return emb, block_ids, norm, lm


def preset_v5():
    b = GraphBuilder({"hidden_size": 1536, "vocab_size": 64000, "seq_len": 2048}, "Nightmare V5 (1.5B MoE · 64k 词表)")
    _build_nightmare_backbone(b, num_layers=16, vocab=64000, hash_layers=3)
    return b.build()


def preset_v4():
    b = GraphBuilder({
        "hidden_size": 1536, "vocab_size": 6400, "seq_len": 256,
        "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 96,
        "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 2048,
        "n_shared_experts": 1, "shared_expert_intermediate_size": 2048,
        "micro_batch_size": 1,
    }, "Nightmare V4 (1.5B MoE · 6400 词表)")
    _build_nightmare_backbone(b, num_layers=16, vocab=6400, hash_layers=3)
    return b.build()


def preset_minimind():
    inter = int(math.ceil(768 * math.pi / 64) * 64)
    b = GraphBuilder({
        "hidden_size": 768, "vocab_size": 6400, "seq_len": 512,
        "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 96,
        "intermediate_size": inter, "swiglu_clamp": False, "n_shared_experts": 0,
    }, "MiniMind 原版 (768d Dense · 8层)")
    x, y0, dy = 620, 170, 150
    emb = b.add("embed_tokens", "emb", x, 10)
    prev = emb
    for i in range(8):
        bid = f"blk_{i}"
        b.add("transformer_block", bid, x, y0 + i * dy, params={
            "ffn_type": "dense", "origin_layer_id": i, "swiglu_clamp": False,
        }, name=f"第 {i + 1} 层 (Dense)")
        b.link(prev, "out", bid, "hidden")
        prev = bid
    norm = b.add("rms_norm", "final_norm", x, y0 + 8 * dy)
    lm = b.add("lm_head", "lm_head", x, y0 + 8 * dy + 140, params={"tie_embeddings": True})
    b.link(prev, "out", norm, "in")
    b.link(norm, "out", lm, "hidden")
    return b.build()


def preset_v5_vision():
    g = preset_v5()
    g["name"] = "V5 + 视觉外挂 (零初始化门控交叉注意力)"
    nodes, edges = g["nodes"], g["edges"]
    # 找一个干净的 x 位置与 y
    vis = create_node("vision_encoder", "vision_enc", 250, 800, name="ViT 视觉编码器 (冻结主干)", params={
        "img_size": 224, "patch_size": 16, "embed_dim": 384, "depth": 6, "num_heads": 6,
        "projector_out": 1536, "freeze_encoder": True,
    }, g=g["globals"])
    nodes.append(vis)
    # 接到第 4 层 (blk_3) 和第 9 层 (blk_8) 的 ctx 端口，零初始化门控，初始文本行为完全不变
    eid = 100
    for target in ("blk_3", "blk_8"):
        eid += 1
        edges.append({"id": f"e_vis_{target}", "source": "vision_enc", "sourcePort": "out", "target": target, "targetPort": "ctx"})
    return g


def preset_v5_audio():
    g = preset_v5()
    g["name"] = "V5 + 音频理解外挂 (独立交叉注意力适配器)"
    nodes, edges = g["nodes"], g["edges"]
    aud = create_node("audio_encoder", "audio_enc", 1140, 1080, name="Mel 音频编码器外挂", params={
        "n_mels": 80, "audio_frames": 1500, "downsample": 4, "d_model": 384, "depth": 4,
        "num_heads": 6, "projector_out": 1536, "freeze_encoder": False,
    }, g=g["globals"])
    adp = create_node("cross_attn_adapter", "aud_adapter", 620, 1360, name="音频→文本交叉注意力适配器", params={
        "num_heads": 8, "gate_init": 0.0,
    }, g=g["globals"])
    nodes.extend([aud, adp])
    # 从 blk_5 引出 hidden 到 aud_adapter，再把融合结果注入 blk_8? 不破坏原有主干链：
    # 改为从 blk_5 引出到 aud_adapter，aud_adapter 输出通过 merge_add 残差加回 blk_6? 使用旁路残差支路：
    # blk_5 -> (保留主链) 同时 aud_adapter.hidden <- blk_5，aud_adapter.out -> merge_add.a, blk_6 输出与支路融合?
    # 更清晰：将 aud_adapter 串进主干 blk_5 -> aud_adapter -> blk_6
    new_edges = []
    for e in edges:
        if e["source"] == "blk_5" and e["target"] == "blk_6":
            continue  # 断开 blk_5->blk_6 直连，改走适配器
        new_edges.append(e)
    new_edges.extend([
        {"id": "e_aud_blk5_in", "source": "blk_5", "sourcePort": "out", "target": "aud_adapter", "targetPort": "hidden"},
        {"id": "e_aud_enc_ctx", "source": "audio_enc", "sourcePort": "out", "target": "aud_adapter", "targetPort": "context"},
        {"id": "e_aud_blk6_out", "source": "aud_adapter", "sourcePort": "out", "target": "blk_6", "targetPort": "hidden"},
    ])
    g["edges"] = new_edges
    # 按槽位均匀排布主链，aud_adapter 占第 6 槽
    for n in nodes:
        nid = n["id"]
        if nid == "emb":
            n["x"], n["y"] = 620, 20
        elif nid.startswith("blk_"):
            i = int(nid.split("_")[1])
            slot = i if i <= 5 else i + 1
            n["x"], n["y"] = 620, 190 + slot * 148
        elif nid == "aud_adapter":
            n["x"], n["y"] = 620, 190 + 6 * 148
        elif nid == "final_norm":
            n["x"], n["y"] = 620, 190 + 17.4 * 148
        elif nid == "lm_head":
            n["x"], n["y"] = 620, 190 + 18.6 * 148
        elif nid == "audio_enc":
            n["x"], n["y"] = 250, 190 + 6 * 148
    return g


def preset_v5_omni():
    g = preset_v5()
    g["name"] = "全模态直播脑示例 (视觉注入 + 音频交叉注意力 + MTP + 64D 动作层桥)"
    nodes, edges = g["nodes"], g["edges"]
    vis = create_node("vision_encoder", "vision_enc", 250, 560, name="视觉编码器 (224px ViT)", params={
        "img_size": 224, "patch_size": 16, "embed_dim": 256, "depth": 4, "num_heads": 4,
        "projector_out": 1536, "freeze_encoder": True,
    }, g=g["globals"])
    tc = create_node("token_concat_inject", "vis_inject", 90, 930, name="视觉 Token 前置注入 (第3层后)", params={
        "position": "prepend", "project_dim": True,
    }, g=g["globals"])
    aud = create_node("audio_encoder", "audio_enc", 1140, 1180, name="音频编码器外挂", params={
        "n_mels": 80, "audio_frames": 1000, "downsample": 4, "d_model": 256, "depth": 3,
        "num_heads": 4, "projector_out": 1536, "freeze_encoder": True,
    }, g=g["globals"])
    mtp = create_node("mtp_head", "mtp", 1140, 2850, name="MTP 多 Token 预测头", params={
        "depth": 1, "loss_weight": 0.3, "use_embed_weight": True,
    }, g=g["globals"])
    mot = create_node("motion_bridge", "motion_bridge", 1140, 1920, name="64D 层桥 → VRM 动作/表情头", params={
        "bridge_dim": 64, "num_motion_channels": 9, "num_emotions": 16, "loss_weight": 0.1,
    }, g=g["globals"])
    nodes.extend([vis, tc, aud, mtp, mot])

    new_edges = []
    for e in edges:
        # 原 blk_2 -> blk_3 改走 vis_inject
        if e["source"] == "blk_2" and e["target"] == "blk_3":
            continue
        new_edges.append(e)
    new_edges.extend([
        {"id": "e_vis_ctx_main", "source": "blk_2", "sourcePort": "out", "target": "vis_inject", "targetPort": "main"},
        {"id": "e_vis_ctx_prefix", "source": "vision_enc", "sourcePort": "out", "target": "vis_inject", "targetPort": "prefix"},
        {"id": "e_vis_ctx_out", "source": "vis_inject", "sourcePort": "out", "target": "blk_3", "targetPort": "hidden"},
        {"id": "e_aud_ctx_6", "source": "audio_enc", "sourcePort": "out", "target": "blk_6", "targetPort": "ctx"},
        {"id": "e_aud_ctx_11", "source": "audio_enc", "sourcePort": "out", "target": "blk_11", "targetPort": "ctx"},
        {"id": "e_mtp_in", "source": "final_norm", "sourcePort": "out", "target": "mtp", "targetPort": "hidden"},
        {"id": "e_mot_in", "source": "blk_10", "sourcePort": "out", "target": "motion_bridge", "targetPort": "hidden"},
    ])
    g["edges"] = new_edges
    # 槽位排布：vis_inject 占第 3 槽（blk_0..2 之后）
    blk10_y = 0
    final_y = 0
    for n in nodes:
        nid = n["id"]
        if nid == "emb":
            n["x"], n["y"] = 620, 20
        elif nid.startswith("blk_"):
            i = int(nid.split("_")[1])
            slot = i if i <= 2 else i + 1
            n["x"], n["y"] = 620, 190 + slot * 148
            if nid == "blk_10":
                blk10_y = n["y"]
        elif nid == "vis_inject":
            n["x"], n["y"] = 620, 190 + 3 * 148
        elif nid == "final_norm":
            n["x"], n["y"] = 620, 190 + 17.4 * 148
            final_y = n["y"]
        elif nid == "lm_head":
            n["x"], n["y"] = 620, 190 + 18.6 * 148
        elif nid == "vision_enc":
            n["x"], n["y"] = 250, 190 + 1 * 148
        elif nid == "audio_enc":
            n["x"], n["y"] = 1140, 190 + 6 * 148
        elif nid == "mtp":
            n["x"], n["y"] = 1140, final_y + 40
        elif nid == "motion_bridge":
            n["x"], n["y"] = 1140, blk10_y - 40
    return g


def preset_hetero():
    g_overrides = {
        "hidden_size": 1024, "vocab_size": 32000, "seq_len": 1024,
        "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 64,
        "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 1408,
        "n_shared_experts": 1, "shared_expert_intermediate_size": 1408,
        "intermediate_size": 2816,
    }
    b = GraphBuilder(g_overrides, "异构自定义实验 (混排 + 多尺度旁路投影融合)")
    emb = b.add("embed_tokens", "emb", 620, 10)
    prev = emb
    ffn_plan = ["dense", "dense", "hash_moe", "moe", "moe", "dense", "moe", "moe", "moe", "moe", "dense", "dense"]
    y0, dy = 160, 148
    for i, ft in enumerate(ffn_plan):
        bid = f"blk_{i}"
        b.add("transformer_block", bid, 620, y0 + i * dy, params={
            "ffn_type": ft, "origin_layer_id": None,
            "num_experts": 8 if i < 6 else 16,
        }, name=f"第 {i + 1} 层 ({ft})")
        b.link(prev, "out", bid, "hidden")
        prev = bid
    # 多尺度旁路：从第 3 层引出 → 降维 512 → 与第 9 层输出残差融合
    lp = b.add("linear_proj", "bottleneck_lp", 1180, y0 + 3 * dy, params={"out_dim": 512, "activation": "silu"}, name="旁路瓶颈降维 1024→512")
    lp_back = b.add("linear_proj", "bottleneck_back", 1180, y0 + 8 * dy, params={"out_dim": 1024, "activation": "none"}, name="旁路升维 512→1024")
    ma = b.add("merge_add", "skip_add", 620, y0 + 8.5 * dy + 70, params={"auto_project": True, "scale_a": 1.0, "scale_b": 0.3}, name="主干 + 旁路残差融合")
    b.link("blk_2", "out", lp, "in")
    b.link(lp, "out", lp_back, "in")
    b.link("blk_8", "out", ma, "a")
    b.link(lp_back, "out", ma, "b")
    # 重连 blk_8 主链到 blk_9 经过 skip_add
    b.edges = [e for e in b.edges if not (e["source"] == "blk_8" and e["target"] == "blk_9")]
    b.link("skip_add", "out", "blk_9", "hidden")
    norm = b.add("rms_norm", "final_norm", 620, y0 + 12 * dy + 150)
    lm = b.add("lm_head", "lm_head", 620, y0 + 12 * dy + 290, params={"tie_embeddings": True})
    b.link(prev, "out", norm, "in")
    b.link(norm, "out", lm, "hidden")
    return b.build()


def build_from_checkpoint(sd):
    """从 V4/V5/MiniMind .pth 的 state_dict 反向推断图结构。"""
    keys = list(sd.keys())
    emb_key = next((k for k in ("model.embed_tokens.weight", "model.embed_tokens.weight") if k in sd), None)
    if emb_key is None:
        raise ValueError("权重文件中未找到 model.embed_tokens.weight，无法识别为 MiniMind 系列模型")
    vocab_size, hidden_size = int(sd[emb_key].shape[0]), int(sd[emb_key].shape[1])
    layer_indices = sorted({int(k.split(".")[2]) for k in keys if k.startswith("model.layers.") and len(k.split(".")) > 3 and k.split(".")[2].isdigit()})
    num_layers = (max(layer_indices) + 1) if layer_indices else 0
    l0_q = sd.get("model.layers.0.self_attn.q_proj.weight")
    l0_k = sd.get("model.layers.0.self_attn.k_proj.weight")
    hd_key = "model.layers.0.self_attn.q_norm.weight"
    head_dim = int(sd[hd_key].shape[0]) if hd_key in sd else (hidden_size // 16)
    q_dim = int(l0_q.shape[0]) if l0_q is not None else hidden_size
    kv_dim = int(l0_k.shape[0]) if l0_k is not None else hidden_size
    num_heads = max(1, q_dim // head_dim)
    num_kv = max(1, kv_dim // head_dim)

    # 逐层检查 FFN 类型
    layer_types = []
    moe_e, moe_inter, n_shared, shared_inter = 4, 2048, 0, 2048
    for i in range(num_layers):
        prefix = f"model.layers.{i}.mlp."
        if prefix + "gate.weight" in sd:
            layer_types.append("moe")
            moe_e = int(sd[prefix + "gate.weight"].shape[0])
            moe_inter = int(sd[prefix + "experts.0.gate_proj.weight"].shape[0])
        elif prefix + "experts.0.gate_proj.weight" in sd:
            layer_types.append("hash_moe")
            moe_inter = int(sd[prefix + "experts.0.gate_proj.weight"].shape[0])
            # 数专家数
            e_cnt = 0
            while prefix + f"experts.{e_cnt}.gate_proj.weight" in sd:
                e_cnt += 1
            moe_e = max(1, e_cnt)
        else:
            layer_types.append("dense")
            if prefix + "gate_proj.weight" in sd:
                moe_inter = int(sd[prefix + "gate_proj.weight"].shape[0])
    for i in range(num_layers):
        sk = f"model.layers.{i}.mlp.shared_experts.0.gate_proj.weight"
        if sk in sd:
            n_shared += 0  # 下面统一统计最大共享专家数
    max_shared = 0
    for i in range(num_layers):
        sc = 0
        while f"model.layers.{i}.mlp.shared_experts.{sc}.gate_proj.weight" in sd:
            sc += 1
        max_shared = max(max_shared, sc)
    n_shared = max_shared
    sk0 = f"model.layers.0.mlp.shared_experts.0.gate_proj.weight"
    shared_inter = int(sd[sk0].shape[0]) if sk0 in sd else moe_inter
    inter_key = "model.layers.0.mlp.gate_proj.weight"
    dense_inter = int(sd[inter_key].shape[0]) if inter_key in sd else int(hidden_size * math.pi / 64 // 1) * 64

    hash_prefix = 0
    for ft in layer_types:
        if ft == "hash_moe":
            hash_prefix += 1
        else:
            break

    b = GraphBuilder({
        "hidden_size": hidden_size, "vocab_size": vocab_size, "seq_len": 2048 if vocab_size >= 32000 else 512,
        "num_attention_heads": num_heads, "num_key_value_heads": num_kv, "head_dim": head_dim,
        "num_experts": moe_e, "num_experts_per_tok": 2 if moe_e > 1 else 1, "moe_intermediate_size": moe_inter,
        "n_shared_experts": n_shared, "shared_expert_intermediate_size": shared_inter,
        "intermediate_size": dense_inter,
    }, f"从权重反向重建 (L={num_layers}, D={hidden_size}, V={vocab_size})")
    x, y0, dy = 620, 190, 148
    emb = b.add("embed_tokens", "emb", x, 20)
    prev = emb
    for i, ft in enumerate(layer_types):
        bid = f"blk_{i}"
        b.add("transformer_block", bid, x, y0 + i * dy, params={
            "ffn_type": ft, "origin_layer_id": i,
            "n_shared_experts": n_shared if ft != "dense" else 0,
        }, name=f"第 {i + 1} 层 ({ft})")
        b.link(prev, "out", bid, "hidden")
        prev = bid
    norm = b.add("rms_norm", "final_norm", x, y0 + num_layers * dy + 8)
    tie = "lm_head.weight" not in sd
    lm = b.add("lm_head", "lm_head", x, y0 + num_layers * dy + 150, params={"tie_embeddings": tie})
    b.link(prev, "out", norm, "in")
    b.link(norm, "out", lm, "hidden")
    if any(k.startswith("mtp.") for k in keys):
        mtp = b.add("mtp_head", "mtp", x + 520, y0 + num_layers * dy, params={"depth": 1})
        b.link("final_norm", "out", mtp, "hidden")
    return b.build()


def preset_generic_moe():
    g_over = {
        "hidden_size": 1024, "vocab_size": 32000, "seq_len": 2048,
        "num_attention_heads": 16, "num_key_value_heads": 4, "head_dim": 64,
        "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 1408,
        "n_shared_experts": 0, "shared_expert_intermediate_size": 1408,
        "intermediate_size": 2816, "swiglu_clamp": False,
    }
    b = GraphBuilder(g_over, "通用开源风格 (LLaMA/Qwen 风格 GQA · Dense/MoE 混排)")
    x, y0, dy = 620, 190, 148
    emb = b.add("embed_tokens", "emb", x, 20)
    prev = emb
    for i in range(12):
        ft = "moe" if i % 2 == 1 else "dense"
        bid = f"blk_{i}"
        b.add("transformer_block", bid, x, y0 + i * dy, params={
            "ffn_type": ft, "origin_layer_id": None, "use_qk_norm": False, "swiglu_clamp": False,
        }, name=f"第 {i + 1} 层 ({'MoE' if ft == 'moe' else 'Dense'})")
        b.link(prev, "out", bid, "hidden")
        prev = bid
    norm = b.add("rms_norm", "final_norm", x, y0 + 12 * dy + 8)
    lm = b.add("lm_head", "lm_head", x, y0 + 12 * dy + 150, params={"tie_embeddings": True})
    b.link(prev, "out", norm, "in")
    b.link(norm, "out", lm, "hidden")
    return b.build()


def graph_from_hf_config(cfg, name=None):
    """从 HuggingFace config.json 字典生成 Transformer 主干图（支持嵌套 text_config、GQA、MoE）。"""
    if not isinstance(cfg, dict):
        raise ValueError("config 必须是 JSON 对象")
    merged = dict(cfg)
    for sub in ("text_config", "llm_config", "language_config"):
        if isinstance(cfg.get(sub), dict):
            merged.update(cfg[sub])
    model_type = str(merged.get("model_type", cfg.get("model_type", "")) or "").lower()
    hidden = int(merged.get("hidden_size") or 4096)
    nlayers = int(merged.get("num_hidden_layers") or merged.get("n_layer") or 32)
    nlayers = max(1, min(nlayers, 256))
    heads = int(merged.get("num_attention_heads") or 32)
    kvh = merged.get("num_key_value_heads")
    kvh = int(kvh) if kvh not in (None, "") else heads
    hd = merged.get("head_dim")
    hd = int(hd) if hd not in (None, "") else max(1, hidden // max(1, heads))
    vocab = int(merged.get("vocab_size") or 32000)
    inter = int(merged.get("intermediate_size") or (hidden * 8 // 3))
    theta = float(merged.get("rope_theta") or 10000.0)
    eps = float(merged.get("rms_norm_eps") or merged.get("layer_norm_epsilon") or 1e-6)
    max_pos = int(merged.get("max_position_embeddings") or 4096)

    e_cands = [merged.get("num_local_experts"), merged.get("num_experts"), merged.get("n_routed_experts")]
    e_cnt = 0
    for c in e_cands:
        if c not in (None, "") and int(c) > 1:
            e_cnt = int(c)
            break
    is_moe = e_cnt > 1
    top_k = merged.get("num_experts_per_tok") or merged.get("num_experts_per_token") or 2
    top_k = max(1, min(int(top_k), e_cnt)) if is_moe else 1
    n_shared = int(merged.get("n_shared_experts") or 0) if is_moe else 0
    moe_inter = int(merged.get("moe_intermediate_size") or inter)
    tie = bool(merged.get("tie_word_embeddings", False))
    clamp = bool(merged.get("swiglu_clamp", False))
    use_qk = bool(merged.get("use_qk_norm", False)) or model_type.startswith("qwen3") or model_type == "minimind"

    b = GraphBuilder({
        "hidden_size": hidden, "vocab_size": vocab, "seq_len": min(max_pos, 4096),
        "num_attention_heads": heads, "num_key_value_heads": kvh, "head_dim": hd,
        "intermediate_size": inter, "num_experts": e_cnt if is_moe else 4,
        "num_experts_per_tok": top_k, "moe_intermediate_size": moe_inter,
        "n_shared_experts": n_shared, "shared_expert_intermediate_size": moe_inter,
        "rope_theta": theta, "rms_norm_eps": eps, "max_position_embeddings": max(32768, max_pos),
        "swiglu_clamp": clamp,
    }, name or f"HF config 导入 ({model_type or 'transformer'} · {nlayers}层 D={hidden})")
    x, y0, dy = 620, 190, 146
    emb = b.add("embed_tokens", "emb", x, 20)
    prev = emb
    hash_layers = int(merged.get("hash_routing_layers") or 0) if merged.get("use_hash_routing") else 0
    for i in range(nlayers):
        ft = ("hash_moe" if i < hash_layers else "moe") if is_moe else "dense"
        bid = f"blk_{i}"
        b.add("transformer_block", bid, x, y0 + i * dy, params={
            "ffn_type": ft, "origin_layer_id": i, "use_qk_norm": use_qk, "swiglu_clamp": clamp,
        }, name=f"第 {i + 1} 层 ({ft})")
        b.link(prev, "out", bid, "hidden")
        prev = bid
    norm = b.add("rms_norm", "final_norm", x, y0 + nlayers * dy + 8)
    lm = b.add("lm_head", "lm_head", x, y0 + nlayers * dy + 150, params={"tie_embeddings": tie})
    b.link(prev, "out", norm, "in")
    b.link(norm, "out", lm, "hidden")
    return b.build()


def preset_playground():
    """一屏可读完的紧凑全要素架构：视觉+音频、跨层多路跳连、旁路降维、MTP 与 64D 动作层桥。"""
    g_over = {
        "hidden_size": 512, "vocab_size": 32000, "seq_len": 1024,
        "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 64,
        "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 768,
        "n_shared_experts": 1, "shared_expert_intermediate_size": 768,
        "intermediate_size": 1024, "swiglu_clamp": True,
    }
    b = GraphBuilder(g_over, "多模态实验台 · 紧凑全要素展示 (512d)")
    emb = b.add("embed_tokens", "emb", 520, 10, name="词嵌入 Embedding (V=32000)")
    specs = [
        ("blk_0", "hash_moe", 150),
        ("blk_1", "moe", 300),
        ("blk_2", "moe", 450),
        ("blk_3", "moe", 600),
        ("blk_4", "moe", 760),
        ("blk_5", "dense", 910),
    ]
    prev = "emb"
    for bid, ft, y in specs:
        b.add("transformer_block", bid, 520, y, params={
            "ffn_type": ft, "origin_layer_id": None,
        }, name=f"第 {int(bid[-1]) + 1} 层 ({ {'hash_moe': 'Hash-MoE', 'moe': 'MoE', 'dense': 'Dense'}[ft] })")
        b.link(prev, "out", bid, "hidden")
        prev = bid
    fn = b.add("rms_norm", "final_norm", 520, 1050, name="最终 RMSNorm")
    lm = b.add("lm_head", "lm_head", 520, 1190, params={"tie_embeddings": False}, name="LM 输出头")
    b.link(prev, "out", fn, "in")
    b.link(fn, "out", lm, "hidden")

    vis = b.add("vision_encoder", "vision_enc", 40, 280, name="视觉编码器 ViT (外挂)", params={
        "img_size": 224, "patch_size": 16, "embed_dim": 192, "depth": 3, "num_heads": 3,
        "projector_out": 512, "freeze_encoder": True,
    })
    aud = b.add("audio_encoder", "audio_enc", 40, 560, name="音频编码器 Mel (外挂)", params={
        "n_mels": 80, "audio_frames": 1000, "downsample": 4, "d_model": 192, "depth": 2,
        "num_heads": 3, "projector_out": 512, "freeze_encoder": True,
    })
    # 旁路瓶颈降维：blk_1 (512) -> linear 256 -> 多路汇入 blk_4 (512)
    lp = b.add("linear_proj", "bottleneck_256", 980, 290, params={"out_dim": 256, "activation": "silu"}, name="旁路瓶颈降维 512→256")
    mtp = b.add("mtp_head", "mtp_head", 980, 1060, params={"depth": 1}, name="MTP 多 Token 预测头")
    mot = b.add("motion_bridge", "motion_bridge", 980, 730, params={"bridge_dim": 64, "num_motion_channels": 9}, name="64D 层桥 → VRM 动作表情")

    b.link("vision_enc", "out", "blk_2", "ctx")
    b.link("audio_enc", "out", "blk_3", "ctx")
    b.link("blk_1", "out", lp, "in")
    b.link(lp, "out", "blk_4", "hidden")          # 跨层并联多路输入 (256→512 自动投影)
    b.link("blk_0", "out", "blk_3", "hidden")      # 跨层残差跳连 (虚线)
    b.link("blk_3", "out", mot, "hidden")
    b.link(fn, "out", mtp, "hidden")
    return b.build()


def preset_from_scratch():
    """完全不用现成 Transformer 组合块，纯原子积木搭两层门控卷积 + 一层纯注意力混合块。"""
    g_over = {
        "hidden_size": 256, "vocab_size": 32000, "seq_len": 1024,
        "num_attention_heads": 8, "num_key_value_heads": 2, "head_dim": 32,
        "num_experts": 4, "num_experts_per_tok": 1, "n_shared_experts": 0,
        "swiglu_clamp": False,
    }
    b = GraphBuilder(g_over, "从零纯积木示例 · 门控卷积 + 纯注意力混合网络")
    sid = b.add("src_ids", "src_ids", 180, 20, name="显式 Token 输入源")
    emb = b.add("embed_tokens", "emb", 540, 20, params={"hidden_size": 256, "vocab_size": 32000}, name="词嵌入表 (256维)")
    b.link(sid, "out", emb, "ids")
    prev = emb

    # 两组纯原子积木门控卷积残差块（可框选其中一组点“复制并串联”扩展层数）
    y_cursor = 160
    for gi in range(2):
        y0 = y_cursor
        ln = b.add("layer_norm", f"ln_{gi}", 540, y0, name=f"块{gi+1} · LayerNorm")
        vl = b.add("linear_proj", f"vlin_{gi}", 210, y0 + 118, params={"out_dim": 256, "bias": False}, name=f"块{gi+1} · 值投影")
        gl = b.add("linear_proj", f"glin_{gi}", 870, y0 + 118, params={"out_dim": 256, "bias": False}, name=f"块{gi+1} · 门控投影")
        cv = b.add("conv1d_seq", f"conv_{gi}", 210, y0 + 255, params={"out_dim": 256, "kernel_size": 5, "stride": 1, "bias": True, "activation": "silu"}, name=f"块{gi+1} · Conv1D k=5")
        sg = b.add("activation", f"sig_{gi}", 870, y0 + 255, params={"act": "sigmoid"}, name=f"块{gi+1} · Sigmoid")
        ml = b.add("binary_op", f"mul_{gi}", 540, y0 + 392, params={"op": "mul"}, name=f"块{gi+1} · 门控相乘")
        prj = b.add("linear_proj", f"prj_{gi}", 540, y0 + 530, params={"out_dim": 256, "bias": False}, name=f"块{gi+1} · 输出投影")

        b.link(prev, "out", ln, "in")
        b.link(ln, "out", vl, "in")
        b.link(ln, "out", gl, "in")
        b.link(vl, "out", cv, "in")
        b.link(gl, "out", sg, "in")
        b.link(cv, "out", ml, "a")
        b.link(sg, "out", ml, "b")
        b.link(ml, "out", prj, "in")
        # 残差支路：用显式残差相加合并主干 prev 与 prj（也可换 expr_node）
        ad = b.add("merge_add", f"add_{gi}", 540, y0 + 668, params={"auto_project": True, "scale_a": 1.0, "scale_b": 1.0}, name=f"块{gi+1} · 残差 Add")
        b.link(prev, "out", ad, "a")
        b.link(prj, "out", ad, "b")
        prev = ad
        y_cursor = y0 + 838

    # 插入一层纯自注意力子层（无 FFN）体现自由混合
    att = b.add("transformer_block", "att_only", 540, y_cursor, params={
        "ffn_type": "none", "origin_layer_id": None, "use_qk_norm": False, "swiglu_clamp": False,
    }, name="纯自注意力子层 (无 FFN)")
    b.link(prev, "out", att, "hidden")
    prev = att
    fn = b.add("layer_norm", "final_ln", 540, y_cursor + 150, name="输出 LayerNorm")
    lm = b.add("lm_head", "lm", 540, y_cursor + 280, params={"vocab_size": 32000, "tie_embeddings": False}, name="LM 输出头")
    b.link(prev, "out", fn, "in")
    b.link(fn, "out", lm, "hidden")
    return b.build()


def preset_loop_lm():
    """LoopLM 循环共享深度示例：一个共享 MoE 循环体迭代 4 次，并带步序编码。"""
    g = preset_v5()
    g["name"] = "LoopLM 循环深度示例 (权重共享 + 步序编码)"
    nodes, edges = g["nodes"], g["edges"]
    # 只保留前 2 个标准主干层作为输入/输出侧 + 中间一个共享循环块，或全部 16 层替换中间为循环块更清晰：
    # 构建清爽结构：emb -> blk_in(普通MoE) -> loop_block(内部2层MoE跑3次) -> final_norm -> lm_head
    new_nodes = []
    for n in nodes:
        if n["id"] in ("emb", "blk_0", "final_norm", "lm_head"):
            if n["id"] == "blk_0":
                n["name"] = "输入主干层 (第 1 层 MoE)"
                n["params"]["origin_layer_id"] = 0
            new_nodes.append(n)
    inner_g = {
        "name": "循环体内部", "globals": dict(g["globals"]),
        "nodes": [
            create_node("loop_in", "_in", 500, 0, params={"dim": 1536}),
            create_node("transformer_block", "l0", 500, 150, params={"ffn_type": "hash_moe", "origin_layer_id": 0, "hidden_size": None}, name="内层 0 (可继承)"),
            create_node("transformer_block", "l1", 500, 310, params={"ffn_type": "moe", "origin_layer_id": 3, "hidden_size": None}, name="内层 1 (继承源第3层)"),
            create_node("timestep_embed", "step_e", 980, 310, params={"out_dim": 1536, "use_loop_step": True}, name="循环步序嵌入"),
            create_node("merge_add", "add_s", 500, 470, params={"auto_project": True}, name="叠加步序条件"),
            create_node("loop_out", "_out", 500, 640, params={}),
        ],
        "edges": [
            {"id": "il1", "source": "_in", "sourcePort": "out", "target": "l0", "targetPort": "hidden"},
            {"id": "il2", "source": "l0", "sourcePort": "out", "target": "l1", "targetPort": "hidden"},
            {"id": "il3", "source": "l1", "sourcePort": "out", "target": "add_s", "targetPort": "a"},
            {"id": "il4", "source": "step_e", "sourcePort": "out", "target": "add_s", "targetPort": "b"},
            {"id": "il5", "source": "add_s", "sourcePort": "out", "target": "_out", "targetPort": "hidden"},
        ],
    }
    lb = create_node("loop_block", "loop_core", 620, 700, name="共享循环体 (内部 2 层 × 4 次迭代)", params={
        "loop_count": 4, "share_weights": True, "add_step_embed": True, "inner_graph": inner_g,
    }, g=g["globals"])
    new_nodes.append(lb)
    new_edges = [
        {"id": "e_in_emb", "source": "emb", "sourcePort": "out", "target": "blk_0", "targetPort": "hidden"},
        {"id": "e_in_lp", "source": "blk_0", "sourcePort": "out", "target": "loop_core", "targetPort": "hidden"},
        {"id": "e_lp_fn", "source": "loop_core", "sourcePort": "out", "target": "final_norm", "targetPort": "in"},
        {"id": "e_fn_lm", "source": "final_norm", "sourcePort": "out", "target": "lm_head", "targetPort": "hidden"},
    ]
    return {"name": g["name"], "globals": g["globals"], "nodes": new_nodes, "edges": new_edges}


def preset_diffusion_lm():
    """掩码扩散语言模型示例（LLaDA/Dream 思路）：全双向注意力主干，配合 generate_diffusion 采样。"""
    b = GraphBuilder({
        "hidden_size": 1024, "vocab_size": 32000, "seq_len": 1024,
        "num_attention_heads": 16, "num_key_value_heads": 8, "head_dim": 64,
        "num_experts": 8, "num_experts_per_tok": 2, "moe_intermediate_size": 1408,
        "n_shared_experts": 0, "swiglu_clamp": False, "intermediate_size": 2816,
    }, "掩码扩散语言模型 (LLaDA 风格 · 双向注意力)")
    x, y0, dy = 620, 180, 148
    emb = b.add("embed_tokens", "emb", x, 10, name="词嵌入表 (含 <MASK> token 扩展词表)")
    prev = emb
    for i in range(6):
        bid = f"b{i}"
        b.add("transformer_block", bid, x, y0 + i * dy, params={
            "ffn_type": "moe" if i % 2 else "dense", "mask_mode": "bidirectional",
            "block_style": "serial", "norm_pos": "pre", "use_qk_norm": False, "origin_layer_id": None,
        }, name=f"双向层 {i + 1} ({'MoE' if i % 2 else 'Dense'})")
        b.link(prev, "out", bid, "hidden")
        prev = bid
    fn = b.add("rms_norm", "fn", x, y0 + 6 * dy + 8)
    lm = b.add("lm_head", "lm", x, y0 + 6 * dy + 150, params={"vocab_size": 32000, "strip_injected": True})
    b.link(prev, "out", fn, "in")
    b.link(fn, "out", lm, "hidden")
    return b.build()


def preset_latent_diffusion():
    """潜变量/序列 DiT 式去噪骨干：input_latent + timestep_embed 条件相加 + 双向注意力 + noise_pred_head。"""
    b = GraphBuilder({
        "hidden_size": 512, "vocab_size": 1000, "seq_len": 64,
        "num_attention_heads": 8, "num_key_value_heads": 8, "head_dim": 64,
        "intermediate_size": 1024, "swiglu_clamp": False,
    }, "潜变量 DiT 扩散去噪示例 (序列 z_t + t 条件)")
    zin = b.add("input_latent", "zin", 520, 10, params={"latent_channels": 64}, name="连续潜变量输入 z_t [B,L,64]")
    proj = b.add("linear_proj", "proj_in", 520, 170, params={"out_dim": 512, "activation": "silu"}, name="输入投影 64→512")
    te = b.add("timestep_embed", "t_emb", 120, 330, params={"out_dim": 512, "mlp_hidden": 256}, name="扩散步 t 时间嵌入")
    ca = b.add("merge_add", "cond_add", 520, 330, params={"auto_project": True, "scale_a": 1.0, "scale_b": 1.0}, name="隐状态 + 时间条件")
    b.link(zin, "out", proj, "in")
    b.link(proj, "out", ca, "a")
    b.link(te, "out", ca, "b")
    prev = ca
    for i in range(4):
        bid = f"dit_{i}"
        b.add("transformer_block", bid, 520, 480 + i * 148, params={
            "ffn_type": "dense", "intermediate_size": 1024, "mask_mode": "bidirectional",
            "block_style": "serial" if i % 2 == 0 else "parallel", "use_qk_norm": False, "swiglu_clamp": False, "origin_layer_id": None,
        }, name=f"DiT 去噪层 {i+1} ({'串行' if i%2==0 else '并行'})")
        b.link(prev, "out", bid, "hidden")
        prev = bid
    fn = b.add("rms_norm", "fn", 520, 480 + 4 * 148, name="最终 RMSNorm")
    np_h = b.add("noise_pred_head", "nph", 520, 480 + 4 * 148 + 140, params={"out_channels": 64}, name="噪声预测头 (输出 64 通道)")
    b.link(prev, "out", fn, "in")
    b.link(fn, "out", np_h, "hidden")
    return b.build()


def preset_hybrid_delta():
    """Gated DeltaNet 线性循环与 Softmax 注意力交替混合（BabyLM 混合架构思路）。"""
    b = GraphBuilder({
        "hidden_size": 512, "vocab_size": 32000, "seq_len": 1024,
        "num_attention_heads": 8, "num_key_value_heads": 4, "head_dim": 64,
        "intermediate_size": 1024, "num_experts": 8, "num_experts_per_tok": 2,
        "moe_intermediate_size": 1024, "n_shared_experts": 0, "swiglu_clamp": False,
    }, "Gated DeltaNet 混合示例 (线性循环 + Softmax + MoE)")
    x, y = 620, 180
    emb = b.add("embed_tokens", "emb", x, 10, name="Token Embedding")
    prev = emb
    for blk_i in range(2):
        # 每组 2 个 Gated DeltaNet + 1 个 Softmax + MoE FFN 层
        for d_i in range(2):
            did = f"delta_{blk_i}_{d_i}"
            b.add("delta_block", did, x, y, params={"hidden_size": None, "num_heads": 4, "head_dim": None, "residual": True}, name=f"Gated DeltaNet 层 ({blk_i*2+d_i+1})")
            b.link(prev, "out", did, "hidden")
            prev = did
            y += 170
        att = f"mix_moe_{blk_i}"
        b.add("transformer_block", att, x, y, params={
            "ffn_type": "moe", "hidden_size": None, "use_qk_norm": False, "swiglu_clamp": False, "origin_layer_id": None,
        }, name=f"Softmax+MoE 层 {blk_i+1}")
        b.link(prev, "out", att, "hidden")
        prev = att
        y += 200
    fn = b.add("rms_norm", "fn", x, y)
    lm = b.add("lm_head", "lm", x, y + 140, params={"vocab_size": 32000, "tie_embeddings": True})
    b.link(prev, "out", fn, "in")
    b.link(fn, "out", lm, "hidden")
    return b.build()


def preset_nnt():
    """NNT（Neural Network of Transformers）单元网络示例：4×4 网格共享 1 个块 + 通信子空间通道。"""
    b = GraphBuilder({
        "hidden_size": 256, "vocab_size": 32000, "seq_len": 256,
        "num_attention_heads": 4, "num_key_value_heads": 4, "head_dim": 64,
        "intermediate_size": 1024, "swiglu_clamp": False,
    }, "NNT 单元网络示例 (Neural Network of Transformers · 共享块网格)")
    x = 640
    emb = b.add("embed_tokens", "emb", x, 20, name="词嵌入输入 E(x)")
    nnt = b.add("nnt_block", "nnt_core", x, 220, name="NNT 4×4 共享网络 (P=6)", params={
        "hidden_size": None, "grid_rows": 4, "grid_cols": 4, "passes": 6,
        "num_heads": 4, "head_dim": 64, "cell_inter_dim": None,
        "share_weights": True, "channel_mode": "subspace", "rank": 1, "origin_layer_id": None,
    })
    fn = b.add("rms_norm", "fn", x, 500)
    lm = b.add("lm_head", "lm", x, 640, params={"vocab_size": 32000, "tie_embeddings": False}, name="LM 输出头")
    b.link(emb, "out", nnt, "hidden")
    b.link(nnt, "out", fn, "in")
    b.link(fn, "out", lm, "hidden")
    return b.build()


def get_presets():
    return [
        {"id": "loop_lm", "name": "LoopLM 循环深度示例 (共享权重循环)", "desc": "共享 2 层 MoE 循环体迭代 4 次，内部注入循环步序嵌入；可从 V5 继承内层权重。", "graph": preset_loop_lm()},
        {"id": "diffusion_lm", "name": "掩码扩散语言模型 (LLaDA 风格双向)", "desc": "全双向注意力（非因果掩码）主干，输出全词表 logits，配 generate_diffusion 迭代解掩码。", "graph": preset_diffusion_lm()},
        {"id": "latent_diffusion", "name": "潜变量 DiT 扩散去噪示例", "desc": "input_latent(z_t) + 时间步嵌入 t + 双向注意力混合块 + noise_pred_head(64通道)，支持 MSE 去噪损失与 DDIM 采样。", "graph": preset_latent_diffusion()},
        {"id": "from_scratch", "name": "从零纯积木示例 (无现成Transformer块)", "desc": "不用任何现成组合块：显式输入源 + LayerNorm/Linear/Conv1D/Sigmoid/门控相乘/表达式 拼出自定义块 + 纯注意力子层，演示平地起高楼。", "graph": preset_from_scratch()},
        {"id": "nnt", "name": "NNT 神经网络 Transformer (64 单元共享块思想)", "desc": "名古屋大学 NNT 结构：网格状单元各自保留状态、同步迭代多轮并通过可学习线性通道交换消息；默认 4×4 便于演示，可在右侧改成论文 8×8 与 P=12。支持切换共享/独立块与三种通道消融。", "graph": preset_nnt()},
        {"id": "hybrid_delta", "name": "Gated DeltaNet 混合架构 (BabyLM 笔记相关)", "desc": "交替 Gated DeltaNet 线性循环层与 Softmax+MoE 层，对应笔记中 DeltaNet/混合架构对照实验。", "graph": preset_hybrid_delta()},
        {"id": "playground", "name": "多模态实验台 · 紧凑全要素 (新手推荐)", "desc": "仅 6 层一屏看清：视觉+音频 ctx 注入、跨层跳连、多路并联融合、256 瓶颈旁路、MTP 与 64D VRM 动作层桥。", "graph": preset_playground()},
        {"id": "v5", "name": "Nightmare V5 · 1.5B MoE (64k 词表)", "desc": "当前主力模型：16 层、前 3 层哈希路由、8 专家 top-2 + 1 共享专家。100% 继承 V5 权重。", "graph": preset_v5()},
        {"id": "v5_vision", "name": "V5 + 视觉识别外挂 (零干扰接入)", "desc": "ViT 视觉编码器冻结主干，通过零初始化门控交叉注意力接入第 4/9 层；初始文本表现与 V5 完全一致。", "graph": preset_v5_vision()},
        {"id": "v5_audio", "name": "V5 + 音频理解外挂 (适配器串接)", "desc": "Mel 音频塔 + 独立交叉注意力适配器串接在第 6、7 层之间，演示自定义中间插入模块。", "graph": preset_v5_audio()},
        {"id": "v5_omni", "name": "全模态直播脑 (视觉+音频+MTP+64D动作层桥)", "desc": "视觉 Token 注入 + 音频交叉注意力 + MTP 多 Token 预测 + 对接 VRM 的 64D 动作表情层桥。", "graph": preset_v5_omni()},
        {"id": "v4", "name": "Nightmare V4 · 1.5B MoE (6400 词表)", "desc": "早期 V4 配置：6400 词表、seq 256 约束的 16 层 MoE。", "graph": preset_v4()},
        {"id": "minimind", "name": "MiniMind 原版 · 768d Dense 8层", "desc": "开源 MiniMind 经典 0.1B 稠密架构（SwiGLU、GQA、权重绑定）。", "graph": preset_minimind()},
        {"id": "generic_moe", "name": "通用开源风格 · GQA + Dense/MoE 混排", "desc": "LLaMA/Qwen 常见配置风格（无 Clamp、无 QK-Norm、16 头/4 KV 头、交替 Dense 与 MoE、权重绑定）。", "graph": preset_generic_moe()},
        {"id": "hetero", "name": "异构混排 + 多尺度旁路实验", "desc": "Dense / Hash-MoE / 16专家 MoE 混排，演示旁路降维到 512 再融合（观察连线宽度变化）。", "graph": preset_hetero()},
    ]
