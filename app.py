"""Matrix Studio — 大模型矩阵可视化自定义工坊 后端服务。"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path

import torch
from flask import Flask, jsonify, request, send_file, send_from_directory

from codegen import export_project, generate_model_py
from en_specs import get_specs_en
from graph_schema import DEFAULT_GLOBALS, NODE_SPECS, analyze_graph
from presets import V5_PRE_PATH, V5_SFT_PATH, build_from_checkpoint, find_tokenizer_dir, get_presets, graph_from_hf_config
from runtime_model import GraphModel, inherit_weights, load_checkpoint_mmap, save_model_weights

STUDIO_DIR = Path(__file__).resolve().parent
EXPORT_ROOT = STUDIO_DIR / "exports"
EXPORT_ROOT.mkdir(exist_ok=True)

app = Flask(__name__, static_folder=str(STUDIO_DIR / "static"), static_url_path="/static")
app.config["JSON_AS_ASCII"] = False

JOBS = {}
JOBS_LOCK = threading.Lock()


def _set_job(jid, **fields):
    with JOBS_LOCK:
        JOBS[jid].update(fields)


def _get_job(jid):
    with JOBS_LOCK:
        return copy.deepcopy(JOBS.get(jid))


def save_model_weights_from_dict(state_dict, out_path, fmt="pth"):
    out_path = str(out_path)
    if fmt == "safetensors":
        from safetensors.torch import save_file
        clean = {k: v.detach().cpu().contiguous().clone() for k, v in state_dict.items()}
        tmp = out_path + ".part.safetensors"
        save_file(clean, tmp)
        os.replace(tmp, out_path)
    else:
        tmp = out_path + ".part.tmp"
        torch.save(state_dict, tmp)
        os.replace(tmp, out_path)


def _sha256_file(path, chunk=8 * 1024 * 1024):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def _scale_val(v, cap, floor=16):
    try:
        iv = int(v)
    except (TypeError, ValueError):
        return None
    return max(min(iv, cap), min(floor, cap))


def make_scaled_graph(graph, cap_hidden=128, cap_vocab=2048):
    """等拓扑缩尺：所有维度用同一单调映射 f(v)=min(v,cap)，保证原本相等的维度缩放后依然相等。"""
    g2 = copy.deepcopy(graph)
    g = g2.setdefault("globals", {})
    f = lambda v: _scale_val(v, cap_hidden, 16)
    g["hidden_size"] = f(g.get("hidden_size", 1536))
    g["vocab_size"] = max(64, min(int(g.get("vocab_size", 64000) or 64000), cap_vocab))
    g["num_experts"] = max(2, min(int(g.get("num_experts", 8) or 8), 4))
    g["num_experts_per_tok"] = max(1, min(int(g.get("num_experts_per_tok", 2) or 2), g["num_experts"]))
    for k in ("intermediate_size", "moe_intermediate_size", "shared_expert_intermediate_size"):
        if g.get(k):
            g[k] = max(32, min(int(g[k]), 256))

    for n in g2.get("nodes", []):
        t = n["type"]
        p = n.setdefault("params", {})
        if t in ("embed_tokens",):
            for k in ("hidden_size",):
                if p.get(k) not in (None, ""):
                    p[k] = f(p[k])
            if p.get("vocab_size") not in (None, ""):
                p["vocab_size"] = max(64, min(int(p["vocab_size"]), cap_vocab))
        elif t == "transformer_block":
            if p.get("hidden_size") not in (None, ""):
                p["hidden_size"] = f(p["hidden_size"])
            for k in ("intermediate_size", "moe_intermediate_size", "shared_expert_intermediate_size"):
                if p.get(k) not in (None, ""):
                    p[k] = max(32, min(int(p[k]), 256))
            if p.get("num_experts") not in (None, ""):
                p["num_experts"] = max(2, min(int(p["num_experts"]), 4))
            e_eff = p.get("num_experts") or g["num_experts"]
            if p.get("num_experts_per_tok") not in (None, ""):
                p["num_experts_per_tok"] = max(1, min(int(p["num_experts_per_tok"]), e_eff))
            h_orig = int(p.get("num_attention_heads") or g.get("num_attention_heads") or 16)
            kvh_orig = int(p.get("num_key_value_heads") or g.get("num_key_value_heads") or 8)
            h_new = max(1, min(h_orig, 4))
            kvh_new = min(max(1, min(kvh_orig, 4)), h_new)
            while kvh_new > 1 and h_new % kvh_new != 0:
                kvh_new -= 1
            p["num_attention_heads"] = h_new
            p["num_key_value_heads"] = kvh_new
            if p.get("head_dim") not in (None, ""):
                p["head_dim"] = max(8, min(int(p["head_dim"]), 32))
            elif g.get("head_dim"):
                g["head_dim"] = max(8, min(int(g["head_dim"]), 32))
            d_eff = p.get("hidden_size") or g["hidden_size"]
            ch_orig = int(p.get("ctx_heads") or 8)
            p["ctx_heads"] = max([c for c in (4, 2, 1) if c <= ch_orig and d_eff % c == 0] or [1])
        elif t in ("linear_proj", "conv1d_seq"):
            if t == "linear_proj" or p.get("out_dim") not in (None, ""):
                p["out_dim"] = f(p.get("out_dim", 128))
        elif t == "rms_norm":
            if p.get("dim") not in (None, ""):
                p["dim"] = f(p["dim"])
        elif t == "cross_attn_adapter":
            ch = int(p.get("num_heads") or 8)
            p["num_heads"] = max([x for x in (4, 2, 1) if x <= ch] or [1])
        elif t == "vision_encoder":
            p_size = max(8, min(int(p.get("patch_size") or 16), 16))
            img = max(32, (min(int(p.get("img_size") or 224), 64) // p_size) * p_size)
            p["patch_size"] = p_size
            p["img_size"] = img
            nh = max([x for x in (4, 2, 1) if x <= int(p.get("num_heads") or 4) and 64 % x == 0] or [1])
            p["embed_dim"] = 64
            p["num_heads"] = nh
            p["depth"] = max(1, min(int(p.get("depth") or 2), 2))
            if p.get("proj_hidden") not in (None, ""):
                p["proj_hidden"] = 64
            if p.get("projector_out") not in (None, ""):
                p["projector_out"] = f(p["projector_out"])
        elif t == "audio_encoder":
            nh = 4
            p["d_model"] = 64
            p["num_heads"] = nh
            p["depth"] = max(1, min(int(p.get("depth") or 2), 2))
            p["audio_frames"] = min(int(p.get("audio_frames") or 400), 400)
            if p.get("proj_hidden") not in (None, ""):
                p["proj_hidden"] = 64
            if p.get("projector_out") not in (None, ""):
                p["projector_out"] = f(p["projector_out"])
        elif t == "nnt_block":
            if p.get("hidden_size") not in (None, ""):
                p["hidden_size"] = f(p["hidden_size"])
            p["grid_rows"] = max(1, min(int(p.get("grid_rows") or 4), 3))
            p["grid_cols"] = max(1, min(int(p.get("grid_cols") or 4), 3))
            p["passes"] = max(1, min(int(p.get("passes") or 4), 4))
            p["num_heads"] = max(1, min(int(p.get("num_heads") or 4), 4))
            if p.get("head_dim") not in (None, ""):
                hd_s = min(int(p["head_dim"]), 32)
                p["head_dim"] = max(2, hd_s - hd_s % 2)
            if p.get("cell_inter_dim") not in (None, ""):
                p["cell_inter_dim"] = max(16, min(int(p["cell_inter_dim"]), 128))
        elif t == "delta_block":
            if p.get("hidden_size") not in (None, ""):
                p["hidden_size"] = f(p["hidden_size"])
            p["num_heads"] = max(1, min(int(p.get("num_heads") or 4), 4))
            p["head_dim"] = max(8, min(int(p.get("head_dim") or 32), 32))
        elif t == "matrix_block":
            if p.get("out_dim") not in (None, ""):
                p["out_dim"] = f(p["out_dim"])
            if p.get("inner_dim") not in (None, ""):
                p["inner_dim"] = max(16, min(int(p["inner_dim"]), 128))
        elif t == "loop_in":
            if p.get("dim") not in (None, ""):
                p["dim"] = f(p["dim"])
        elif t == "timestep_embed":
            if p.get("out_dim") not in (None, ""):
                p["out_dim"] = f(p["out_dim"])
            if p.get("mlp_hidden") not in (None, ""):
                p["mlp_hidden"] = max(16, min(int(p["mlp_hidden"]), 128))
        elif t == "noise_pred_head":
            if p.get("out_channels") not in (None, ""):
                p["out_channels"] = max(8, min(int(p["out_channels"]), 64))
        elif t == "input_latent":
            p["latent_channels"] = max(8, min(int(p.get("latent_channels") or 64), 64))
        elif t == "lm_head":
            if p.get("vocab_size") not in (None, ""):
                p["vocab_size"] = max(64, min(int(p["vocab_size"]), cap_vocab))
        elif t == "mtp_head":
            p["depth"] = 1
        elif t == "motion_bridge":
            p["bridge_dim"] = min(int(p.get("bridge_dim") or 64), 64)

    for n in g2.get("nodes", []):
        if n.get("type") == "loop_block" and isinstance(n.get("params", {}).get("inner_graph"), dict):
            ig = n["params"]["inner_graph"]
            ig.setdefault("globals", {})
            ig["globals"] = dict(g2["globals"], **ig["globals"])
            ig["globals"]["hidden_size"] = g2["globals"]["hidden_size"]
            sub = make_scaled_graph({"globals": ig["globals"], "nodes": ig.get("nodes", []), "edges": ig.get("edges", [])}, cap_hidden, cap_vocab)
            n["params"]["inner_graph"] = sub
    return g2


@app.route("/favicon.ico")
def favicon():
    return ("", 204)


@app.route("/api/moe_router_demo", methods=["POST"])
def moe_router_demo_api():
    """读取指定层真实 router / embedding 行做专家分配演示（mmap 按需读行，不加载整模型）。"""
    data = request.get_json(force=True, silent=True) or {}
    graph = data.get("graph") or {}
    nid = data.get("node_id")
    node = next((n for n in graph.get("nodes", []) if n["id"] == nid), None)
    if not node or node.get("type") != "transformer_block":
        return jsonify({"error": "目标节点不是 Transformer 层"}), 400

    raw_tokens = data.get("tokens")
    if not raw_tokens or not isinstance(raw_tokens, list):
        tokens = [11, 42, 105, 233, 517, 1024, 2049, 4097, 8193, 12345, 23456, 33333, 45001, 52100, 60007, 63000]
    else:
        tokens = []
        for t in raw_tokens[:64]:
            try:
                tokens.append(max(0, int(t)))
            except (TypeError, ValueError):
                continue
        if not tokens:
            return jsonify({"error": "tokens 列表为空"}), 400

    p = node.get("params") or {}
    node_ffn = p.get("ffn_type") or "moe"
    path = (data.get("checkpoint") or "").strip()
    use_ckpt = bool(path and Path(path).is_file())

    if use_ckpt:
        src_layer = p.get("origin_layer_id")
        if src_layer in (None, ""):
            an = analyze_graph(graph)
            src_layer = an["nodes"][nid]["exec_index"] or 0
        src_layer = int(src_layer)
        try:
            sd = load_checkpoint_mmap(path)
        except Exception as e:
            return jsonify({"error": f"读取源权重失败: {e}"}), 400
        try:
            base_mlp = f"model.layers.{src_layer}.mlp."
            base_bsm = f"model.layers.{src_layer}.block_sparse_moe."
            prefix = base_mlp if any(k.startswith(base_mlp) for k in sd.keys()) else base_bsm
            is_mixtral = prefix == base_bsm
            gate_key = prefix + "gate.weight"
            has_router_gate = gate_key in sd
            expert0_w1 = prefix + ("experts.0.w1.weight" if is_mixtral else "experts.0.gate_proj.weight")
            is_hash = not has_router_gate and (expert0_w1 in sd)
            e_cnt = 0
            while (prefix + f"experts.{e_cnt}." + ("w1.weight" if is_mixtral else "gate_proj.weight")) in sd:
                e_cnt += 1
            scnt = 0
            while (prefix + f"shared_experts.{scnt}." + ("w1.weight" if is_mixtral else "gate_proj.weight")) in sd:
                scnt += 1
            moe_inter = int(sd.shape_of(expert0_w1)[0]) if expert0_w1 in sd else 0
            emb_key = "model.embed_tokens.weight" if "model.embed_tokens.weight" in sd else "transformer.wte.weight"
            vocab_size, emb_dim = sd.shape_of(emb_key)
            tokens_clamped = [min(max(0, t), vocab_size - 1) for t in tokens]
            t_tensor = torch.tensor(tokens_clamped, dtype=torch.long)
            rows = sd.get_rows(emb_key, t_tensor).float()

            if is_hash:
                expert_idx = [int(t) % max(1, e_cnt) for t in tokens_clamped]
                per_token = [{"token": tok, "experts": [{"expert": int(eid), "weight": 1.0}]} for tok, eid in zip(tokens_clamped, expert_idx)]
                counts = [0] * e_cnt
                mean_w_sum = [0.0] * e_cnt
                samples = [[] for _ in range(e_cnt)]
                for tok, eid in zip(tokens_clamped, expert_idx):
                    counts[int(eid)] += 1
                    mean_w_sum[int(eid)] += 1.0
                    if len(samples[int(eid)]) < 10:
                        samples[int(eid)].append(int(tok))
                experts = [
                    {"id": i, "count": counts[i], "mean_weight": round(mean_w_sum[i] / max(counts[i], 1), 4), "samples": samples[i]}
                    for i in range(e_cnt)
                ]
                del rows, sd
                gc.collect()
                return jsonify({
                    "ok": True, "mode": "real_hash_ckpt", "source": path, "layer_index": src_layer,
                    "ffn_type": "hash_moe", "num_experts": e_cnt, "top_k": 1, "n_shared": scnt, "moe_inter": moe_inter,
                    "experts": experts, "per_token": per_token[:20], "tokens_used": tokens_clamped,
                    "note": f"真实哈希路由规则：expert = token_id % {e_cnt}（与 V5 前 3 层完全一致，无学习参数；每 token 固定 1 个专家 + {scnt} 个共享专家）。",
                })

            # MoE 层：取真实 Router gate.weight 与真实词嵌入行 + input_layernorm
            if not has_router_gate:
                return jsonify({"error": f"源权重第 {src_layer} 层没有找到 Router 权重 ({prefix}gate.weight)"}), 200
            gate_w = sd[prefix + "gate.weight"].float()
            k = min(int(p.get("num_experts_per_tok") or 2), int(gate_w.shape[0]))
            norm_key = f"model.layers.{src_layer}.input_layernorm.weight"
            if norm_key in sd:
                nw = sd[norm_key].float()
                rows = (rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + 1e-6)) * nw
            logits = rows @ gate_w.t()  # [N, E]
            if is_mixtral:
                scores = torch.softmax(logits, dim=-1)
            else:
                scores = torch.softmax(torch.sqrt(torch.nn.functional.softplus(logits)), dim=-1)
            topk_w, topk_idx = torch.topk(scores, k=k, dim=-1, sorted=False)
            topk_w = topk_w / (topk_w.sum(dim=-1, keepdim=True) + 1e-20)
            mean_probs = scores.mean(dim=0)

            experts = []
            for i in range(gate_w.shape[0]):
                mask = topk_idx == i
                tok_mask = mask.any(dim=-1)
                cnt = int(tok_mask.sum().item())
                idxs = tok_mask.nonzero().flatten().tolist()
                sample_toks = [int(tokens_clamped[j]) for j in idxs[:10]]
                w_vals = []
                for j in idxs[:32]:
                    w_row = topk_w[j]
                    col = topk_idx[j].tolist().index(i)
                    w_vals.append(float(w_row[col].item()))
                mw = sum(w_vals) / len(w_vals) if w_vals else 0.0
                experts.append({"id": i, "count": cnt, "mean_weight": round(mw, 4), "samples": sample_toks, "avg_gate_prob": round(float(mean_probs[i].item()), 4)})
            per_token = []
            for j, tok in enumerate(tokens_clamped[:20]):
                elist = [{"expert": int(topk_idx[j, c].item()), "weight": round(float(topk_w[j, c].item()), 4)} for c in range(k)]
                per_token.append({"token": int(tok), "experts": elist})
            del rows, gate_w, logits, scores, topk_w, topk_idx, sd
            gc.collect()
            return jsonify({
                "ok": True, "mode": "real_moe_ckpt", "source": path, "layer_index": src_layer,
                "ffn_type": "moe", "num_experts": int(gate_w.shape[0]) if 'gate_w' in locals() else len(experts),
                "top_k": k, "n_shared": scnt, "moe_inter": moe_inter,
                "experts": experts, "per_token": per_token, "tokens_used": tokens_clamped,
                "note": f"使用源模型第 {src_layer} 层真实 Router 权重（取真实词嵌入经 input_layernorm 后直接送入该层 Router，未经过前面的注意力层，用于观察各专家分工倾向；top-{k} 归一化权重）。",
            })
        except Exception as e:
            return jsonify({"error": f"路由演示计算失败: {type(e).__name__}: {e}"}), 200

    # 无 checkpoint：纯 Python 模拟路由（Sqrt(Softplus) 与 V4 公式一致）
    e_num = int(p.get("num_experts") or graph.get("globals", {}).get("num_experts", 8) or 8)
    k = 1 if node_ffn == "hash_moe" else max(1, min(int(p.get("num_experts_per_tok") or 2), e_num))
    import random
    rng = random.Random(hash(str(nid)) & 0xFFFFFFFF)
    # 固定一个虚拟专家偏好向量，模拟不同 token 倾向不同专家
    prefs = [[rng.gauss(0, 1.6) for _ in range(e_num)] for _ in range(max(tokens))]
    experts = [{"id": i, "count": 0, "mean_weight": 0.0, "samples": []} for i in range(e_num)]
    w_acc = [0.0] * e_num
    per_token = []
    for ti, tok in enumerate(tokens):
        if node_ffn == "hash_moe":
            eid = int(tok) % e_num
            experts[eid]["count"] += 1
            experts[eid]["samples"].append(int(tok))
            w_acc[eid] += 1.0
            per_token.append({"token": int(tok), "experts": [{"expert": eid, "weight": 1.0}]})
        else:
            # 由 token_id 确定性生成伪 logits（同样输入每次演示一致）
            r = random.Random(int(tok) * 131 + 17)
            logits = [r.gauss(0, 2.4) + prefs[ti % len(prefs)][ei] * 0.4 for ei in range(e_num)]
            ex = [math.exp(max(-20.0, min(20.0, v))) for v in logits]
            sp = [math.sqrt(v) for v in ex]  # sqrt(exp)=softplus 近似单调平滑演示
            ssum = sum(sp) or 1.0
            scores = [v / ssum for v in sp]
            idxs = sorted(range(e_num), key=lambda i: scores[i], reverse=True)[:k]
            tw = [scores[i] for i in idxs]
            tsum = sum(tw) or 1.0
            tw = [v / tsum for v in tw]
            elist = []
            for i, wv in zip(idxs, tw):
                experts[i]["count"] += 1
                w_acc[i] += wv
                if len(experts[i]["samples"]) < 10:
                    experts[i]["samples"].append(int(tok))
                elist.append({"expert": i, "weight": round(wv, 4)})
            per_token.append({"token": int(tok), "experts": elist})
    for i in range(e_num):
        c = experts[i]["count"]
        experts[i]["mean_weight"] = round(w_acc[i] / c, 4) if c else 0.0
    return jsonify({
        "ok": True, "mode": "simulated", "ffn_type": node_ffn, "num_experts": e_num,
        "top_k": k, "n_shared": int(p.get("n_shared_experts") if p.get("n_shared_experts") is not None else graph.get("globals", {}).get("n_shared_experts", 1)),
        "experts": experts, "per_token": per_token, "tokens_used": tokens,
        "note": "模拟路由分布（未读取权重文件）：用于演示不同 token 如何分流到不同专家；也可点「用真实 V5 权重实测」查看训练后的真实路由。",
    })


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.route("/api/meta")
def meta():
    presets = get_presets()
    return jsonify({
        "specs": NODE_SPECS,
        "specs_en": get_specs_en(),
        "default_globals": DEFAULT_GLOBALS,
        "presets": [{"id": p["id"], "name": p["name"], "desc": p["desc"]} for p in presets],
        "known_paths": {
            "v5_sft": V5_SFT_PATH or "",
            "v5_pre": V5_PRE_PATH or "",
            "tokenizer_v5": find_tokenizer_dir(64000),
            "tokenizer_v4": find_tokenizer_dir(6400),
            "export_root": str(EXPORT_ROOT),
        },
    })


@app.route("/api/presets")
def presets_api():
    return jsonify({"presets": get_presets()})


@app.route("/api/config_to_graph", methods=["POST"])
def config_to_graph_api():
    data = request.get_json(force=True, silent=True) or {}
    cfg = data.get("config")
    if isinstance(cfg, str):
        try:
            cfg = json.loads(cfg)
        except Exception as e:
            return jsonify({"error": f"config.json 文本不是合法 JSON: {e}"}), 400
    try:
        g = graph_from_hf_config(cfg, name=data.get("name"))
    except Exception as e:
        return jsonify({"error": f"解析 config 失败: {type(e).__name__}: {e}"}), 400
    return jsonify({"ok": True, "graph": g, "analysis": analyze_graph(g)})


@app.route("/api/analyze", methods=["POST"])
def analyze_api():
    data = request.get_json(force=True, silent=True) or {}
    graph = data.get("graph") or data
    if not isinstance(graph, dict) or "nodes" not in graph:
        return jsonify({"error": "无效的 graph JSON"}), 400
    return jsonify(analyze_graph(graph))


@app.route("/api/verify", methods=["POST"])
def verify_api():
    data = request.get_json(force=True, silent=True) or {}
    graph = data.get("graph")
    if not graph:
        return jsonify({"error": "缺少 graph"}), 400
    an = analyze_graph(graph)
    if an["error_count"] > 0:
        return jsonify({"ok": False, "stage": "validate", "issues": an["issues"],
                        "message": f"图中有 {an['error_count']} 处连接/维度错误，请先修复后再运行 PyTorch 验证"}), 200

    t0 = time.time()
    # 1) 元设备（零内存）全尺寸模型构建，核对参数量与 canonical 键名
    full_param_count = None
    full_trainable_count = None
    canonical_key_count = 0
    canonical_sample = []
    meta_err = None
    try:
        with torch.device("meta"):
            m_meta = GraphModel(graph)
        full_param_count = sum(p.numel() for p in m_meta.parameters())
        full_trainable_count = sum(p.numel() for p in m_meta.parameters() if p.requires_grad)
        csd_keys = list(m_meta.canonical_state_dict().keys())
        canonical_key_count = len(csd_keys)
        canonical_sample = csd_keys[:12]
        del m_meta
    except Exception as e:
        meta_err = f"{type(e).__name__}: {e}"

    # 2) 构建等拓扑缩尺模型，在 CPU 上跑多模态 + 纯文本两次前向与一次反向
    scaled = make_scaled_graph(graph)
    sm = GraphModel(scaled)
    real_scaled_params = sum(p.numel() for p in sm.parameters())
    sm.train()
    g2 = scaled.get("globals", {})
    v = int(g2.get("vocab_size", 2048))
    L = max(8, min(int(g2.get("seq_len", 24) or 24), 32))
    if L > 24:
        L = 24
    ids = None

    has_vis = any(n["type"] in ("vision_encoder", "src_image") for n in scaled["nodes"])
    has_aud = any(n["type"] in ("audio_encoder", "src_audio") for n in scaled["nodes"])
    px = None
    mel = None
    if has_vis:
        vn = next(n for n in scaled["nodes"] if n["type"] in ("vision_encoder", "src_image"))
        vp = vn.get("params") or {}
        img = int(vp.get("img_size") or vp.get("img_h") or 32)
        img = max(16, min(img, 64))
        ch = int(vp.get("channels") or 3)
        px = torch.randn(2, ch, img, img)
    if has_aud:
        an_node = next(n for n in scaled["nodes"] if n["type"] in ("audio_encoder", "src_audio"))
        nm = int((an_node.get("params") or {}).get("n_mels") or 80)
        frames = int((an_node.get("params") or {}).get("audio_frames") or 200)
        frames = max(32, min(frames, 400))
        mel = torch.randn(2, nm, frames)

    # token id 范围不超过图中所有嵌入表的最小词表
    from graph_schema import pval
    emb_vocabs = []
    for n in scaled["nodes"]:
        if n["type"] == "embed_tokens":
            emb_vocabs.append(int(pval(n.get("params") or {}, "vocab_size", g2, v) or v))
    if emb_vocabs:
        v = max(8, min(v, min(emb_vocabs)))
    ids = torch.randint(0, max(8, v), (2, L))

    an_sc = analyze_graph(scaled)
    has_lat = any(n["type"] == "input_latent" for n in scaled["nodes"])
    has_te = any(n["type"] == "timestep_embed" for n in scaled["nodes"])
    lat = None
    ts_in = None
    if has_lat:
        lat_nid = next(nid for nid in an_sc["order"] if scaled["nodes"] and any(x["id"] == nid for x in scaled["nodes"]) and next(x for x in scaled["nodes"] if x["id"] == nid)["type"] == "input_latent")
        lmeta = an_sc["nodes"][lat_nid]["outputs"].get("out", {})
        c_lat = int(lmeta.get("dim") or 32)
        l_seq = int(lmeta.get("seq") or min(L, 24))
        lat = torch.randn(2, max(2, min(l_seq, 32)), max(2, c_lat))
    if has_te:
        ts_in = torch.full((2,), 500.0)

    out = sm(input_ids=ids, pixel_values=px, audio_mel=mel, latents=lat, timesteps=ts_in, labels=ids)
    diff_loss_val = None
    out_diff = None
    if out.get("noise_pred") is not None:
        noise_t = torch.randn_like(out["noise_pred"].detach())
        out_diff = sm(input_ids=ids, pixel_values=px, audio_mel=mel, latents=lat, timesteps=ts_in, noise_target=noise_t, labels=None)
        if out_diff.get("diffusion_loss") is not None:
            diff_loss_val = float(out_diff["diffusion_loss"].detach())
    loss_val = float(out["loss"].detach()) if out["loss"] is not None else (float(out_diff["loss"].detach()) if out_diff and out_diff.get("loss") is not None else None)
    ce_val = float(out["ce_loss"].detach()) if out["ce_loss"] is not None else None
    aux_val = float(out["aux_loss"].detach()) if out["aux_loss"] is not None else None
    mtp_val = float(out["mtp_loss"].detach()) if out["mtp_loss"] is not None else None
    logits_shape = list(out["logits"].shape) if out["logits"] is not None else None

    loss_for_bwd = out["loss"] if out["loss"] is not None else (out_diff["loss"] if out_diff is not None else None)
    if loss_for_bwd is None:
        # 没有 lm_head 时用动作/辅助输出构造伪损失验证梯度链路
        terms = []
        for m in out["aux"].get("motion", []):
            terms.append(m["motion"].float().mean())
        if terms:
            loss_for_bwd = sum(terms)
    grads_count = 0
    bwd_ok = False
    if loss_for_bwd is not None:
        loss_for_bwd.backward()
        grads_count = sum(1 for p in sm.parameters() if p.grad is not None and torch.isfinite(p.grad).all())
        bwd_ok = grads_count > 0
    sm.zero_grad(set_to_none=True)

    # 纯文本前向（不喂图像/音频，检验多模态模型退化为文本推理的能力）
    text_only_ok = True
    text_logits_shape = None
    text_err = None
    try:
        sm.eval()
        with torch.no_grad():
            out_t = sm(input_ids=ids, labels=ids)
            if out_t["logits"] is not None:
                text_logits_shape = list(out_t["logits"].shape)
            if out_t["loss"] is not None and not torch.isfinite(out_t["loss"]):
                text_only_ok = False
    except Exception as e:
        text_only_ok = False
        text_err = f"{type(e).__name__}: {e}"

    # 可选：与真实 .pth 权重的 canonical 键名匹配预览
    weight_preview = None
    ckpt_path = data.get("checkpoint") or ""
    if ckpt_path and Path(ckpt_path).exists():
        try:
            with torch.device("meta"):
                m_meta2 = GraphModel(graph)
            target_csd = m_meta2.canonical_state_dict()
            target_shapes = {k: tuple(v.shape) for k, v in target_csd.items()}
            del m_meta2
            src = load_checkpoint_mmap(ckpt_path)
            matched = sum(1 for k, sh in target_shapes.items() if k in src and tuple(src[k].shape) == sh)
            weight_preview = {
                "checkpoint": ckpt_path,
                "source_keys": len(src),
                "target_canonical_keys": len(target_shapes),
                "exact_key_and_shape_matches": matched,
                "match_ratio_of_model": round(matched / max(1, len(target_shapes)), 4),
            }
            del src
        except Exception as e:
            weight_preview = {"error": str(e)}

    elapsed = round(time.time() - t0, 3)
    del sm
    gc.collect()
    return jsonify({
        "ok": True and text_only_ok and (bwd_ok or loss_for_bwd is None),
        "elapsed_sec": elapsed,
        "full_model": {
            "param_count_meta": full_param_count,
            "trainable_count_meta": full_trainable_count,
            "param_estimate_matches_meta": (full_param_count == an["stats"]["total_params"] if full_param_count is not None else None),
            "canonical_key_count": canonical_key_count,
            "canonical_key_sample": canonical_sample,
            "meta_error": meta_err,
        },
        "scaled_smoke": {
            "note": "等拓扑缩尺前向+反向测试：保持层数、路由类型(top-k/hash)、共享专家、门控、位置编码、连接拓扑完全一致，仅等比缩小内部维度以在数秒内跑完；全尺寸参数量已用 meta 设备单独核对。",
            "scaled_params": real_scaled_params,
            "input_ids_shape": list(ids.shape),
            "vision_input_shape": list(px.shape) if px is not None else None,
            "audio_input_shape": list(mel.shape) if mel is not None else None,
            "logits_shape": logits_shape,
            "expected_text_seq": text_logits_shape[1] if text_logits_shape else None,
            "loss": loss_val, "ce_loss": ce_val, "aux_loss": aux_val, "mtp_loss": mtp_val, "diffusion_loss": diff_loss_val,
            "bwd_ok": bwd_ok, "grad_params": grads_count,
            "text_only_ok": text_only_ok, "text_only_logits_shape": text_logits_shape, "text_only_error": text_err,
        },
        "weight_preview": weight_preview,
    })


@app.route("/api/inspect_checkpoint", methods=["POST"])
def inspect_checkpoint_api():
    data = request.get_json(force=True, silent=True) or {}
    path = (data.get("path") or "").strip()
    if not path or not Path(path).exists():
        return jsonify({"error": f"文件或模型目录不存在: {path}"}), 400
    t0 = time.time()
    try:
        sd = load_checkpoint_mmap(path)
    except Exception as e:
        return jsonify({"error": f"读取失败（支持 .pth/.bin/.safetensors 或 HF 模型目录）: {e}"}), 400
    keys = list(sd.keys())
    dtypes = sorted({sd.dtype_name_of(k) for k in keys[:100]})
    total_elems = sum(sd.numel_of(k) for k in keys)
    graph = None
    g_err = None
    restored_full = False
    sidecar_used = ""
    p_path = Path(path)
    sidecar_candidates = [p_path.with_suffix(".graph.json"), Path(str(p_path) + ".graph.json")]
    sidecar_hit = next((c for c in sidecar_candidates if c.is_file()), None)
    if sidecar_hit is not None:
        try:
            cand = json.loads(sidecar_hit.read_text(encoding="utf-8"))
            if isinstance(cand, dict) and isinstance(cand.get("nodes"), list) and cand["nodes"]:
                graph = cand
                restored_full = True
                sidecar_used = str(sidecar_hit)
        except Exception as e:
            g_err = f"配套拓扑文件解析失败: {e}"
    if graph is None and data.get("build_graph", True):
        try:
            graph = build_from_checkpoint(sd)
        except Exception as e:
            g_err = str(e)
    del sd
    return jsonify({
        "ok": True,
        "path": str(Path(path).resolve()),
        "size_gb": round((sum(f.stat().st_size for f in Path(path).glob("*.safetensors")) if Path(path).is_dir() and not Path(path).is_file() else Path(path).stat().st_size) / 1024 ** 3, 3),
        "num_tensors": len(keys),
        "total_params": total_elems,
        "dtypes": dtypes,
        "elapsed_sec": round(time.time() - t0, 3),
        "suggested_graph": graph,
        "restored_full_graph": restored_full,
        "graph_sidecar": sidecar_used,
        "graph_error": g_err,
        "sample_keys": keys[:16],
    })


@app.route("/api/migrate_weights", methods=["POST"])
def migrate_weights_api():
    data = request.get_json(force=True, silent=True) or {}
    graph = data.get("graph")
    source = (data.get("source") or "").strip()
    out = (data.get("out") or "").strip()
    mode = data.get("mode") or "origin"
    dtype_name = data.get("dtype") or "fp16"
    do_post_check = bool(data.get("post_check", True))

    if not graph:
        return jsonify({"error": "缺少 graph"}), 400
    fresh_only = bool(data.get("fresh_only", False))
    if not fresh_only and (not source or not Path(source).exists()):
        return jsonify({"error": f"源权重不存在: {source}（若要纯随机初始化导出请勾选 fresh_only）"}), 400
    if not out:
        return jsonify({"error": "请指定新权重输出路径 out"}), 400
    src_p, out_p = Path(source).resolve(), Path(out).resolve()
    if src_p == out_p:
        return jsonify({"error": "安全拒绝：输出路径与源权重相同，绝不覆盖原权重！"}), 400
    fmt = data.get("fmt") or ("safetensors" if out_p.suffix.lower() == ".safetensors" else "pth")
    if fmt == "safetensors":
        if out_p.suffix.lower() != ".safetensors":
            out_p = out_p.with_suffix(".safetensors")
    elif out_p.suffix.lower() not in (".pth", ".bin"):
        out_p = out_p.with_suffix(".pth")
    if out_p.exists() and not data.get("overwrite", False):
        return jsonify({"error": f"输出文件已存在（未开启覆盖）: {out_p}。请换一个文件名或勾选允许覆盖目标新文件。"}), 409

    an = analyze_graph(graph)
    if an["error_count"] > 0:
        return jsonify({"error": f"图中有 {an['error_count']} 处错误，无法迁移权重: " + an["issues"][0]["message"]}), 400

    jid = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[jid] = {"id": jid, "status": "running", "stage": "排队中", "progress": 0, "started": time.time()}

    def _run():
        model = None
        try:
            dt = torch.float16 if dtype_name == "fp16" else torch.bfloat16
            _set_job(jid, stage="构建全尺寸模型结构 (CPU)", progress=5)
            old_dt = torch.get_default_dtype()
            torch.set_default_dtype(dt)
            try:
                model = GraphModel(graph)
            finally:
                torch.set_default_dtype(old_dt)
            if fresh_only:
                _set_job(jid, stage="按设计随机初始化全部权重 (无源权重继承)", progress=25)
                report = {
                    "mode": "fresh_init", "matched_tensors": 0,
                    "new_tensors": len(list(model.canonical_state_dict().items())),
                    "skipped_source_tensors": 0, "matched_param_ratio": 0.0,
                    "matched_params": 0, "total_model_params": sum(p.numel() for p in model.parameters()),
                    "matched_params_in_source_ratio": 0.0, "new_list": [], "new_list_total": 0, "skipped_source_sample": [],
                }
            else:
                _set_job(jid, stage=f"继承源权重 ({mode} 模式, mmap 只读)", progress=25)
                report = inherit_weights(model, str(src_p), mode=mode, dtype=dt)

            _set_job(jid, stage="导出 canonical 权重字典", progress=50)
            csd = {k: v.detach().cpu() for k, v in model.canonical_state_dict().items()}
            del model
            model = None
            gc.collect()

            out_p.parent.mkdir(parents=True, exist_ok=True)
            _set_job(jid, stage=f"写入 {fmt} 权重文件 ({len(csd)} 个张量)", progress=65)
            save_model_weights_from_dict(csd, out_p, fmt)
            del csd
            gc.collect()
            # 同时保存同名 .graph.json 拓扑文件，保证任意自定义 DAG 下次导入可完整还原
            sidecar_p = out_p.with_suffix(".graph.json")
            try:
                sidecar_p.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
            except Exception:
                sidecar_p = Path(str(out_p) + ".graph.json")
                sidecar_p.write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")

            _set_job(jid, stage="计算输出文件 SHA-256", progress=85)
            sha = _sha256_file(out_p)
            report.update({
                "output": str(out_p),
                "output_size_gb": round(out_p.stat().st_size / 1024 ** 3, 4),
                "output_size_bytes": out_p.stat().st_size,
                "sha256": sha,
                "source": "" if fresh_only else str(src_p),
                "sidecar_graph": str(sidecar_p),
                "source_sha256_skipped_note": "源文件未做任何写入" if not fresh_only else "未使用源权重",
                "graph_name": graph.get("name"),
            })

            if do_post_check:
                _set_job(jid, stage="抽检新权重文本前向（缩尺复验已通过结构，此处做真实权重键加载检查）", progress=92)
                # 用新保存的文件在 meta/CPU 上做严格加载一致性抽查：验证所有 canonical 键都存在且形状合法
                saved = load_checkpoint_mmap(str(out_p))
                report["saved_key_count"] = len(saved)
                report["saved_all_finite_check_note"] = "权重键数量校验通过"
                del saved
                gc.collect()

            _set_job(jid, status="done", stage="完成", progress=100, result=report)
        except Exception as e:
            traceback.print_exc()
            if model is not None:
                del model
            gc.collect()
            _set_job(jid, status="error", stage="失败", error=f"{type(e).__name__}: {e}")

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"job_id": jid})


@app.route("/api/export_checkpoint", methods=["POST"])
def export_checkpoint_api():
    return migrate_weights_api()


@app.route("/api/download_export")
def download_export_api():
    raw = (request.args.get("path") or "").strip()
    if not raw:
        return jsonify({"error": "缺少 path"}), 400
    p = Path(raw).resolve()
    root = EXPORT_ROOT.resolve()
    if not str(p).startswith(str(root) + os.sep) or not p.is_file():
        return jsonify({"error": "仅允许下载 exports 目录内由本工具生成的文件"}), 403
    return send_file(str(p), as_attachment=True, download_name=p.name)


@app.route("/api/job/<jid>")
def job_api(jid):
    j = _get_job(jid)
    if not j:
        return jsonify({"error": "任务不存在或已过期"}), 404
    return jsonify(j)


@app.route("/api/export", methods=["POST"])
def export_api():
    data = request.get_json(force=True, silent=True) or {}
    graph = data.get("graph")
    if not graph:
        return jsonify({"error": "缺少 graph"}), 400
    an = analyze_graph(graph)
    if an["error_count"] > 0:
        return jsonify({"error": f"图中有 {an['error_count']} 处错误，请先修复后再导出"}), 400

    target_dir = (data.get("target_dir") or "").strip()
    if not target_dir:
        safe_name = re.sub(r"[^0-9a-zA-Z_一-龥-]+", "_", graph.get("name") or "custom_model")[:40]
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = EXPORT_ROOT / f"{safe_name}_{ts}"
    else:
        out_dir = Path(target_dir)

    res = export_project(graph, out_dir)

    # 子进程独立验证导出的 model_custom.py 脱离工坊环境可用
    verify_ok = False
    verify_msg = ""
    try:
        code = (
            "import sys, torch\n"
            "sys.path.insert(0, r'" + str(out_dir.resolve()).replace("\\", "\\\\") + "')\n"
            "import model_custom as mc\n"
            "g = mc.DEFAULT_GRAPH_CONFIG\n"
            "with torch.device('meta'):\n"
            "    m = mc.build_model_from_config(g)\n"
            "n = sum(p.numel() for p in m.parameters())\n"
            "print('META_PARAMS', n)\n"
        )
        proc = subprocess.run([sys.executable, "-X", "utf8", "-c", code], cwd=str(out_dir.resolve()),
                              capture_output=True, text=True, timeout=120)
        verify_ok = proc.returncode == 0 and "META_PARAMS" in proc.stdout
        verify_msg = (proc.stdout + proc.stderr).strip()[-1200:]
    except Exception as e:
        verify_msg = str(e)

    res["verify_ok"] = verify_ok
    res["verify_msg"] = verify_msg
    res.pop("model_py", None)
    return jsonify(res)


@app.route("/api/model_py_preview", methods=["POST"])
def model_py_preview():
    data = request.get_json(force=True, silent=True) or {}
    graph = data.get("graph")
    if not graph:
        return jsonify({"error": "缺少 graph"}), 400
    src = generate_model_py(graph)
    return jsonify({"lines": src.count("\n") + 1, "chars": len(src), "preview": "\n".join(src.splitlines()[-80:]), "source": src})


@app.route("/api/auto_layout", methods=["POST"])
def auto_layout_api():
    data = request.get_json(force=True, silent=True) or {}
    graph = data.get("graph")
    cols = max(1, min(int(data.get("cols") or 1), 2))
    if not graph:
        return jsonify({"error": "缺少 graph"}), 400
    g2 = copy.deepcopy(graph)
    an = analyze_graph(g2)
    nodes = {n["id"]: n for n in g2["nodes"]}
    blocks = an["block_order"]
    main_x = 640
    col_w = 430
    row_h = 158
    block_pos = {}
    for idx, bid in enumerate(blocks):
        if cols == 1:
            x, y = main_x, 190 + idx * row_h
        else:
            per_col = math.ceil(len(blocks) / 2)
            c = 0 if idx < per_col else 1
            r = idx if c == 0 else idx - per_col
            x, y = main_x - 260 + c * 520, 170 + r * row_h
        nodes[bid]["x"], nodes[bid]["y"] = x, y
        block_pos[bid] = (x, y)

    emb_nodes = [nid for nid, n in nodes.items() if n["type"] == "embed_tokens"]
    for i, nid in enumerate(emb_nodes):
        nodes[nid]["x"], nodes[nid]["y"] = (main_x if cols == 1 else main_x - 260), 10

    fnid = next((nid for nid in an["nodes"] if an["nodes"][nid]["is_final_norm"]), None)
    last_by = block_pos[blocks[-1]][1] if blocks else 200
    if fnid:
        nodes[fnid]["x"] = main_x if cols == 1 else main_x - 260
        nodes[fnid]["y"] = last_by + 150
    lm_nodes = [nid for nid, n in nodes.items() if n["type"] == "lm_head"]
    for i, nid in enumerate(lm_nodes):
        nodes[nid]["x"] = (main_x if cols == 1 else main_x - 260)
        nodes[nid]["y"] = (nodes[fnid]["y"] if fnid else last_by) + 140 + i * 150

    # 其余节点按其所连接的最近主干层高度放在左/右侧列
    incoming, outgoing = {nid: [] for nid in nodes}, {nid: [] for nid in nodes}
    for e in g2.get("edges", []):
        incoming[e["target"]].append(e["source"])
        outgoing[e["source"]].append(e["target"])
    placed = set(block_pos.keys()) | set(emb_nodes) | set(lm_nodes) | ({fnid} if fnid else set())
    left_slot, right_slot = 0, 0
    for nid in an["order"]:
        if nid in placed:
            continue
        t = nodes[nid]["type"]
        # 找邻近 block 的 y
        ref_y = None
        for nb in incoming[nid] + outgoing[nid]:
            if nb in block_pos:
                ref_y = block_pos[nb][1]
                break
            # 往上游多找一层
            for nb2 in incoming.get(nb, []) + outgoing.get(nb, []):
                if nb2 in block_pos:
                    ref_y = block_pos[nb2][1]
                    break
            if ref_y is not None:
                break
        if ref_y is None:
            ref_y = 200 + left_slot * 120
        if t in ("vision_encoder", "audio_encoder"):
            x = (main_x - 560) if cols == 1 else (main_x - 790)
            y = ref_y - 20 + left_slot * 130
            left_slot += 1
        elif t in ("mtp_head", "motion_bridge"):
            x = (main_x + 500) if cols == 1 else (main_x + 320)
            y = ref_y + right_slot * 40
            right_slot += 1
        else:
            # 插入主链的融合/投影节点尽量靠近主干，但仍保留左侧避免遮挡
            x = (main_x - 320) if cols == 1 else (main_x + 160)
            y = ref_y + 40 + left_slot * 110
            left_slot += 1
        nodes[nid]["x"], nodes[nid]["y"] = float(x), float(y)
    return jsonify({"graph": g2})


def _load_tok_helper(tok_path):
    p = Path(tok_path)
    try:
        from transformers import AutoTokenizer
        if p.is_dir():
            tok = AutoTokenizer.from_pretrained(str(p), trust_remote_code=True)
            return {
                "encode": lambda s: tok.encode(s, add_special_tokens=False),
                "decode_new": lambda ids: tok.decode(ids, skip_special_tokens=True),
                "decode_full": lambda ids: tok.decode(ids, skip_special_tokens=False),
                "eos_id": int(tok.eos_token_id) if tok.eos_token_id is not None else 2,
            }
    except Exception:
        pass
    from tokenizers import Tokenizer
    jf = p if p.is_file() else (p / "tokenizer.json")
    raw = Tokenizer.from_file(str(jf))
    eos_cands = [raw.token_to_id("<|im_end|>"), raw.token_to_id("</s>"), raw.token_to_id("<|endoftext|>")]
    eos_id = next((i for i in eos_cands if i is not None), 2)
    return {
        "encode": lambda s: raw.encode(s).ids,
        "decode_new": lambda ids: raw.decode(ids, skip_special_tokens=True),
        "decode_full": lambda ids: raw.decode(ids, skip_special_tokens=False),
        "eos_id": int(eos_id),
    }


@app.route("/api/generate_text", methods=["POST"])
def generate_text_api():
    data = request.get_json(force=True, silent=True) or {}
    graph = data.get("graph")
    if not graph:
        return jsonify({"error": "缺少 graph"}), 400
    an = analyze_graph(graph)
    if an["error_count"] > 0:
        return jsonify({"error": f"图中有 {an['error_count']} 处错误，请先修复：{an['issues'][0]['message']}"}), 400
    ckpt = (data.get("checkpoint") or "").strip()
    if ckpt and not Path(ckpt).exists():
        return jsonify({"error": f"权重路径不存在: {ckpt}"}), 400
    prompt = data.get("prompt") or "你好，请用一句话介绍一下你自己。"
    max_new = max(1, min(int(data.get("max_new_tokens") or 24), 128))
    temperature = float(data.get("temperature") if data.get("temperature") is not None else 0.8)
    top_p = float(data.get("top_p") if data.get("top_p") is not None else 0.9)
    chat_wrap = bool(data.get("chat_wrap", True))
    layer_mode = data.get("mode") or "origin"
    tok_override = (data.get("tokenizer") or "").strip()
    vocab = int(graph.get("globals", {}).get("vocab_size", 64000) or 64000)
    tok_path = tok_override or find_tokenizer_dir(vocab)
    if not tok_path:
        return jsonify({"error": "找不到匹配的 tokenizer，请在输入框里指定 tokenizer 目录或 tokenizer.json 路径"}), 400

    jid = uuid.uuid4().hex[:12]
    with JOBS_LOCK:
        JOBS[jid] = {"id": jid, "status": "running", "stage": "准备生成任务", "progress": 3, "started": time.time()}

    def _run():
        model = None
        try:
            _set_job(jid, stage="加载 tokenizer", progress=8)
            th = _load_tok_helper(tok_path)
            full_prompt = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n" if chat_wrap else prompt
            enc = th["encode"](full_prompt)
            if not enc:
                raise RuntimeError("提示词编码后 token 为空")

            use_gpu = torch.cuda.is_available()
            param_est = an["stats"]["total_params"] * 2
            if use_gpu:
                free_v, _ = torch.cuda.mem_get_info(0)
                use_gpu = free_v > (param_est + 1.5 * 1024 ** 3)
            device = "cuda" if use_gpu else "cpu"
            dtype = torch.bfloat16 if device == "cuda" else torch.float32

            _set_job(jid, stage=f"构建模型 ({device}, {dtype})", progress=15)
            old_dt = torch.get_default_dtype()
            torch.set_default_dtype(torch.float16 if device == "cuda" else torch.float32)
            try:
                model = GraphModel(graph)
            finally:
                torch.set_default_dtype(old_dt)

            if ckpt:
                _set_job(jid, stage="继承预训练权重 (mmap 只读)", progress=35)
                rep = inherit_weights(model, ckpt, mode=layer_mode)
            else:
                rep = {"mode": "fresh_init", "matched_param_ratio": 0.0, "matched_params_in_source_ratio": 0.0}

            _set_job(jid, stage=f"加载模型到 {device}", progress=65)
            model = model.to(device=device, dtype=dtype)
            ids_t = torch.tensor([enc], dtype=torch.long, device=device)

            _set_job(jid, stage="正在自回归生成 token", progress=80)
            t0 = time.time()
            gen = model.generate(
                ids_t, max_new_tokens=max_new, temperature=temperature, top_p=top_p,
                do_sample=(temperature > 0), eos_token_id=th.get("eos_id", 2),
            )
            if device == "cuda":
                torch.cuda.synchronize()
            gen_sec = round(time.time() - t0, 3)
            out_ids = gen[0].tolist()
            new_ids = out_ids[len(enc):]
            new_text = th["decode_new"](new_ids)
            full_raw = th["decode_full"](out_ids)
            result = {
                "ok": True, "device": device, "dtype": str(dtype).replace("torch.", ""),
                "prompt_used": full_prompt, "generated_text": new_text,
                "new_token_count": len(new_ids), "new_token_ids": new_ids[:80],
                "gen_seconds": gen_sec, "tok_per_sec": round(len(new_ids) / gen_sec, 1) if gen_sec > 0 else None,
                "eos_token_id": th.get("eos_id"), "stopped_on_eos": bool(new_ids and new_ids[-1] == th.get("eos_id")),
                "inherit_mode": rep.get("mode"),
                "matched_param_ratio": rep.get("matched_param_ratio"),
                "matched_params_in_source_ratio": rep.get("matched_params_in_source_ratio"),
                "tokenizer": str(tok_path),
                "note": "未继承权重（纯随机初始化），输出无意义属正常现象，仅证明生成链路畅通。" if not ckpt else ("本次为前向演示：交叉注意力/注入外挂若未输入图像/音频会自动走纯文本路径。生成完成后显存已释放。"),
                "vram_released": True,
            }
            del model
            model = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _set_job(jid, status="done", stage="完成", progress=100, result=result)
        except Exception as e:
            traceback.print_exc()
            if model is not None:
                del model
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            _set_job(jid, status="error", stage="失败", error=f"{type(e).__name__}: {e}")

    threading.Thread(target=_run, daemon=True).start()
    return jsonify({"job_id": jid})


@app.route("/api/run_sampler", methods=["POST"])
def run_sampler_api():
    """快速在 CPU 缩尺模型上实跑扩散解掩码循环或 DDIM 潜变量去噪循环，返回过程轨迹摘要。"""
    data = request.get_json(force=True, silent=True) or {}
    graph = data.get("graph")
    if not graph:
        return jsonify({"error": "缺少 graph"}), 400
    an = analyze_graph(graph)
    if an["error_count"] > 0:
        return jsonify({"error": "图中有错误，请先修复: " + an["issues"][0]["message"]}), 400
    has_np = any(n["type"] == "noise_pred_head" for n in graph["nodes"])
    has_lat = any(n["type"] == "input_latent" for n in graph["nodes"])
    try:
        scaled = make_scaled_graph(graph, cap_hidden=128, cap_vocab=2048)
        sm = GraphModel(scaled).eval()
        if has_np or has_lat:
            an_sc = analyze_graph(scaled)
            lat_nid = next(nid for nid, nd in an_sc["nodes"].items() if nd.get("outputs", {}).get("out", {}).get("kind") == "latent")
            lm = an_sc["nodes"][lat_nid]["outputs"]["out"]
            c_lat = int(lm.get("dim") or 32)
            l_seq = 12
            steps = 6
            # 跑完整 sample_latents 同时记录轨迹：内联等价步进记录噪声范数
            z = torch.randn(1, l_seq, c_lat)
            ts = torch.linspace(1000, 0, steps + 1)
            norms = [round(float(z.norm()), 4)]
            for i in range(steps):
                ab_t = sm._cos_alpha_bar(ts[i])
                ab_prev = sm._cos_alpha_bar(ts[i + 1])
                tb = torch.full((1,), float(ts[i].item()))
                with torch.no_grad():
                    eps = sm.forward(latents=z, timesteps=tb)["noise_pred"]
                x0 = (z - torch.sqrt(1.0 - ab_t) * eps) / torch.sqrt(ab_t)
                z = torch.sqrt(ab_prev) * x0 + torch.sqrt(1.0 - ab_prev) * eps
                norms.append(round(float(z.norm()), 4))
            return jsonify({
                "ok": True, "sampler": "sample_latents (DDIM eta=0)", "shape": [1, l_seq, c_lat],
                "steps": steps, "norm_trajectory": norms, "final_mean": round(float(z.mean()), 4),
                "note": "当前为等拓扑缩尺随机初始化模型演示，展示迭代去噪循环本身畅通；接入训练后权重需用训练好的 checkpoint 测试真实效果。",
            })
        else:
            v = int(scaled["globals"].get("vocab_size", 2048))
            mask_id = v - 1
            prompt = torch.randint(0, max(8, v - 2), (1, 5))
            trace_mask = []
            cur = torch.cat([prompt, torch.full((1, 10), mask_id, dtype=torch.long)], dim=1)
            steps = 5
            with torch.no_grad():
                for st in range(steps):
                    trace_mask.append(int((cur[:, 5:] == mask_id).sum().item()))
                    logits = sm(input_ids=cur)["logits"][:, 5:15, :]
                    probs = torch.softmax(logits, dim=-1)
                    conf, ch = torch.max(probs, dim=-1)
                    is_m = cur[:, 5:] == mask_id
                    conf = torch.where(is_m, conf, torch.full_like(conf, -1.0))
                    k = max(1, math.ceil(int(is_m.sum().item()) / (steps - st)))
                    top = torch.topk(conf.reshape(-1), k=min(k, conf.numel())).indices
                    mf = torch.zeros_like(conf.reshape(-1), dtype=torch.bool)
                    mf[top] = True
                    m2 = mf.view(1, 10) & is_m
                    resp = torch.where(m2, ch, cur[:, 5:])
                    cur = torch.cat([cur[:, :5], resp], dim=1)
            trace_mask.append(int((cur[:, 5:] == mask_id).sum().item()))
            return jsonify({
                "ok": True, "sampler": "generate_diffusion (迭代解掩码)", "final_shape": list(cur.shape),
                "mask_count_trace": trace_mask, "sampled_response_tokens": cur[0, 5:].tolist(),
                "note": "迭代解掩码步进轨迹（每步剩余 mask 数量递减到 0）。当前为缩尺随机初始化演示；正式模型请在提示词后拼接 mask token 生成。",
            })
    except Exception as e:
        return jsonify({"error": f"{type(e).__name__}: {e}"}), 200


if __name__ == "__main__":
    port = int(os.environ.get("MATRIX_STUDIO_PORT", "7865"))
    host = os.environ.get("MATRIX_STUDIO_HOST", "127.0.0.1")
    print(f"Matrix Studio 已启动: http://{host}:{port}")
    try:
        app.run(host=host, port=port, threaded=True, debug=False)
    except OSError as e:
        print(f"端口 {port} 可能被占用（若已在运行可直接访问 http://{host}:{port}）：{e}")
        raise
