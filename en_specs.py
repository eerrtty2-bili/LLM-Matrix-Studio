"""NODE_SPECS 英文翻译规格（默认英文 UI 使用）。"""
from __future__ import annotations

import copy

from graph_schema import NODE_SPECS

NODE_EN = {
    "delta_block": ("Linear Recurrent · Gated DeltaNet", "Gated DeltaNet-style gated delta linear attention (residual included, no FFN). Fixed-size matrix state S; mixes with Softmax blocks for hybrid architectures (BabyLM-style comparison). Pure PyTorch reference loop, no external kernels."),
    "embed_tokens": ("Token Embedding", "Maps input_ids [B, L] to hidden states [B, L, D]. Set custom vocab/hidden independently."),
    "transformer_block": ("Transformer Block", "Pre/Post-Norm causal or bidirectional self-attention + FFN. Connect left ctx port for cross-attention; hidden supports multiple incoming wires."),
    "linear_proj": ("Linear Projection", "Y = xW (+b) dimension change. Edge width updates with output dimension."),
    "rms_norm": ("RMSNorm", "Root-mean-square normalization. Last RMSNorm before LM Head maps to model.norm.weight."),
    "layer_norm": ("LayerNorm", "Standard LayerNorm with weight and bias (2D params). Complements RMSNorm for building custom blocks."),
    "activation": ("Activation", "Elementwise activation or softmax. Zero parameters; dimension unchanged."),
    "dropout": ("Dropout", "Randomly zeroes activations during training only. Zero parameters."),
    "conv1d_seq": ("Temporal Conv1D", "1D convolution along sequence dimension (padded to ceil(L/stride)). Great for gated conv / TCN / hybrid blocks."),
    "binary_op": ("Binary Op / MatMul", "Elementwise add/mul/sub/div or matmul (a @ b). Shape inferred via real tensor probe."),
    "expr_node": ("Tensor Expression", "Write tensor expressions combining inputs a/b/c and scalars p0..p2. Examples: a + p0 * torch.tanh(b), a * torch.sigmoid(b), torch.cat([a, b], dim=-1)."),
    "merge_add": ("Residual Add", "out = scale_a*a + scale_b*b. Auto-projects b when widths differ; broadcasts [B,1,D] condition vectors."),
    "merge_concat": ("Channel Concat", "Concatenates along last dim: output dim = dim_a + dim_b. Chain with a Linear projection."),
    "cross_attn_adapter": ("Cross-Attention Adapter", "Uses hidden as Query to attend context (K/V). tanh(gate) initialized to 0 keeps pretrained outputs unchanged at init."),
    "token_concat_inject": ("Token Sequence Inject", "LLaVA-style: prepends/appends modality tokens to text sequence. LM Head strips non-text tokens for loss."),
    "vision_encoder": ("Vision Encoder (ViT)", "Offline-ready ViT + MLP projector. Takes pixel_values [B,3,H,W] (or wired pixels) and outputs image tokens."),
    "audio_encoder": ("Audio Encoder (Mel)", "Conv1D temporal downsampling + Transformer + projector. Takes audio_mel [B, n_mels, T] and outputs audio tokens."),
    "lm_head": ("LM Head (Logits)", "Projects to vocab_size logits [B, L_text, V]. Automatically strips injected non-text tokens; computes CE loss when labels given."),
    "mtp_head": ("MTP Multi-Token Head", "Predicts depth extra future tokens (auxiliary training loss; optional at inference). Key-compatible with mtp.mtp_proj."),
    "motion_bridge": ("64D Bridge / Motion Head", "Taps hidden states from any layer, compresses to bridge_dim (64D), GRU temporal head predicting motion channels + emotion logits."),
    "src_ids": ("Input Source · Token IDs", "Explicit model input input_ids [B, L] (int64). Wire into Embedding ids port."),
    "src_image": ("Input Source · Images", "Explicit model input pixel_values [B, C, H, W]. Wire into Vision Encoder pixels port."),
    "src_audio": ("Input Source · Audio Mel", "Explicit model input audio_mel [B, n_mels, T]. Wire into Audio Encoder mel port."),
    "matrix_block": ("Matrix Block (Width-Tunable)", "Mid-level block: Linear-Act-Linear or SwiGLU (gate/up/down) with custom input/inner/output widths, residual & pre-norm. Supports multi-input hidden."),
    "loop_in": ("Loop Body Input (loop_in)", "Entry port inside a loop body: receives hidden passed into each iteration."),
    "loop_out": ("Loop Body Output (loop_out)", "Exit port inside a loop body: output passed to the next iteration."),
    "loop_block": ("Loop Block (Weight-Shared / Recurrent)", "Runs an inner subgraph T times. Share weights across iterations (LoopLM / Universal Transformer style) or independent per-step weights; optional step position encoding."),
    "nnt_block": ("NNT Cell Network Block", "A rows×cols grid of Transformer cells, each keeping its own per-token state across P passes. Every pass injects input at the bottom row, combines self/below/channel messages, applies a shared (or per-cell) block and rescales to unit RMS. Top row is averaged for read-out (Hamdi & Sasano, Nagoya Univ)."),
    "input_latent": ("Input Source · Latents z_t", "Continuous noisy latent input z_t for diffusion/denoising models (default forward(latents=...))."),
    "timestep_embed": ("Timestep / Step Embedding", "Sinusoidal encoding of diffusion timestep t (or loop step idx) + 2-layer MLP -> [B,1,D], broadcast via residual add or expression."),
    "noise_pred_head": ("Noise Prediction Head (epsilon)", "Projects hidden to noise/latent channels. Pass noise_target to forward for automatic MSE denoising loss. Pair with bidirectional attention + timestep_embed."),
}

PARAM_EN = {
    "window_size": "Sliding window size (sliding mask only)",
    "hidden_size": "Hidden width D (blank = global)",
    "vocab_size": "Vocabulary size V",
    "ffn_type": "FFN type",
    "mask_mode": "Attention mask mode",
    "block_style": "Block connection style",
    "norm_pos": "Normalization position",
    "fusion_mode": "Multi-input fusion mode",
    "intermediate_size": "Dense intermediate width",
    "num_experts": "Number of experts E",
    "num_experts_per_tok": "Active experts per token (top_k)",
    "moe_intermediate_size": "Expert intermediate width",
    "n_shared_experts": "Shared experts count (always active)",
    "shared_expert_intermediate_size": "Shared expert intermediate width",
    "num_attention_heads": "Query heads",
    "num_key_value_heads": "Key/Value heads (GQA)",
    "head_dim": "Head dimension (head_dim)",
    "ctx_heads": "Cross-attention heads (when ctx wired)",
    "ctx_gate_init": "Cross-attention gate init (0 = zero-init)",
    "rope_mode": "Positional encoding",
    "use_qk_norm": "Enable QK-Norm",
    "swiglu_clamp": "SwiGLU clamp (training stability)",
    "origin_layer_id": "Source layer identity (origin_layer_id)",
    "out_dim": "Output dimension (out_dim)",
    "act": "Activation function",
    "activation": "Post-conv activation",
    "bias": "Use bias",
    "dim": "Dimension (blank = input dim)",
    "eps": "Epsilon",
    "p": "Drop probability p",
    "softmax_dim": "Softmax axis (when act=softmax)",
    "kernel_size": "Kernel size k",
    "stride": "Stride (1 = keep length, 2 = halve)",
    "dilation": "Dilation factor",
    "op": "Operation",
    "transpose_b": "Transpose last two dims of b in matmul (Q·Kᵀ)",
    "expr": "Tensor expression",
    "p0": "Scalar coefficient p0",
    "p1": "Scalar coefficient p1",
    "p2": "Scalar coefficient p2",
    "scale_a": "Branch a scale",
    "scale_b": "Branch b scale",
    "auto_project": "Auto-project b when widths differ",
    "num_heads": "Number of attention heads",
    "gate_init": "Gate init value (recommended 0.0)",
    "position": "Concat position",
    "project_dim": "Auto-project modality tokens when width differs",
    "img_size": "Image size (px)",
    "patch_size": "Patch size",
    "embed_dim": "ViT internal width",
    "depth": "Encoder layers (depth)",
    "include_cls": "Include CLS token in output",
    "proj_hidden": "Projector hidden width (blank = 2x embed_dim)",
    "projector_out": "Projector output width (blank = global hidden)",
    "freeze_encoder": "Freeze encoder trunk (train projector only)",
    "n_mels": "Mel bins (n_mels)",
    "audio_frames": "Reference input frames T (for token count)",
    "downsample": "Temporal downsampling stride",
    "d_model": "Audio tower internal width",
    "loss_weight": "Auxiliary loss weight",
    "use_embed_weight": "Share embedding matrix for output projection",
    "bridge_dim": "Bridge dimension (64D in V4.X)",
    "num_motion_channels": "Continuous motion channels (9 in V4.X)",
    "num_emotions": "Emotion categories",
    "tie_embeddings": "Tie with embedding weights",
    "strip_injected": "Strip injected non-text tokens (recommended)",
    "channels": "Image channels C",
    "img_h": "Reference image height H",
    "mode": "Structure mode",
    "inner_dim": "Inner width D_mid (blank = expand ratio)",
    "expand_ratio": "Expansion ratio (used when inner_dim blank)",
    "residual": "Residual connection (auto-projects skip)",
    "pre_norm": "Pre-block RMSNorm",
    "loop_count": "Loop iterations T",
    "share_weights": "Share weights across iterations",
    "add_step_embed": "Add sinusoidal step encoding",
    "latent_channels": "Latent channels C",
    "mlp_hidden": "MLP hidden width (blank = output dim)",
    "use_loop_step": "Encode loop iteration step index",
    "out_channels": "Output noise channels (blank = input dim)",
}

PARAM_EN.update({
    "grid_rows": "Grid layers (rows, paper=8)",
    "grid_cols": "Cells per layer (cols, paper=8)",
    "passes": "Synchronous passes P (paper eval=12)",
    "cell_inter_dim": "Cell GELU MLP inner dim (blank=4D)",
    "channel_mode": "Cell-to-cell channel mode",
    "rank": "Rank r of correction maps (paper r=1)",
})

OPTION_EN = {
    ("ffn_type", "moe"): "MoE (Learned Router)",
    ("ffn_type", "hash_moe"): "Hash MoE (token_id % E)",
    ("ffn_type", "dense"): "Dense SwiGLU FFN",
    ("ffn_type", "none"): "Attention-only (no FFN)",
    ("mask_mode", "causal"): "Causal (autoregressive LLM)",
    ("mask_mode", "bidirectional"): "Bidirectional (Diffusion LM / DiT)",
    ("mask_mode", "sliding"): "Sliding window causal (local attention)",
    ("channel_mode", "subspace"): "Communication subspace (scaled copies + rank-r)",
    ("channel_mode", "attention"): "Same-position attention (control)",
    ("channel_mode", "none"): "No channel (self + below only)",
    ("block_style", "serial"): "Serial residual (standard)",
    ("block_style", "parallel"): "Parallel residual (PaLM style)",
    ("norm_pos", "pre"): "Pre-Norm",
    ("norm_pos", "post"): "Post-Norm",
    ("fusion_mode", "sum"): "Residual sum",
    ("fusion_mode", "weighted"): "Learned Softmax weights",
    ("fusion_mode", "mean"): "Mean average",
    ("fusion_mode", "concat_proj"): "Concat then Linear project",
    ("act", "silu"): "SiLU / Swish",
    ("act", "gelu"): "GELU",
    ("act", "relu"): "ReLU",
    ("act", "tanh"): "Tanh",
    ("act", "sigmoid"): "Sigmoid",
    ("act", "softmax"): "Softmax",
    ("activation", "none"): "None",
    ("activation", "silu"): "SiLU",
    ("activation", "gelu"): "GELU",
    ("activation", "relu"): "ReLU",
    ("activation", "tanh"): "Tanh",
    ("op", "mul"): "Elementwise multiply a * b (gating)",
    ("op", "add"): "Elementwise add a + b",
    ("op", "sub"): "Subtract a - b",
    ("op", "matmul"): "Matrix multiply a @ b",
    ("op", "div"): "Divide a / b",
    ("position", "prepend"): "Prepend (before text)",
    ("position", "append"): "Append (after text)",
    ("rope_mode", "rope"): "RoPE rotary embeddings",
    ("rope_mode", "nope"): "NoPE (no positional encoding)",
    ("mode", "mlp"): "MLP: Linear - Act - Linear",
    ("mode", "gated"): "SwiGLU: gate/up multiply - down",
    ("grid_rows", ""): "Grid layers (rows, paper=8)",
    ("grid_cols", ""): "Cells per layer (cols, paper=8)",
    ("passes", ""): "Synchronous passes P (paper eval=12)",
    ("cell_inter_dim", ""): "Cell GELU MLP inner dim (blank=4D)",
    ("channel_mode", ""): "Cell-to-cell channel mode",
    ("rank", ""): "Rank r of correction maps (paper r=1)",
}


PORT_LABEL_EN = {'hidden (嵌入输入 x)': 'hidden (embedded input x)', 'a': 'a', 'a (x 别名, 主输入)': 'a (x alias, main input)', 'a (主路)': 'a (main branch)', 'a (左操作数)': 'a (left operand)', 'audio_tokens': 'audio_tokens', 'b': 'b', 'b (y 别名, 可选支路)': 'b (y alias, optional branch)', 'b (右操作数)': 'b (right operand)', 'b (支路)': 'b (branch)', 'c (可选第3路)': 'c (optional 3rd input)', 'cond_vec': 'cond_vec', 'context (K/V 外挂特征)': 'context (K/V plugin features)', 'ctx (外挂上下文·可选)': 'ctx (context, optional)', 'hidden': 'hidden', 'hidden (Query 主干)': 'hidden (Query backbone)', 'hidden (主干输入)': 'hidden (backbone input)', 'hidden (从某一层引出)': 'hidden (skip from layer)', 'hidden (可接多条入线)': 'hidden (multi-wire ok)', 'hidden (接最终 norm 后)': 'hidden (after final norm)', 'ids': 'ids', 'ids (可选, 默认 input_ids)': 'ids (optional, input_ids)', 'img_tokens': 'img_tokens', 'in': 'in', 'logits': 'logits', 'main (文本主干)': 'main (text backbone)', 'mel': 'mel', 'mel (可选, 默认 audio_mel)': 'mel (optional, audio_mel)', 'noise_pred': 'noise_pred', 'out': 'out', 'pixels': 'pixels', 'pixels (可选, 默认 pixel_values)': 'pixels (optional, pixel_values)', 'prefix (外挂 token 序列)': 'prefix (plugin token sequence)', 'z_t': 'z_t', 'z_t (可选, 默认 latents)': 'z_t (optional, latents)'}

def get_specs_en():
    out = copy.deepcopy(NODE_SPECS)
    for t, spec in out.items():

        for port_list_key in ("inputs", "outputs"):
            for pdef in spec.get(port_list_key, []) or []:
                lbl = pdef.get("label")
                if lbl in PORT_LABEL_EN:
                    pdef["label"] = PORT_LABEL_EN[lbl]
        if t in NODE_EN:
            spec["label"], spec["desc"] = NODE_EN[t]
        for f in spec.get("params", []):
            k = f["key"]
            if k in PARAM_EN:
                f["label"] = PARAM_EN[k]
            # 特定参数补充英文 hint 或清空中文 hint
            h = f.get("hint")
            if h:
                hint_en = None
                if k == "hidden_size" or h.startswith("留空"):
                    hint_en = "Leave blank to follow global setting"
                elif k == "origin_layer_id":
                    hint_en = "Original layer index in source checkpoint; kept when reordering so weights stay with this layer"
                elif k == "expr":
                    hint_en = "Examples: a + p0 * b · a * torch.sigmoid(b) · torch.cat([a, b], dim=-1) · x + p0 * torch.tanh(y) (wire b/c before referencing them)"
                elif k == "intermediate_size":
                    hint_en = "Used in dense mode; blank follows global"
                f["hint"] = hint_en or "Adjust value and press Enter / blur to apply"
            if t == "nnt_block":
                if k == "share_weights":
                    f["label"] = "All cells share one Transformer block"
                elif k == "hidden_size":
                    f["label"] = "Cell width D (blank = input dim)"
            for o in f.get("options") or []:
                key = (f["key"], str(o["value"]))
                if key in OPTION_EN:
                    o["label"] = OPTION_EN[key]
                elif o["value"] == "none":
                    o["label"] = "None"
                elif o["value"] == "silu":
                    o["label"] = "SiLU"
                elif o["value"] == "gelu":
                    o["label"] = "GELU"
                elif o["value"] == "tanh":
                    o["label"] = "Tanh"
                elif o["value"] == "relu":
                    o["label"] = "ReLU"
    return out
