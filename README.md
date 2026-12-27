# Matrix Studio — Visual LLM Architecture & Weight-Assembly Studio

**[English](README.md) | [简体中文](README.zh-CN.md)**

> Program your own LLM / MoE architecture like a graphical node editor, then export a new weight Checkpoint (`.pth` / `.safetensors`) that inherits pretrained parameters.
> Pure Python + vanilla Web UI (**zero npm build**), model runtime **only depends on PyTorch**.

![Matrix Studio — Program LLMs Visually](docs/images/poster_en_1_hero.png)

<details>
<summary><b>More promo posters (MoE expert internals &amp; hybrid architectures)</b></summary>

![Look Inside Every MoE Expert](docs/images/poster_en_2_moe.png)
![Beyond Transformers: Loops, Diffusion, DeltaNets](docs/images/poster_en_3_blocks.png)
</details>

Matrix Studio is an open-source **graphical-programming-style LLM / MoE architecture and weight-assembly workbench**. You can start from a completely blank canvas, assemble mid-level Transformer blocks or width-tunable matrix blocks, pack custom subroutines into recurrent loops, wire vision/audio plugins with zero-init gated cross-attention, or build masked diffusion / latent denoising models — and inherit matching weights from an existing checkpoint without writing boilerplate `nn.Module` code.

It grew out of the [Nightmare](https://github.com/eerrtty2-bili/NightmareV5) / [MiniMind](https://github.com/jingyaogong/minimind) ecosystem. **The UI defaults to pure English**; click **`中文`** in the top-right of the header to switch to pure Chinese (source-level i18n, zero mixed-language clutter; your choice is remembered).

- **First-principles clean UI**: only 3 right-hand tabs (**Inspect / Verify / Export**), File/Tools dropdown menus, an accordion block palette, progressive parameter disclosure, and a collapsible 3-step onboarding pill — no wall of buttons.
- **15 presets** including NNT cell networks, Gated DeltaNet + Softmax MoE hybrid, LoopLM weight-shared loops, masked diffusion LMs, latent DiT denoisers, and multimodal vision/audio/MTP/motion-bridge setups.
- **Paper/architecture fit notes**: see [docs/architecture_adaptation.md](docs/architecture_adaptation.md) (in Chinese) for an honest breakdown of what layer-graph editing supports vs KV-cache runtime strategies vs training/storage infrastructure. Promo posts and copy: [docs/promo_copy_en.md](docs/promo_copy_en.md) · [中文推广文案](docs/promo_copy.md).

---

## Why not just Netron or LLaMA-Factory?

GitHub already has great tools, but none combine these exact workflows:

| Tool | Focus | Difference from Matrix Studio |
|---|---|---|
| [Netron](https://github.com/lutzroeder/netron) (33.8k★) | Read-only model viewer | Netron views saved graphs; Matrix Studio designs new topologies and writes new checkpoints |
| [onnx-modifier](https://github.com/ZhangGe6/onnx-modifier) (1.6k★) | Visual ONNX graph editing | Operator-level ONNX graphs; Matrix Studio works at Transformer/MoE semantic layer & expert level with `.pth`/`.safetensors` layer inheritance |
| [NetBuilder](https://github.com/ashah1002/NetBuilder) / [VisionForge](https://github.com/ForgeOpus/visionforge) | Drag-and-drop CNN/MLP builders | Generic NN layers without MoE expert internals, live router tests, or pretrained weight assembly |
| [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | Fine-tuning parameter UI for fixed HF models | LLaMA-Factory tunes hyperparameters on fixed architectures; Matrix Studio edits the model's internal graph & weights |

Four differentiators:
1. **Matrix-level & MoE internals**: edge thickness scales with tensor width D; block inspectors draw Q/K/V/O sizes and expert gate/up/down matrix cards. Expand MoE layers and run the checkpoint's **real router** via mmap to see per-token expert assignment.
2. **Layer-identity weight inheritance (`origin_layer_id`)**: drag layer 8 above layer 3 — during inheritance, that block still takes source layer 8's weights. Reordering never scrambles trained parameters.
3. **Graphical programming, not just wiring presets**: mid-level blocks, batch-width edits, reusable subgraph templates, and loop blocks.
4. **Topology-preserving checkpoints**: every exported checkpoint is accompanied by a `<name>.graph.json` sidecar, so re-importing restores the **exact custom DAG** (skips, parallel merges, loop internals), not a flattened linear approximation.

---

## What Architectures Can It Handle?

### 1. Standard & modified LLMs (strongest support)
- MiniMind / Nightmare V4/V5 MoE (Hash-MoE + learned router MoE + shared experts + SwiGLU clamp), LLaMA/Qwen-style GQA + SwiGLU dense or MoE blocks.
- Block variations without changing parameter key names: **Serial vs Parallel residual (PaLM style)**, **Pre-Norm vs Post-Norm**, **Causal vs Bidirectional attention**, attention-only blocks (`FFN = None`), MTP heads, 64D motion/control bridge heads.
- Verified numerically: with Nightmare V5 weights in FP32, `GraphModel` matches the official `MiniMindForCausalLMV4` with **`max_abs_diff = 0.000000`** and **100% token-identical greedy generation** ([benchmark JSON](docs/benchmark_v5_equivalence.json)).

### 2. Loop / recurrent architectures (LoopLM, Universal Transformer style)
Outer canvas stays an acyclic graph (no cyclic arrow spaghetti). Recurrence lives **inside a `loop_block` node**, which executes an inner subgraph `T` times:
- **`share_weights = true`**: the same inner weights run every iteration (true weight-tied loop / LoopLM style); **`false`** gives each step independent parameters.
- Optional **sinusoidal step-index encoding** added to hidden states each iteration so shared weights know which pass it is.
- Inner layers also support **per-iteration `timestep_embed` (`use_loop_step`)** for continuous step conditioning.
- Inherit inner weights from a source checkpoint (inner blocks use `origin_layer_id` / position mapping), even when `share_weights` is on.
- Build by marquee-selecting any subgraph on the canvas → **Pack Loop Body**, or via **Block Builder → Loop block**. Use **Unpack to Canvas** in the inspector to spread inner nodes back out, edit them, and repack.

### 3. Diffusion models (two native paths + clear boundary)
- **Masked Diffusion LM (LLaDA / Dream direction)**: set blocks to `Bidirectional` attention + `lm_head`. Built-in **`model.generate_diffusion(prompt_ids, mask_token_id, gen_length=..., steps=...)`** performs iterative confidence-scheduled unmasking. Preset: `Masked Diffusion LM`.
- **Sequence / latent DiT denoiser**: `input_latent` (continuous noisy `z_t`) + `timestep_embed` (broadcast `[B,1,D]` via residual add) + bidirectional blocks + `noise_pred_head`. Passing `noise_target` to `forward` computes **MSE denoising loss** automatically. Built-in **`model.sample_latents((B,L,C), steps=...)`** runs a **DDIM (`eta=0`) denoising loop**. Preset: `Latent DiT Denoiser`.
- **Boundary (honest)**: full 4D spatial image **U-Net diffusion** (native Conv2D ResBlocks, spatial down/up-sampling on `[B,C,H,W]` tensors, cross-attention spatial conditioners) is **not** a built-in primitive set yet. Current native diffusion support targets masked-token diffusion and sequence/latent token denoising. For loop models and diffusion models, **sampling loops run inside a node's forward/sampler method rather than drawing cyclic edges**.

---

## From Scratch, Mid-Level Blocks & Graphical Programming

### Start modes (`+ New From Scratch`)
1. **Blank Canvas** — zero nodes plus a quick-add guide overlay.
2. **Minimal Runnable LM Skeleton** — `Token Input → Embedding → LM Head` pre-wired and verified; insert your own layers in the middle.
3. **Primitive Custom Block** — a gated Conv1D hybrid block built only from primitives.

All start-over actions push to the undo stack (**Ctrl+Z** returns to your previous design).

### Block Builder (topbar button)
Pick a block archetype (`Transformer`, `Matrix block`, `Attention-only`, `Loop block`, `Latent diffusion chain`) and set:
- Hidden width `D`, inner width (`inner_dim`), FFN type (`moe` / `dense` / `hash_moe` / `none`), expert count / top-k, Q / KV heads.
- `mask_mode` (causal / bidirectional / **sliding** with `window_size`), `block_style` (serial / parallel), `norm_pos` (pre / post). **Native `delta_block` (Gated DeltaNet linear recurrence)** is also built in, with a `hybrid_delta` Gated DeltaNet + Softmax MoE preset.
- Batch generation count (1–64 blocks in one click), inheritance start `origin_layer_id`, and whether to auto-append to the main chain.

### Matrix Block (`matrix_block`)
A reusable two/three-matrix block with explicit width control:
- **MLP mode**: `Linear(D_in → D_mid) → activation → Linear(D_mid → D_out)`
- **Gated SwiGLU mode**: `down_proj( act(gate_proj(h)) * up_proj(h) )` with independent `D_mid`
- Residual connection auto-projects skip when `D_in ≠ D_out` (`skip_proj`), optional pre-block RMSNorm, dropout.

### Selection, Templates & Reuse
- **Shift+drag** marquee select (or **Ctrl+click** multi-select); selected nodes move together.
- **Batch width**: set all selected blocks to width `W` at once (edges resize immediately).
- **Chain Selected** or **Duplicate & Chain**: copy a selected subgraph `N` times and connect copies end-to-end, automatically re-routing original external outputs from the last copy.
- **My Block Templates**: save any selected subgraph as a named macro template in the left palette and click to instantiate repeatedly.
- **Design projects & snapshots**: Import `.json` design files or drag a `.json` onto the canvas; export designs to version-control in Git. The **Snapshots** panel stores named local versions for quick A/B switching.

### Atomic Blocks (when you do want low level)
Explicit sources (`input_ids`, pixels, mel, `latents`), LayerNorm, RMSNorm, activations, Dropout, Temporal Conv1D, binary ops (`matmul` etc.), merges, and a **safe AST-whitelisted Tensor Expression node** (`a`, `b`, `c`, scalars `p0..p2`, `torch`, `F`, `math` — no imports, `open`, dunder access, lambdas, or comprehensions).

---


### Neural Network of Transformers (NNT) — 64 communicating cells sharing one block

![NNT block in Matrix Studio](docs/images/nnt_ui_en.png)

Added native support for **NNT (Neural Network of Transformers)** by Hamdi & Sasano (Nagoya University, Dec 2026) — the architecture where a grid of Transformer cells keeps separate per-token states, runs `passes` synchronous rounds, and exchanges messages through learned linear channels instead of a single recurrent residual stream:

- Native **`nnt_block`** node and preset **`NNT · Neural Network of Transformers`** (15 presets total): tune grid `rows × cols`, `passes P` (keep `passes ≥ rows` so the bottom-up wave reaches the top row — tool warns you otherwise), `share_weights` (one shared block vs independent per-cell blocks) and `channel_mode` (**communication subspace**: scaled copies + rank-r maps with zero-init U; **same-position attention** control; **no-channel** ablation).
- Canvas cards draw the cell grid directly; Inspect shows link counts and Eq. (1–2) topology; Verify checks exact meta parameter count plus scaled CPU forward/backward, and exported checkpoints/standalone PyTorch projects support it out of the box.
- Parameter math matches paper Eq. (1–2) with clean parameters (cell block = 3,104 params at d=16, FFN=4d, matching the paper's per-block figure; total omits the paper's retained unused hard-concrete gate placeholders). Tooling reproduces the structure, not the paper's reported training compute or task scores — NNT training throughput on LM was reported 5–13× lower by the authors.

## MoE Expert Inspection & Live Router Test

- Expand MoE / Hash-MoE cards on canvas to show every expert's `G/U/D` matrix bars and the shared expert row. Expanded layouts re-flow automatically so cards never overlap.
- Click **Real Router Test** (or `Details on Right` → `Real Checkpoint Test`): reads **only** the target layer's `mlp.gate.weight` (or Mixtral `block_sparse_moe.gate.weight`) and embedding rows via `mmap` / `safe_open` (~0.1s, no full 3GB load). Shows per-expert token hit counts, average routing weights, sample token IDs, and per-token top-k percentages.

## Pretrained Weight Formats & Inheritance

- **Input formats**: `.pth` / `.bin` (memory-mapped), single `.safetensors`, or a HuggingFace model directory with sharded `.safetensors` (lazy per-file handles; shape inspection reads zero tensor data).
- **Key-name compatibility**: MiniMind V4/V5, LLaMA-style (`mlp.gate_proj/up_proj/down_proj`), and Mixtral `block_sparse_moe` (`w1`/`w2`/`w3`) mappings. Custom multi-input fusion weights (`fusion_modules.*`) and loop inner weights round-trip cleanly.
- **Two export modes**: inherit matching weights from a base checkpoint, or **fresh random initialization** (leave source blank). Never modifies or overwrites source weights (`strict` path inequality check, atomic temp-file writes, SHA-256 digest).
- **Paste HuggingFace `config.json`** in the Import dialog to build a backbone graph directly (`text_config` nesting, GQA, MoE fields, `qwen3` QK-Norm recognized).

## Numerical Benchmark vs Official V5 Model

Loading Nightmare V5 SFT weights into Matrix Studio's `GraphModel` (default `Nightmare V5` preset) and comparing against official `MiniMindForCausalLMV4` on GPU FP32:

| Metric | Measured |
|---|---|
| Logits `max_abs_diff` | **0.000000** |
| Logits `mean_abs_diff` | **0.00000000** |
| Cosine similarity | **0.99999988** (fp32 rounding floor) |
| Top-1 token agreement | **100.00%** |
| Greedy autoregressive 24 tokens | **Token-for-token identical** to official model |

Raw report: [`docs/benchmark_v5_equivalence.json`](docs/benchmark_v5_equivalence.json).

Also in the UI (**Weights · Export → Load Weights & Run Live Generation**): a background job inherits a local checkpoint and runs `model.generate()` on GPU (auto-falls back to CPU if VRAM is tight), displaying decoded text and tok/s, then releases GPU memory with `empty_cache()`.

## Quickstart

Requirements: Python 3.10+, PyTorch 2.2+. **No Node.js required.**

```bash
git clone https://github.com/eerrtty2-bili/LLM-Matrix-Studio.git
cd LLM-Matrix-Studio
pip install -r requirements.txt
```

- **Windows**: double-click `start_studio.cmd`, or run:

```bash
python -X utf8 app.py
```

- **macOS / Linux**:

```bash
chmod +x start_studio.sh
./start_studio.sh
# or: python3 app.py
```

Open **http://127.0.0.1:7865**. Listens on loopback `127.0.0.1` only. Override port with `MATRIX_STUDIO_PORT`.

### Built-in Presets (13)

`Multimodal Playground` (default compact demo), `From-Scratch Primitives`, `LoopLM Recurrent`, `Masked Diffusion LM`, `Latent DiT Denoiser`, `Nightmare V5`, `V5 + Vision`, `V5 + Audio`, `Omni Live Brain`, `Nightmare V4`, `MiniMind Original`, `Open-Model Style GQA+MoE`, `Heterogeneous Mix`.

The `V5 SFT` / `V5 Pretrain` quick-fill buttons appear automatically when local checkpoints are detected (or set `NIGHTMARE_V5_SFT` / `NIGHTMARE_V5_PRE` env vars). Set `TOKENIZER_PATH` if your tokenizer lives elsewhere.

---

## Code Layout & Extending

```
app.py              Flask REST API + background jobs (analyze, verify, router demo, weight migration/export, live generation, sampler loops)
graph_schema.py     NODE_SPECS (Chinese base), shape inference, exact param formulas, fusion plans, loop inner analysis, AST expression compiler
en_specs.py         Full English translations for node specs, param labels & dropdown options (used when UI language = English)
runtime_model.py    Self-contained PyTorch runtime GraphModel, MatrixBlock, LoopBlock, TimestepEmbed, FusionModule, WeightsReader, samplers
presets.py          13 built-in presets, HF config.json parser, checkpoint reverse-to-graph builder
codegen.py          Exports standalone model_custom.py (merges schema + runtime, only depends on torch), migrate_weights.py, train_custom.py
static/i18n.js      Bilingual UI engine (English default, reversible static-text translation, dynamic DOM translation)
static/app.js       Canvas editor, bezier edges, layoutClean height-aware layout, block builder, marquee multi-select, templates, loop pack/unpack
docs/benchmark_v5_equivalence.json  Raw numerical equivalence record vs official V5
docs/promo_copy.md  Promo copy & positioning notes (Chinese + English snippets)
```

**To add a new node type**:
1. Add entry & param formula/branch to `NODE_SPECS` and `analyze_graph` in `graph_schema.py`.
2. Add module construction & forward branch in `GraphModel` in `runtime_model.py`.
3. Add English strings to `en_specs.py` (`NODE_EN` / `PARAM_EN` / `OPTION_EN`) and any custom card labels to `static/i18n.js`.

## Known Limitations

- **Core block semantics**: Pre/Post-Norm + GQA + RoPE (or NoPE) + SwiGLU/MoE. Native MLA, linear attention / Mamba, and custom CUDA kernels are not built-in.
- **Outer graph stays a DAG**: recurrence loops run *inside* `loop_block` (clean execution & validation), rather than as visible back-edges on the canvas.
- **Diffusion scope**: masked LM diffusion and sequence/latent denoising are built-in; full 4D spatial U-Net image diffusion primitives are not yet included.
- **Encoders from scratch**: built-in ViT and Mel audio towers are randomly initialized by default (not pretrained CLIP/Whisper). Zero-init cross-attention gates protect text at initialization, but real perception requires multimodal training.
- **`generate()` speed**: `GraphModel.generate()` recomputes the full prefix (exact positions & values, no KV cache), so it suits tens-of-tokens checks rather than high-throughput serving.
- **`train_custom.py`**: a compact single-GPU reference SFT script with a self-contained Muon optimizer (CPU momentum option), not a distributed pretraining framework.

## Related Projects & License

- [MiniMind](https://github.com/jingyaogong/minimind) — compact open LLM project (Apache-2.0).
- [NightmareV5](https://github.com/eerrtty2-bili/NightmareV5) — author's 64k-vocab MoE livestream chat model (first-class presets in this studio).

Licensed under [Apache License 2.0](LICENSE).
