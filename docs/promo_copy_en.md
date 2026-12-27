# Matrix Studio Promo Copy & Assets (English)

Posters in `docs/images/`:
- `poster_en_1_hero.png` — Hero: Program LLMs Visually. Export Real Checkpoints.
- `poster_en_2_moe.png` — Look Inside Every MoE Expert (live routing test)
- `poster_en_3_blocks.png` — Beyond Transformers: Loops, Diffusion, DeltaNets

Repo: https://github.com/eerrtty2-bili/LLM-Matrix-Studio

## Positioning

Do not pitch it as just a "model viewer" (that is Netron) or a "fine-tuning dashboard" (that is LLaMA-Factory).

Best positioning:
- **Category**: A **visual LLM architecture design and weight-assembly studio** — graphical programming for neural network topologies.
- **For beginners / tinkerers**: Scratch-like or node-editor-style blocks for designing custom LLMs, MoEs, and hybrid architectures without writing boilerplate `nn.Module` code — then exporting a real checkpoint you can actually load and train.
- **For advanced users**: Edits a semantic block DAG (widths, experts, residual branches, recurrent loops, cross-attention plugins) with **layer-identity weight inheritance** (`origin_layer_id`) and a sidecar topology file that reconstructs the exact custom DAG.

---

## Short post 1 — Main launch (with `poster_en_1_hero.png`)

**What if designing an LLM architecture felt like visual programming — and exported real weights?**

I built **Matrix Studio**, an open-source browser tool where you wire Transformer blocks, matrix blocks, MoE layers, recurrent loop blocks and vision/audio plugins on a canvas. Wire thickness follows tensor dimension D, and the graph itself is your model.

- Change hidden width D, expert counts or loop depth: parameter counts and 16GB VRAM budgets recalculate live.
- Attach vision/audio plugins by dragging one wire to a block's `ctx` port — adds zero-init gated cross-attention without perturbing pretrained text outputs.
- Click Verify to run a meta-device parameter check plus real CPU forward/backward and diffusion/DDIM sampler loops.
- Click Export Model to write a new `.pth` / `.safetensors` checkpoint (inheriting a base model's weights by layer identity, or fresh random init) plus a `.graph.json` topology file that restores 100% of your custom skips and parallel merges on re-import.

Pure Python + vanilla JS (zero npm build), English UI by default with one-click Chinese switch.

GitHub: https://github.com/eerrtty2-bili/LLM-Matrix-Studio

---

## Short post 2 — MoE focus (with `poster_en_2_moe.png`)

**See inside MoE layers instead of squinting at state-dict keys.**

Matrix Studio expands every MoE / Hash-MoE block into per-expert G/U/D matrix bars plus shared experts and router load bars. You can run a simulated routing pass, or **mmap-read the real router and embedding rows from a checkpoint** (no full 3GB weight load) to see exactly which experts each token hits, their routing shares and sample token IDs — right on the canvas cards and in the Inspector.

Tweak expert count E, top-k, expert intermediate dim or shared experts and watch total vs active parameters update in real time. When you're done, export the modified architecture as a real checkpoint.

---

## Short post 3 — Beyond standard Transformers (with `poster_en_3_blocks.png`)

**Loops, masked diffusion LMs, latent DiT and Gated DeltaNet hybrids — built on a visual canvas.**

Matrix Studio ships with 15 presets, including:
- Weight-shared LoopLM blocks (pack/unpack custom subgraphs into recurrent loops, adjustable iteration count T)
- LLaDA-style bidirectional masked diffusion LMs (with iterative unmasking sampler test)
- Latent DiT denoising chains (`z_t` + timestep condition + bidirectional blocks + noise head, with DDIM loop test)
- **Gated DeltaNet + Softmax MoE hybrid** (`delta_block` native node, pure PyTorch reference recurrence — great for comparing linear-recurrence vs softmax induction biases, e.g. BabyLM-style setups) plus **sliding-window attention** (`mask_mode='sliding'` with `window_size`).

Build top-down with the Block Builder dialog (set D, inner_dim, serial/parallel wiring, loop count) or bottom-up from atomic ops and tensor expressions, then pack selections into reusable block templates.

---

## One-liners

- "Graphical programming for LLM architectures: drag blocks, wire tensor dimensions, inspect every MoE expert, and export a real weight checkpoint. Open source, pure Python, zero npm build."
- "A node editor for designing neural network topologies and exporting `.pth` / `.safetensors` weights — not just viewing them."

---

## Short post 4 — NNT update (with `poster_en_3_blocks.png`)

**Just read about Nagoya University's NNT (Neural Network of Transformers) — 64 Transformer cells wired into a network sharing one block — so I added it as a native visual block in Matrix Studio.**

Looped Transformers squeeze everything into one recurrent state; NNT gives each grid cell its own state, runs synchronous passes and passes messages over a learned linear channel.

In Matrix Studio you can now load the **NNT preset** (or drag an `NNT Cell Network Block` from the palette) and:
- Change `rows`, `cols`, `passes P`, and shared vs per-cell blocks on the right;
- Switch `channel_mode` between the paper's **communication subspace** (scaled copies + rank-r maps), **same-position attention** control and **no-channel** ablation;
- Click Verify to run meta parameter checks + CPU forward/backward, then export a real `.pth` / `.safetensors` checkpoint. The node card even draws the cell grid for you (bottom layer cyan, top readout row purple).

Caveat per the authors: NNT's big gains are on specific length-generalization tasks, and LM training throughput was reported 5–13× lower — great for structural ablations and prototyping right on your machine.
