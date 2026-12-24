# Matrix Studio — 可视化大模型架构与权重组装工坊

> 拖一拖、改一改，像图形化编程一样从零拼出你的模型结构，再把它直接变成可加载、可继承预训练参数的权重 Checkpoint。
> 纯 Python + 原生 Web 实现，模型运行时**只依赖 PyTorch**，前端**零 npm / 零打包步骤**。

![Matrix Studio 主视觉](docs/images/poster_1_hero.png)

Matrix Studio 是一个**像图形化编程一样自由拼装模型结构、并能直接生成可训练权重的可视化大模型工作台（Visual LLM Architecture & Weight-Assembly Studio）**。它不仅能改预设，也支持完全空白画布从零拼出非标准网络。它最初诞生于 [Nightmare](https://github.com/eerrtty2-bili/NightmareV5) / [MiniMind](https://github.com/jingyaogong/minimind) 生态的自定义实验需求：想在已有预训练权重的基础上调整层顺序、修改 FFN / 专家结构、接入视觉或音频外挂，又不想手写一堆 `nn.Module` 胶水代码和担心覆盖原权重。

---

## 它和已有工具的区别（调研于 2026-12）

GitHub 上已有几类优秀的可视化工具，但以下组合功能目前较少见：

| 工具 | 定位 | 与 Matrix Studio 的区别 |
|---|---|---|
| [Netron](https://github.com/lutzroeder/netron)（⭐33.8k） | 只读模型结构查看器 | Netron 用来看已保存权重/ONNX 图；Matrix Studio 用来**设计新拓扑**、重排层、改维度、加外挂并**生成新权重** |
| [onnx-modifier](https://github.com/ZhangGe6/onnx-modifier)（⭐1.6k） | ONNX 计算图可视化修改 | 面向 ONNX 算子级部署图；Matrix Studio 面向 **Transformer / MoE 语义层**、MoE 内部专家结构、预训练 `.pth`/`.safetensors` 按层继承 |
| [NetBuilder](https://github.com/ashah1002/NetBuilder) / [VisionForge](https://github.com/ForgeOpus/visionforge) | 通用 CNN / MLP / RNN 拖拽建模与代码导出 | 无 MoE 内部专家展开与真实路由实测、无预训练权重继承与拓扑副本回环 |
| [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | 100+ 固定架构模型的微调参数面板 | LLaMA-Factory 调训练超参不换模型内部图结构；Matrix Studio 改的是**模型本身的层拓扑与连接**，也可导出纯 torch 模型代码 |
| [DeepForge](https://github.com/deepforge-dev/deepforge) / NAS 搜索 | 通用 DL 流水线环境 / 自动搜结构 | DeepForge 已多年未更新（Torch/Keras 时代）；NAS 是自动搜索而非手动直观设计 + 权重继承 |

**Matrix Studio 的四个核心差异点：**
1. **矩阵级内视**：连线粗细直接对应特征维度，层内部画出 Q/K/V/O 投影矩阵尺寸与 MoE 专家阵列；MoE 还能用真实 Router 权重跑 token 分配实测。
2. **带层身份的权重继承**：每个 Transformer 层携带 `origin_layer_id`。你在界面上把第 7 层拖到第 2 层上面，继承预训练权重时它仍然取源模型第 7 层的训练参数——**重排层序不会把训练成果张冠李戴**。
3. **零干扰外挂与自由拓扑**：视觉/音频接入默认使用零初始化门控（`tanh(gate)` 初值为 0）交叉注意力，初始时刻不扰动原预训练文本表现；`hidden` 端口支持多路跨层跳连与并联融合。
4. **导出即完整闭环**：直接写出 `.pth` 或 `.safetensors` 权重 Checkpoint，并自动生成同名 `.graph.json` 拓扑副本；再导入时 100% 还原自定义 DAG（而不只是直线层堆叠）。

### 像图形化编程一样「平地起高楼」

- **三种从零起步方式**（顶栏「+ 从零新建」）：① 完全空白画布（0 节点 + 屏幕引导快捷添加积木）；② 最小可运行语言骨架（Token 输入源 → Embedding → LM Head，开箱即跑，往中间塞你自己的结构）；③ 纯原子积木自定义块骨架（不用现成 Transformer 块，只用 LayerNorm/Linear/Conv1D/Sigmoid/门控/表达式残差拼出的原创块）。所有新建操作都进撤销栈（Ctrl+Z 可退回原图）。
- **多选与批量子图展开**：`Shift + 左键拖动` 在画布上框选多个节点（或 `Ctrl + 点击` 逐个加选），整组一起拖动，一键「串联选中」或「复制并串联」（设置总份数 N，内部拓扑完整复制并首尾接成深层网络，自动把外部出线改接到最后一份拷贝；新拷贝 `origin_layer_id` 置空避免误继承）。
- **设计工程可保存/打开/版本对比**：顶栏「导入设计」或直接拖 `.json` 文件到画布即可打开本地设计文件（可用 Git 管理你的模型设计版本）；「快照」面板在浏览器本地保存多个命名设计版本并随时一键切回对比。
- **安全张量表达式节点（`自定义张量表达式`）**：在节点里直接写张量运算式，把 `a`、`b`、`c` 三个输入口和 `p0, p1, p2` 三个可调系数任意组合。例如：
  - `a + p0 * torch.tanh(b)`（自定义门控残差）
  - `a * torch.sigmoid(b)`（自定义乘法门）
  - `torch.cat([a, b], dim=-1)`（自定义通道拼接）
  - `torch.einsum('bld,bmd->blm', a, b)`（自定义注意力分数矩阵）

  后端使用 **AST 白名单求值器**（只允许张量算术与白名单函数/方法，禁止 import、open、双下划线属性、lambda 和列表推导），实时用试算推导输出形状。

---

## 效果展示

![MoE 专家展开与真实路由实测](docs/images/poster_2_moe_experts.png)

![自由拓扑与多模态外挂](docs/images/poster_3_custom_graph.png)

![工作流闭环](docs/images/poster_4_workflow.png)

<details>
<summary>查看更多真实界面截图（点击展开）</summary>

- 完整三栏工作台：![工作台](docs/images/ui_studio_full.png)
- 内部 Q/K/V/O 与专家矩阵图：![内部矩阵](docs/images/ui_moe_matrix_svg.png)
- 显存与 RTX 5080 16GB 预算面板：![显存预算](docs/images/ui_vram_budget.png)
</details>

---

## 功能特性一览

- **从零原子积木库（自由拼装非标准模型）**
  - 显式输入源：`src_ids`（input_ids）、`src_image`（pixel_values）、`src_audio`（audio_mel），完整画出从原始模型输入到输出的数据流。
  - 基础算子：`layer_norm`（含 weight+bias）、`activation`（SiLU/GELU/ReLU/Tanh/Sigmoid/Softmax）、`dropout`、`conv1d_seq`（沿序列维 1D 卷积，支持 stride/膨胀率/激活，自动对称补零）。
  - 组合运算：`binary_op`（add/mul/sub/div/matmul，默认支持 `a @ bᵀ` 直接算 QK 分数）、`expr_node`（安全张量表达式）、`merge_add` / `merge_concat`。
  - 纯注意力子层：`transformer_block` 的 FFN 类型新增「纯自注意力层」（无 FFN，只保留 `input_layernorm + Attention`），方便与普通 MoE/Dense 层或原子积木混排。
  - 新增节点同样参与参数量精确推导、PyTorch 前后向验证、权重继承与 `model_custom.py` 独立导出。
- **模型自带 `generate()` 与生成实测面板**：`GraphModel.generate()` 支持自回归贪婪 / temperature / top-p 采样（导出的纯 torch 模型也自带该方法）。界面「权重·导出」页内置「加载权重并真实生成一句话」面板：选择刚导出的或本地权重文件直接生成一段回复，自动检测 tokenizer 的 `<|im_end|>` EOS 编号，生成完立即释放 GPU 显存。

- **可视化矩阵与维度表达**
  - 连线粗细按 `√dim` 缩放，标签标出特征维度 D；文本 / 视觉 / 音频 / 控制流分色，跨层跳连线为虚线。
  - 选中 Transformer 层显示内部矩阵图：`q_proj / k_proj / v_proj / o_proj` 尺寸条、RoPE / NoPE 与 QK-Norm 标记、MoE 路由门控、专家 `gate/up/down` 矩阵与共享专家色块。
- **MoE 内部不同专家展示与实测**
  - 画布节点卡片可直接展开专家矩阵网格（每个专家独立色卡 + G/U/D 矩阵条）和共享专家常驻区；展开时自动推开下层节点避免遮挡。
  - 真实路由演示通过 `mmap` / `safe_open` 按需只读源权重的 `mlp.gate.weight`（自动兼容 Mixtral `block_sparse_moe.gate.weight`）和词嵌入行，对指定 token ID 计算 top-k 专家分配；也可纯模拟演示。无需把 3GB 模型加载进内存。
- **自由拓扑与层序编辑**
  - 层栈面板 HTML5 拖拽重排、节点右上角 ↑↓ 移动、画布自由摆放 + 一键顺序串联。
  - **多输入端口**：`transformer_block.hidden`、`transformer_block.ctx`、`linear_proj.in`、`cross_attn_adapter.hidden/context` 支持接多条入线；四种融合方式（残差求和、可学习 Softmax 权重加权、平均、拼接后投影）。
  - 维度不一致自动线性投影；序列长度不一致按文本位置自动对齐零填充；多个视觉/音频编码器可同时接入同一个 `ctx` 做联合交叉注意力。
- **外挂组件库**
  - 内置离线可实例化的 ViT 视觉塔（可冻结主干只训投影器）、Mel 音频塔（Conv1d 下采样 + Transformer）。
  - 独立交叉注意力适配器、LLaVA 式 Token 序列拼接注入（LM Head 自动裁掉非文本 token 对齐 loss）。
  - MTP 多 Token 预测头（键名兼容 Nightmare V4 `mtp.*`）与 **64D 层桥 → 动作/表情头**（对接 VRM 动作控制器思路）。
- **多格式权重读写与继承**
  - 输入支持：`.pth` / `.bin`（mmap 惰性读取）、单个 `.safetensors`、含分片 `.safetensors` 的 HuggingFace 模型目录。
  - 键名兼容 MiniMind V4/V5、LLaMA 风格命名（`mlp.gate_proj/up_proj/down_proj`）以及 Mixtral `block_sparse_moe.*.w1/w2/w3` 映射。
  - 两种生成方式：**继承源权重**或**纯随机初始化导出**；输出支持 `.pth` 与 `.safetensors`，原子写入、绝不覆盖源文件、自动计算 SHA-256。
  - 粘贴 HuggingFace `config.json`（支持 `text_config` 嵌套、GQA、MoE 字段、`qwen3` QK-Norm 识别）一键生成模型主干图。
- **验证与显存估算**
  - meta 设备零内存构建全尺寸模型核对真实参数量与 canonical 键名；等拓扑缩尺在 CPU 上跑真实模块的多模态前向、反向梯度和纯文本回退验证。
  - RTX 5080 16GB 训练显存估算：bf16 权重/梯度 + Muon（动量可放 CPU）或 AdamW 状态 + 激活与词表 logits 缓冲。
- **导出纯 torch 自包含工程**
  - 导出的 `model_custom.py` 合并了图结构推导与运行时模型，**只 import torch**（不依赖 transformers，也不依赖本工坊）。
  - 同时导出 `migrate_weights.py`（权重继承 CLI）、`train_custom.py`（含 Newton-Schulz 正交化 Muon 实现、动量可放 CPU、bf16 与梯度累积）和说明文档。

---

## 快速开始

环境：Python 3.10+，PyTorch 2.2+。不需要 Node.js，不需要编译前端。

```bash
git clone https://github.com/eerrtty2-bili/LLM-Matrix-Studio.git
cd LLM-Matrix-Studio
pip install -r requirements.txt
```

- **Windows**：双击 `start_studio.cmd`（会自动打开浏览器），或在命令行运行：

```bash
python -X utf8 app.py
```

- **macOS / Linux**：

```bash
chmod +x start_studio.sh
./start_studio.sh
# 或直接：python3 app.py
```

打开 **http://127.0.0.1:7865** 即可使用。默认只监听本机回环地址 `127.0.0.1`。可用环境变量 `MATRIX_STUDIO_PORT` 修改端口。

### 内置预设（10 套，含从零纯积木模板）

| 预设 | 说明 |
|---|---|
| **从零纯积木示例** | 完全不使用现成 Transformer 块：显式 Token 输入源 + LayerNorm/Linear/Conv1D/Sigmoid/门控相乘残差块 + 纯注意力子层，演示平地起高楼 |
| **多模态实验台 · 紧凑全要素**（默认推荐） | 6 层一屏看完：视觉 + 音频 ctx 接入、跨层跳连、256 维瓶颈旁路多路并联、MTP 与 64D 动作层桥 |
| Nightmare V5 / V4 | 16 层 MoE（前 3 层 Hash 路由、8 专家 top-2 + 1 共享专家），分别对应 64k 与 6400 词表 |
| V5 + 视觉 / V5 + 音频 / 全模态直播脑 | 展示零初始化门控交叉注意力、独立适配器与多模态组合 |
| MiniMind 原版 | 768d / 8 层 Dense SwiGLU、权重绑定 |
| 通用开源风格 | 16 头 / 4 KV 头 GQA，交替 Dense 与 MoE，无 Clamp、无 QK-Norm（适合 LLaMA/Qwen 风格实验） |
| 异构混排 + 多尺度旁路 | Dense / Hash-MoE / 16 专家 MoE 混排 + 旁路降维残差融合 |

如果你的本机没有 Nightmare V5 权重，对应的「V5 SFT / V5 预训练」快捷按钮会自动隐藏；你可以：
1. 用 `NIGHTMARE_V5_SFT` / `NIGHTMARE_V5_PRE` 环境变量指定自己的权重文件；或
2. 在「从权重导入」里填入任意 `.pth` / `.safetensors` / HF 模型目录，或粘贴 `config.json`。

### 典型实验：给 V5 加视觉而尽量不破坏文本能力

1. 载入预设 **V5 + 视觉识别外挂**。
2. 点顶部 **PyTorch 验证**：先跑通 meta 全尺寸参数核对 + 缩尺前后向冒烟。
3. 点顶栏金色按钮 **导出权重**：
   - 源权重填你的 V5 SFT `.pth`；模式选「按层身份 `origin_layer_id`」。
   - 点击生成：模型会把全部 V5 文本层和词表权重继承过来，视觉塔 / 投影 / 交叉注意力参数新初始化，且交叉注意力门控初值为 `0`（`tanh(0)=0`）。
   - 同时生成 `<新文件名>.graph.json` 拓扑文件。下次在「从权重导入」里选这个新权重文件，会**完整还原你的整张自定义拓扑图**。

也可以不继承源权重，勾选「纯新初始化导出」直接生成一份全新的初始权重。

---

## 数值正确性基准（与官方 V5 模型对比）

为了让结构拼装不是“看起来差不多”，我们直接用 Nightmare V5 SFT 权重（`sft_v2_1536_moe.pth`，64k 词表）做了严格对照实验：

- 对照模型：官方 `model_minimind_v4.py` 的 `MiniMindForCausalLMV4`（开启 `swiglu_clamp=True`、Hash 路由前 3 层）与 Matrix Studio `GraphModel`（预设 `Nightmare V5`，未改任何参数）加载同一份 V5 权重（strict 全键匹配、missing/unexpected 均为 0）。
- 精度与输入：GPU FP32，中文 ChatML 提示词（19 tokens）。
- 实测结果（原始记录见 [`docs/benchmark_v5_equivalence.json`](docs/benchmark_v5_equivalence.json)）：

| 指标 | 结果 |
|---|---|
| logits 最大绝对误差 `max_abs_diff` | **0.000000** |
| logits 平均绝对误差 | **0.00000000** |
| logits 余弦相似度 | **0.99999988**（fp32 浮点精度极限） |
| 逐位置 top-1 token 一致率 | **100.00%** |
| 贪婪自回归生成 24 个 token | **与官方模型逐 token 完全相同** |
| 生成文本 | `你好！我是来自阿里云的超大规模语言模型，我叫通义千问。` |

另外在界面「权重·导出 → 加载权重并真实生成一句话」中实测：后台任务把 V5 SFT 权重继承进 `GraphModel`（源参数继承比例 **100%**）后放到 RTX 5080（bf16）生成 30 个 token 用时 **4.06s**，结束后自动 `empty_cache()` 释放显存。

---

## 代码结构与二次开发

```
app.py              Flask 服务与 REST API（分析、验证、路由实测、后台权重任务、导出）
graph_schema.py     节点规格（NODE_SPECS）、形状推导、参数量公式、显存估算、多输入融合计划
runtime_model.py    自包含 PyTorch 运行时 GraphModel、FusionModule、WeightsReader（pth/safetensors）、权重继承
presets.py          10 个内置预设、HF config.json 解析与反向重建
codegen.py          把 graph_schema + runtime_model 合并导出为自包含 model_custom.py，以及训练/迁移模板
static/             原生 HTML / CSS / JavaScript 前端（画布、SVG 贝塞尔连线、层栈、矩阵 SVG 图）
start_studio.cmd    Windows 一键启动
start_studio.sh     macOS / Linux 一键启动
docs/images/        海报与界面配图
docs/promo_copy.md  推广文案参考
```

**新增一种节点类型**需要同步四处（都有清晰的命名约定）：
1. `graph_schema.py` → `NODE_SPECS` 添加端口与参数表单描述，并在 `analyze_graph` 中补充形状推导与参数量公式（参数量测试与 meta 实例化严格核对）。
2. `runtime_model.py` → 在 `GraphModel.__init__` 的节点分支中构建对应的 `nn.Module`，在 `forward` 中实现该节点的执行逻辑；如需保存权重，设置 `_build_canonical_map` 的键前缀。
3. `presets.py` → 在预设或布局函数中选用新节点。
4. 前端无需单独写表单代码：右侧属性表单会自动根据 `NODE_SPECS.params` 生成；特殊可视化卡片可在 `static/app.js` 的 `nodeBodySummary` / `renderInspectorProps` 中扩展。

---

## 已知边界（诚实说明）

- **支持的主干语义范围**：内置 Transformer 层基于 Pre-Norm + 因果 GQA + RoPE（可选 NoPE）+ SwiGLU（可选 Clamp）与 MoE。暂不含原生 MLA（多头潜在注意力）、线性注意力 / Mamba、稀疏注意力内核；你可以用现有节点组合逼近结构做拓扑与权重继承实验，但不等同于原论文算子。
- **HF config 导入与权重继承命名**：LLaMA / Qwen2（Dense）、MiniMind / Nightmare、Mixtral 风格的 `model.layers.*` 键名映射已测试；Qwen2-MoE 等命名差异较大的模型可能需要自定义键映射（当前未内置）。
- **内置视觉/音频塔权重**：默认随机初始化（默认冻结视觉主干、训练投影器，交叉注意力零门控启动），不是预训练好的 CLIP / Whisper 权重。想获得真正的图像/音频理解能力，仍需要用图文/语音数据训练对齐，或替换为你自己的预训练编码器实现。
- **训练脚本定位**：导出的 `train_custom.py` 是便于原型验证的紧凑单卡参考实现（支持 JSONL 文本 SFT、可选逐样本 `image` / `mel` 字段、Muon CPU 动量、bf16），**不是**生产级分布式预训练框架，也不包含分桶 packing 与大模型 ZeRO/FSDP 分片。正式长训建议把导出的模型结构接回你自己的成熟训练器与数据评测门禁。
- **`generate()` 与表达式的定位**：`GraphModel.generate()` 采用全前缀重算（无 KV cache，但因果位置与数值严格等价），适合几十 token 的快速验证和评测对比；生产高并发推理仍需 KV cache / 专用推理框架。`expr_node` 为无参数纯张量运算（AST 白名单限制），如需新增可训练矩阵参数请用 `linear_proj` / `conv1d_seq` 等模块节点。
- **安全与存储**：所有权重继承默认只读打开源文件，且拒绝输出路径等于源路径。`exports/` 目录已在 `.gitignore` 中忽略，防止把生成的大权重误提交到 Git。

## 相关项目

- [MiniMind](https://github.com/jingyaogong/minimind) — 轻量 LLM 开源项目（Apache-2.0），本项目的 Dense 预设与词表结构兼容 MiniMind 生态。
- [NightmareV5](https://github.com/eerrtty2-bili/NightmareV5) — 作者基于 MiniMind 生态训练的 64k 词表 MoE 直播对话模型，本工坊提供了它的默认预设与参数级兼容支持。

## English Summary

**Matrix Studio** is a visual **graphical-programming-style LLM / MoE architecture & weight-assembly studio**. It is not just a model viewer:

- **Start from zero or from presets**: blank canvas, minimal runnable LM skeleton, or a from-scratch primitive-only block template. Shift+drag marquee selection, `复制并串联` (duplicate & chain N copies of any subgraph), JSON project import/export, and local named design snapshots.
- **Primitive & expression blocks**: explicit input sources (token ids / pixels / mel), LayerNorm, Linear, Conv1D on sequences, activations, binary ops (`matmul` etc.), an AST-whitelisted safe tensor-expression node, attention-only blocks, MoE / Hash-MoE / Dense blocks, vision & audio encoder plugins with zero-init gated cross-attention.
- **Matrix-level MoE inspector & real router test**: expand each expert's gate/up/down matrix bars and run the actual checkpoint's router via mmap (`pth` / `safetensors` / HF shard directories) to see token-to-expert assignment.
- **Weight-level inheritance & checkpoints**: reorder layers while `origin_layer_id` preserves each layer's original pretrained weights. Export `.pth` or `.safetensors` with a `.graph.json` sidecar for 100% topology round-trip, plus standalone pure-`torch` `model_custom.py` (includes `.generate()`), `migrate_weights.py` and a Muon SFT trainer template.
- **Verified numerical equivalence**: with Nightmare V5 weights in FP32, `GraphModel` matches the official `MiniMindForCausalLMV4` with **max logit diff = 0.0** and 100% token-identical greedy generation.

Quickstart: `pip install -r requirements.txt` then `python app.py` (or `start_studio.cmd` / `./start_studio.sh`), open `http://127.0.0.1:7865`.

---

## License

[Apache License 2.0](LICENSE)
