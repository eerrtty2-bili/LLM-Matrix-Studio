# Matrix Studio — 可视化大模型架构与权重组装工坊

**[English](README.md) | [简体中文](README.zh-CN.md)**

> 像图形化编程一样从白纸拼出自己的大模型 / MoE 架构，然后直接导出可继承预训练参数的新权重 Checkpoint（`.pth` / `.safetensors`）。
> 纯 Python + 原生网页（**零 npm 构建**），模型运行时**只依赖 PyTorch**。

![Matrix Studio 中文界面与海报](docs/images/poster_zh_1_hero.png)

<details>
<summary><b>更多中文宣传海报（MoE 专家内视、DeltaNet 混合架构与中层块）</b></summary>

![MoE 专家与路由实测](docs/images/poster_zh_2_moe.png)
![不止 Transformer：Loop、扩散、DeltaNet](docs/images/poster_zh_3_blocks.png)
</details>

Matrix Studio 是一个开源的**图形化编程式大模型架构与权重组装工作台**。你可以从完全空白的画布出发，拼装现成 Transformer 块或宽度可调的矩阵权重块，把自定义子图打包成权重共享的循环块（LoopLM 式），用零初始化门控接入视觉/音频外挂，或者搭建掩码扩散语言模型与潜变量 DiT 去噪模型——并且从已有 checkpoint 继承可复用权重，不用手写繁琐的 `nn.Module` 胶水代码。

项目源自 [Nightmare](https://github.com/eerrtty2-bili/NightmareV5) / [MiniMind](https://github.com/jingyaogong/minimind) 生态。**程序界面默认纯英文**，点击顶栏右上角的 **`中文`** 按钮可切换到纯中文界面（源码级模板翻译 + 后端数据映射，不再中英文混杂；浏览器自动记住选择）。

- **第一性原理精简 UI**：右侧只保留 3 个标签（属性 / 验证 / 导出），次要操作收进顶栏「文件 / 工具」下拉菜单；左侧积木手风琴折叠、全局超参默认 4 个核心项、块参数常用 5 项 + 高级折叠，画布底部迷你图例不再遮挡节点。
- **15 套预设与新增积木**：新增原生 **Gated DeltaNet** 线性循环节点（`delta_block`）与 **Gated DeltaNet + Softmax MoE 混合架构预设**（`hybrid_delta`），Transformer 块支持**滑动窗口注意力**（`mask_mode=sliding` + `window_size`）。
- **架构适配参考**：对阅读笔记中 BabyLM、Ark、MSA2、Ledger、Adam-mini、Theta、3FS、Qwen4 专家剪枝等方向的逐项适配分析见 **[docs/architecture_adaptation.md](docs/architecture_adaptation.md)**。推广短文案与配图说明见 [docs/promo_copy.md](docs/promo_copy.md) / [English](docs/promo_copy_en.md)。

---

## 和 Netron / LLaMA-Factory 有什么区别？

| 工具 | 定位 | 与 Matrix Studio 的区别 |
|---|---|---|
| [Netron](https://github.com/lutzroeder/netron)（⭐33.8k） | 只读模型查看器 | Netron 用来看已保存的图；Matrix Studio 用来设计新拓扑并直接生成新权重 |
| [onnx-modifier](https://github.com/ZhangGe6/onnx-modifier)（⭐1.6k） | ONNX 算子图修改 | 面向部署 ONNX 算子图；Matrix Studio 面向 Transformer/MoE 层语义、MoE 专家内部和预训练权重按层继承 |
| [NetBuilder](https://github.com/ashah1002/NetBuilder) / [VisionForge](https://github.com/ForgeOpus/visionforge) | 通用拖拽 CNN/MLP 建模 | 无 MoE 专家内部展开、真实路由实测或预训练权重组装 |
| [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) | 固定 HF 模型的微调参数面板 | LLaMA-Factory 调训练超参不改内部模型图；Matrix Studio 改的是模型结构本身并可导出纯 torch 代码 |

四个核心差异：
1. **矩阵级与 MoE 内视**：连线粗细随维度 D 缩放，块内展示 Q/K/V/O 矩阵尺寸和专家 gate/up/down 卡片；展开 MoE 层可通过 mmap 跑**真实 Router** 看每个专家分到哪些 token。
2. **层身份权重继承（`origin_layer_id`）**：把第 8 层拖到第 3 层上方，继承权重时该块仍取源模型第 8 层参数，调层序不会串权重。
3. **真正的图形化编程拼装**：中层块快速生成、批量改宽、子图存为可复用模板、自定义块打包成循环体。
4. **拓扑不丢的权重文件**：每个导出的 checkpoint 都伴随同名 `.graph.json` 拓扑副本，下次导入时 **100% 还原自定义 DAG**（跨层跳连、多路并联、循环块内部结构），而不是退化成直线堆叠。

---

## 对不同模型架构的适应性与实用性

### 1. 标准与改造型 LLM（当前最强项）
- MiniMind / Nightmare V4/V5 MoE（Hash-MoE + 可学习路由 MoE + 共享专家 + SwiGLU Clamp），LLaMA/Qwen 风格 GQA + SwiGLU（Dense 或 MoE）。
- **不改参数键名**的块内结构变体：**串行 / 并行残差（PaLM 风格）**、**Pre-Norm / Post-Norm**、**因果 / 双向注意力**、纯注意力子层（`FFN = None`）、MTP 多 Token 头、64D 层桥动作/控制头。
- **数值零误差实证**：装入 Nightmare V5 权重在 FP32 下与官方 `MiniMindForCausalLMV4` 对比，logits `max_abs_diff = 0.000000`，贪婪生成 **100% 逐 token 一致**（[基准 JSON](docs/benchmark_v5_equivalence.json)）。

### 2. Loop 循环 / 权重共享架构（LoopLM、Universal Transformer 思路）
外层画布保持有向无环图（DAG），**循环发生在一个 `loop_block` 节点内部**，让内部子图重复执行 `T` 次：
- **`share_weights = true`**：同一组内部参数反复跑 `T` 次（真正的权重绑定循环）；设为 **`false`** 则每一步拥有独立参数。
- 可选 **步序正弦位置编码**：每次迭代往 hidden 里加一步步位置向量，让共享权重的块知道现在是第几次迭代。
- 循环体内部还支持 **`timestep_embed`（勾选 `use_loop_step`）** 按循环步序号生成连续条件向量注入。
- 内部层支持从源 checkpoint **继承权重**（按内部块的 `origin_layer_id` 或执行位置映射），即使开启权重共享也能继承初始化。
- 两种创建方式：在画布框选任意一段子图点 **「打包循环体」**，或在 **「块生成器」选 Loop Block** 快速生成。右侧属性面板点 **「解包编辑内部 (Unpack)」** 可把内部节点铺回画布，改完后重新框选打包。

### 3. 扩散模型（两条已内置原生路径 + 明确边界）
- **掩码扩散语言模型（LLaDA / Dream 路线）**：主干层选 `双向注意力 Bidirectional` + `lm_head`。内置 **`model.generate_diffusion(prompt_ids, mask_token_id, gen_length=..., steps=...)`** 按置信度调度逐步迭代解掩码。预设：`掩码扩散语言模型`。
- **序列 / 潜变量 DiT 去噪模型**：`input_latent`（连续噪声 `z_t`）+ `timestep_embed`（经 `merge_add` 自动广播 `[B,1,D]` 时间条件）+ 双向注意力块 + `noise_pred_head`。`forward` 传入 `noise_target` 时自动计算 **MSE 去噪损失**；内置 **`model.sample_latents((B,L,C), steps=...)`** 执行 **DDIM（`eta=0`）去噪采样循环**。预设：`潜变量 DiT 扩散去噪示例`。
- **诚实边界**：完整的 4D 空间图像 **U-Net 扩散**（原生 Conv2D ResBlock、在 `[B,C,H,W]` 上做下采样/上采样和空间条件）**暂未做成内置原生积木**。当前原生支持的是**掩码 token 扩散**与**序列/潜变量去噪**两类。界面「PyTorch验证」页提供 **「跑扩散/去噪采样循环实测」** 按钮，可直接看到剩余 mask 递减到 0 或迭代去噪循环跑通的轨迹。

---

## 从零新建、中层块与图形化编程

### 三种从零起步（顶栏「+ 从零新建」）
1. **完全空白画布**：0 节点 + 中央快捷添加积木引导层。
2. **最小可运行语言骨架**：`Token 输入源 → Embedding → LM 输出头` 预连线，开箱即跑，往中间塞自己的模块。
3. **纯原子积木自定义块**：全部由原子算子拼出的门控卷积混合块。

所有新建操作都会进入撤销栈（**Ctrl+Z** 退回原图）。

### 块快速生成器（顶栏「块生成器」）
选择块原型（Transformer、矩阵权重块、纯注意力、循环块、潜变量扩散去噪链），自定义：
- 隐藏宽度 `D`、中间宽度 `inner_dim`、FFN 类型、专家数/top_k、Q/KV 头数。
- 注意力掩码（因果/双向）、块内连接（串行/并行）、Norm 位置（Pre/Post）。
- 批量生成块数（1~64 块一次生成）、继承源层起始 `origin_layer_id`、是否自动串进当前主干末端。

### 矩阵权重块（`matrix_block`）
宽度可调的现成矩阵块：
- **MLP 模式**：`Linear(D_in→D_mid) → 激活 → Linear(D_mid→D_out)`
- **SwiGLU 门控模式**：`down(act(gate(h)) * up(h))`，中间宽度 `D_mid` 独立可调
- 残差连接在输入输出宽度不同（`D_in ≠ D_out`）时自动生成 `skip_proj` 投影层衔接，支持前置 RMSNorm 与 Dropout。选多块在右侧可直接看到 W1/W2 或 gate/up/down 矩阵尺寸图。

### 多选、块模板与复用
- **Shift + 左键拖** 框选多个节点（或 **Ctrl + 点击** 多选）；选中组整体一起拖动。
- **批量改宽**：多选条里输入目标宽度，一键把所有选中主干层 / 矩阵块改为同一宽度。
- **串联 / 复制并串联**：把选中子图复制为 N 份首尾串联，并自动把原外部出线接到最后一份拷贝。
- **我的块模板**：把任意拼好的子图存成左侧「我的自定义块模板」，以后点击即可反复实例化。
- **工程文件与快照**：顶栏「导入设计」或直接把 `.json` 文件拖进画布即可打开设计文件（可放 Git 做版本控制）；「快照」面板保存多个本地命名版本用于方案 A/B 对比。

### 底层原子积木（需要极致自由时再用）
显式输入源（`input_ids`、图像、Mel、连续 `latents`）、LayerNorm、RMSNorm、激活、Dropout、时序 Conv1D、二元运算（含 MatMul）、合并节点，以及**安全张量表达式节点**（支持 `a/b/c` 与系数 `p0..p2`，AST 白名单限制，禁 import / `open` / 双下划线 / lambda）。

---



### 新架构支持：NNT（Neural Network of Transformers，64 单元连成网共享一个块）

![NNT 单元网络节点](docs/images/nnt_ui_zh.png)

原生支持了名古屋大学 Hamdi & Sasano 2026-12 提出的 **NNT（Neural Network of Transformers）**：不再像 looped Transformer 那样把全部计算挤在一个循环状态里，而是让 `rows × cols` 个单元各自保留每 token 状态、同步迭代 `P` 轮，并通过可学习的线性通道互相传消息。

- 新增原生 **`nnt_block`（NNT 单元网络块）** 与同名预设（共 **15 套预设**）：右侧可直接改网格层数 `rows`、每层单元数 `cols`、迭代轮数 `passes`（建议 `passes ≥ rows`，否则底层信号尚未传到顶层，工具会自动提醒）、是否共享同一个块，以及通道模式（论文主模型**通信子空间**：缩放拷贝 + 秩一映射、**同位置注意力**对照、**无跨单元通道**消融）。
- 节点卡片直接画出单元网格预览；Inspector 显示缩放拷贝边数、秩一映射对数与公式 (1)(2)；支持 meta 全尺寸参数核对、CPU 缩尺前向反向验证、继承/导出权重 Checkpoint 与导出独立 PyTorch 工程。
- 公式按论文式 (1)(2) 干净参数化实现（`d=16`、4 倍 FFN 时单个单元块参数量为 3,104，与论文一致；节点总参数不含论文为兼容门控对照而保留的未使用硬门控占位参数）。工具保证结构与参数对齐，论文的排序/加法长程泛化准确率需按对应训练协议训练后复现（作者也指出 NNT 语言建模训练吞吐比标准 Transformer 低 5–13 倍）。

## MoE 专家内视与真实路由实测

- 在画布卡片展开 MoE / Hash-MoE 专家矩阵网格，共享专家单独标绿；展开/收起自动按实测高度重排，**卡片零重叠**。
- 点「真实 V5 路由实测」：mmap / `safe_open` 只读该层 `mlp.gate.weight`（或 Mixtral `block_sparse_moe.gate.weight`）和词嵌入行（约 0.1s，不加载整模型），显示每个专家命中 token 数、平均路由权重、样本 token 以及逐 token top-k 分配比例。也支持 `.safetensors` 和 HF 模型目录。

## 权重格式与继承

- **读取格式**：`.pth` / `.bin`（mmap）、单个 `.safetensors`、含分片 `.safetensors` 的 HuggingFace 目录（按需惰性读取，查形状不占数据内存）。
- **键名兼容**：MiniMind V4/V5、LLaMA 风格（`mlp.gate_proj/up_proj/down_proj`）、Mixtral `block_sparse_moe`（`w1/w2/w3` 映射）。多输入融合权重与循环块内部权重可完整回环保存加载。
- **两种导出**：继承源权重或**纯随机初始化导出**；绝不修改或覆盖源文件，临时文件原子写入并计算 SHA-256。
- **粘贴 HF `config.json`** 一键生成主干（支持 `text_config` 嵌套、GQA、MoE、`qwen3` QK-Norm 识别）。
- **数值对齐基准**：见上文 `max_abs_diff = 0.000000` 测试，原始记录 [benchmark_v5_equivalence.json](docs/benchmark_v5_equivalence.json)。

---

## 快速开始

环境要求：Python 3.10+，PyTorch 2.2+，**不需要 Node.js**。

```bash
git clone https://github.com/eerrtty2-bili/LLM-Matrix-Studio.git
cd LLM-Matrix-Studio
pip install -r requirements.txt
```

- **Windows**：双击 `start_studio.cmd`（自动打开浏览器），或运行 `python -X utf8 app.py`
- **macOS / Linux**：`chmod +x start_studio.sh && ./start_studio.sh`（或直接 `python3 app.py`）

浏览器访问 **http://127.0.0.1:7865**。只监听本地回环地址，端口可用环境变量 `MATRIX_STUDIO_PORT` 修改。界面默认英文，右上角点 **`中文`** 切到中文。

### 内置预设（13 套）
多模态实验台（默认）、从零纯积木示例、LoopLM 循环深度示例、掩码扩散语言模型、潜变量 DiT 扩散去噪、Nightmare V5、V5+视觉、V5+音频、全模态直播脑、Nightmare V4、MiniMind 原版、通用开源风格 GQA+MoE、异构混排实验。

本机没有 Nightmare V5 权重时，`V5 SFT` / `V5 预训练` 快捷按钮会自动隐藏。可通过 `NIGHTMARE_V5_SFT` / `NIGHTMARE_V5_PRE` / `TOKENIZER_PATH` 环境变量指定你自己的权重和分词器路径。

---

## 代码结构与二次开发

```
app.py              Flask 接口与后台任务（分析、验证、路由实测、权重继承/导出、实时文本生成、扩散采样循环实测）
graph_schema.py     节点规格（中文基础）、形状推导、参数量公式、多输入融合计划、循环块内层分析、AST 表达式编译
en_specs.py         全部节点/参数/选项英文翻译（界面英文模式加载）
runtime_model.py    纯 PyTorch 运行时 GraphModel、MatrixBlock、LoopBlock、TimestepEmbed、融合与权重读取器、采样器
presets.py          13 个预设、HF config.json 解析、从权重反向重建图
codegen.py          导出自包含 model_custom.py（仅依赖 torch）、migrate_weights.py、train_custom.py
static/i18n.js      中英文引擎（默认英文，静态原文缓存恢复，动态面板渲染后翻译）
static/app.js       画布、无重叠 layoutClean 引擎、块生成器、框选多选、块模板、循环打包/解包
```

新增节点类型时请同步：① `graph_schema.py` 规格与分析分支；② `runtime_model.py` 构建与执行分支；③ `en_specs.py` 英文翻译条目。

## 已知边界（诚实说明）

- 内置主干基于 Pre/Post-Norm + GQA + RoPE（或 NoPE）+ SwiGLU / MoE；MLA、线性注意力/Mamba、自定义 CUDA 核未原生内置。
- 外层图保持 DAG，循环在 `loop_block` 内部执行而不是画布回环箭头。
- 扩散支持掩码语言模型扩散与序列/潜变量去噪；完整 4D 空间 U-Net 图像扩散积木暂未内置。
- 内置 ViT 与音频塔默认随机初始化（非预训练 CLIP/Whisper）；要真正具备感知能力仍需多模态数据训练对齐。
- `generate()` 无 KV cache（全前缀重算，位置与数值严格等价），适合几十 token 的快速验证，不适合高吞吐线上推理。
- 导出的 `train_custom.py` 是带自包含 Muon（CPU 动量选项）的单卡原型训练脚本，不是分布式预训练框架。

## 相关项目与许可证

- [MiniMind](https://github.com/jingyaogong/minimind) — 开源小模型生态（Apache-2.0）
- [NightmareV5](https://github.com/eerrtty2-bili/NightmareV5) — 作者的 64k 词表 MoE 直播模型

Apache License 2.0，见 [LICENSE](LICENSE)。
