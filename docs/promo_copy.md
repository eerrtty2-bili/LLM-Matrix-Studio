# Matrix Studio 推广文案与配图（中文）

> 配套海报均在 `docs/images/` 下：
> - `poster_zh_1_hero.png` — 主视觉：把模型架构画出来，直接导出真权重
> - `poster_zh_2_moe.png` — MoE 专家展开与路由实测特写
> - `poster_zh_3_blocks.png` — Loop / 扩散 / Gated DeltaNet 混合架构与中层块
>
> 英文海报与英文文案见 [promo_copy_en.md](promo_copy_en.md)。
> 仓库地址：https://github.com/eerrtty2-bili/LLM-Matrix-Studio

## 怎么定位这个工具？（发推广时建议怎么说）

不要只叫“模型可视化工具”（容易让人联想到只读的 Netron），也不要叫“模型训练平台”（那是 LLaMA-Factory 的定位）。

推荐定位一句话：
- **正式名称**：可视化大模型架构设计与权重组装工坊（Graphical LLM Architecture Studio）。
- **面向新手的说法**：大模型架构的“图形化编程积木”——像搭积木/连节点一样自己定制模型结构，画完能直接生成真的能跑的模型权重。
- **面向进阶玩家的差异点**：连的不是抽象函数流程图，而是真实的矩阵维度、MoE 专家与层身份权重继承；拖完图层就能导出继承 V5 或随机初始化的 `.pth` / `.safetensors`。

---

## 短文案 1：主推版（配 poster_zh_1_hero.png）

**像图形化编程一样，从零设计你自己的大模型结构**

做了一个开源小工具 Matrix Studio：在网页画布上拖 Transformer 块、矩阵块、MoE 专家或视觉/音频外挂，连线粗细就是张量维度，线的连法就是你的模型拓扑。

- 想改层宽、专家数、循环次数？点一下直接改，参数量和 16GB 显存占用实时重算。
- 想给模型加视觉/音频？把编码器拖到画布，接一根线到中间层的 `ctx` 端口，自动生成零初始化交叉注意力，不扰动原来的预训练输出。
- 改完不只是看张图：在 CPU 上直接跑前向+反向验证，然后一键导出新的 `.pth` / `.safetensors` 权重 Checkpoint（可继承已有模型权重，也可纯随机初始化），连跨层跳连和自定义连线都保存在配套拓扑文件里，下次导入 100% 原样还原。

纯 Python + 原生网页，零 npm 构建，默认英文界面，右上角一键切纯中文。
GitHub: https://github.com/eerrtty2-bili/LLM-Matrix-Studio

---

## 短文案 2：MoE 玩家向（配 poster_zh_2_moe.png）

**把 MoE 拆开给你看：每个专家的矩阵和路由都摆到桌面上**

市面上的模型查看器大多只能看到一堆层名和参数量。Matrix Studio 会把每个 MoE 层的专家展开成彩色矩阵卡片：gate / up / down 各多宽、哪些专家被激活、共享专家有几条，一目了然。

最实用的是「真实路由实测」：不用把 3GB 的模型完整加载进显存，工具用 mmap 只读真实 checkpoint 里那一层的 Router 权重和词嵌入行，算出每个专家实际分到多少 token、权重多少，画布上的专家卡片同步点亮。你也可以直接改专家数 E、top-k 或专家中间维，把剪枝/扩专家后的结构和参数量变化画出来，再导出成新的权重文件。

适合想直观理解 MoE、或者想自己动手改 MoE 结构的入门和进阶玩家（开源、纯本地运行）。

---

## 短文案 3：进阶架构玩家向（配 poster_zh_3_blocks.png）

**不只会拼标准 Transformer：循环权重共享、扩散模型、Gated DeltaNet 都能在画布上连**

最近看 BabyLM 的线性注意力讨论，顺手给 Matrix Studio 加了原生 Gated DeltaNet 块（`delta_block`）和“Gated DeltaNet + Softmax MoE”混合架构预设，以及滑动窗口注意力（`sliding` + `window_size`）。现在画布内置 15 套预设：

- 标准 GQA + MoE / Hash-MoE / Dense 混排
- LoopLM 式权重共享循环块（内部子图可解包编辑再打包，循环次数 T 随便调）
- LLaDA 风格双向掩码扩散语言模型（带迭代解掩码采样实测）
- 序列潜变量 DiT 去噪模型（带 DDIM 去噪循环实测）
- Gated DeltaNet + Softmax + MoE 混合架构

拼法有两种：图省事就用「块快速生成器」选现成 Transformer / 矩阵块 / 循环块，填宽度和数量一键生成；想彻底自定义就从「纯原子积木」拼 LayerNorm + Linear + Conv1D + 张量表达式，框选后还能打包成循环块或存成自己的块模板。

---

## 极简一句话（适合评论区 / 置顶 / 简介）

- 画节点、连张量、改矩阵宽度，像图形化编程一样设计自己的大模型，并直接导出能继承预训练参数的新权重 Checkpoint。开源、纯 Python 零前端构建：github.com/eerrtty2-bili/LLM-Matrix-Studio
- 不只是把模型结构画出来看：MoE 每个专家能展开测真实路由，自己拼的拓扑能直接生成 `.pth` 权重和可运行的 PyTorch 工程。

## 发布小贴士

1. 发 X / 小红书 / B站动态：首图放 `poster_zh_1_hero.png`，第二张放 `poster_zh_2_moe.png`。
2. 发 V2EX / 知乎 / 即刻：先说明“自己做了给入门玩家和模型折腾党用的可视化模型结构编辑器，也能导出真权重”，再贴链接；诚实说明 KV 缓存加速内核类论文（如稀疏检索策略）在工具里只能搭骨架，会更得专业读者好感（详见 [architecture_adaptation.md](architecture_adaptation.md)）。

---

## 短文案 4：跟进 NNT 热点（配 poster_zh_3_blocks.png）

**刚看到名古屋大学的 NNT（Neural Network of Transformers）——把 64 个 Transformer 单元连成网共享一个块，我把它做成可视化积木放进 Matrix Studio 了**

刷到 @Zen_with_AI 总结的 NNT 论文：looped Transformer 把所有中间计算挤进一个循环状态，而 NNT 让网格里的每个单元保留自己的状态、同步迭代传消息，57K 参数就在超长排序/加法上超过了 232K 的 loop。

现在打开 Matrix Studio 选 **「NNT 神经网络 Transformer」** 预设（或从积木库拖 `NNT 单元网络块`）就能直接拼这种结构：
- 右侧直接改网格 `rows × cols`、迭代轮数 `passes`、共享一个块还是每格独立块；
- 通道模式下拉直接切换论文三种设置：**通信子空间**（缩放拷贝+秩一映射）、**同位置注意力**对照、**无通道消融**，切一下就能点「验证」在 CPU 上跑前向+反向，再导出成新的 `.pth` 权重文件！
- 节点卡片上还会直接画出这个小网格，蓝色是每轮注入输入的底层，紫色是最后取平均读出的顶层。

当然按论文口径提醒一句：这种分布状态的优势目前主要在特定短训长测的算法任务上，语言建模训练吞吐比标准 Transformer 低 5~13 倍——拿来本地改结构做对照实验正合适。
