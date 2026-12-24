/* Matrix Studio 中英文界面语言引擎（默认英文，可切回中文无损恢复） */
window.MTI18N = (() => {
  const state = { lang: localStorage.getItem("matrix_studio_lang") || "en" };
  const ORIG_TEXT = new WeakMap();
  const ORIG_TITLE = new WeakMap();
  const ORIG_PH = new WeakMap();

  const PRESET_EN = {
    playground: "Multimodal Playground · All-in-One (Recommended)",
    from_scratch: "From-Scratch Primitives (No Built-in Block)",
    loop_lm: "LoopLM Recurrent (Shared-Weight Loop)",
    diffusion_lm: "Masked Diffusion LM (Bidirectional LLaDA-style)",
    latent_diffusion: "Latent DiT Denoiser (Sequence Diffusion)",
    v5: "Nightmare V5 · 1.5B MoE (64k vocab)",
    v5_vision: "V5 + Vision Plugin (Zero-Init Gated Cross-Attn)",
    v5_audio: "V5 + Audio Plugin (Inline Cross-Attn Adapter)",
    v5_omni: "Omni Live Brain (Vision+Audio+MTP+64D Motion Bridge)",
    v4: "Nightmare V4 · 1.5B MoE (6400 vocab)",
    minimind: "MiniMind Original · 768d Dense 8L",
    generic_moe: "Open-Model Style · GQA + Dense/MoE Mix",
    hetero: "Heterogeneous Mix + Multi-Scale Skip",
  };

  const EN_MAP = {
    "留空 = 跟随全局/自动": "Blank = follow global / auto",
    "例如 11, 42, 105, 233, 1024, 4097": "e.g. 11, 42, 105, 233, 1024, 4097",
    "输入": "In",
    "输出": "Out",
    "Muon 动量放 CPU": "Muon momentum on CPU",
    "梯度检查点估算": "Gradient checkpoint est.",
    "点击画布中的节点查看内部矩阵与参数；点击连线标签查看/删除连线。拖动端口圆点可创建新连接。": "Click a node to inspect its matrices and parameters; click an edge label to view or remove it. Drag from a port dot to connect wires.",
    "端口。": "port.",
    "V=32000 · 共享矩阵表": "V=32000 · embedding table",
    "专家I": "Expert I",
    "ctx 交叉注意力": "ctx cross-attn",
    "ViT 外挂": "ViT plugin",
    "音频塔外挂": "Audio tower",
    "输入": "In",
    "输出": "Out",
    "Muon (推荐)": "Muon (recommended)",
    "AdamW": "AdamW",
    "LoopLM 循环深度示例 (权重共享 + 步序编码)": "LoopLM Recurrent (weight-shared + step encoding)",
    "掩码扩散语言模型 (LLaDA 风格 · 双向注意力)": "Masked Diffusion LM (LLaDA-style bidirectional)",
    "多模态实验台 · 紧凑全要素展示 (512d)": "Multimodal Playground · Compact All-in-One (512d)",
    "从零纯积木示例 · 门控卷积 + 纯注意力混合网络": "From-Scratch Primitives · Gated Conv + Pure Attention",

    "载入预设": "Load Preset",
    "块生成器": "Block Builder",
    "+ 从零新建": "+ New From Scratch",
    "导入设计": "Import Design",
    "快照": "Snapshots",
    "从权重导入": "Import Weights",
    "层栈排序": "Layer Stack",
    "整理布局": "Auto Layout",
    "PyTorch 验证": "PyTorch Verify",
    "导出权重 .pth": "Export Weights .pth",
    "导出代码工程": "Export Code Project",
    "全局主干超参数": "Global Architecture",
    "同步到各层": "Sync to Layers",
    "层参数留空时自动跟随全局值。改维度后连线宽度、参数量与显存估算实时更新。": "Blank layer fields follow global values. Widths, parameter counts, and VRAM estimates update live.",
    "组件与外挂库": "Components & Plugins",
    "点击或拖入画布": "Click or drag to canvas",
    "主干与显式输入源": "Backbone & Input Sources",
    "现成与中层块 (推荐直接改宽度)": "Ready & Mid-Level Blocks (Recommended)",
    "扩散与条件积木": "Diffusion & Conditioning",
    "显式输入源": "Explicit Input Sources",
    "原子积木与表达式 (自由拼内部)": "Primitive Atoms & Expressions",
    "原子积木与表达式 (从零拼块)": "Primitive Atoms & Expressions",
    "归一化与维度": "Norm & Dimensions",
    "归一化与连接融合": "Norm & Fusion",
    "连接与融合方式": "Connections & Fusion",
    "视觉 / 音频编码塔": "Vision / Audio Towers",
    "视觉 / 音频外挂": "Vision / Audio Plugins",
    "输出与外挂头": "Output & Plugin Heads",
    "我的自定义块模板 (点击插入)": "My Block Templates (Click to Instantiate)",
    "文本流": "Text",
    "视觉特征": "Vision",
    "音频特征": "Audio",
    "动作/控制": "Motion/Ctrl",
    "维度异常": "Dim Mismatch",
    "连线粗细 ∝ √维度 · 虚线 = 跨层跳连 · hidden/ctx 端口支持多线并联 ·": "Width ∝ √dim · Dashed = skip · Multi-wire on hidden/ctx ·",
    "展开全部 MoE 专家": "Expand All MoE Experts",
    "收起全部 MoE 专家": "Collapse All MoE Experts",
    "维度标签": "Dim labels",
    "适应": "Fit",
    "重设": "Reset",
    "属性·矩阵": "Props · Matrix",
    "检查·显存": "Check · VRAM",
    "PyTorch验证": "PyTorch Verify",
    "权重·导出": "Weights · Export",
    "主干层执行顺序（上下拖动重排）": "Backbone Execution Order (drag to reorder)",
    "重排只改变主干执行链；origin_layer_id 不变，权重继承仍各归各层": "Reorders main chain only; origin_layer_id keeps weights with their layers.",
    "按顺序串联主干": "Chain Main Stack",
    "对齐竖列位置": "Align Column",
    "当前图中没有 Transformer 主干层": "No Transformer blocks in current graph",
    "已选 0 项": "0 selected",
    "宽 D": "Width D",
    "改宽": "Set Width",
    "存为模板": "Save Template",
    "打包循环体": "Pack Loop Body",
    "串联": "Chain",
    "串联选中": "Chain Selected",
    "复制并串联": "Duplicate & Chain",
    "总份数": "Copies",
    "删除选中": "Delete Selected",
    "取消": "Cancel",
    "一张白纸，开始平地起高楼": "A blank canvas — build your model from scratch",
    "左侧「原子积木与表达式」可拼出任意自定义块 · 顶部「+ 从零新建」可换最小骨架 · Shift+拖动可框选": "Use ready/mid-level blocks or atoms from the left · Shift+drag to marquee-select · Ctrl+click multi-select",
    "+ Token 输入源": "+ Token Input",
    "+ 词嵌入表": "+ Embedding",
    "+ Transformer 层": "+ Transformer Block",
    "+ 时序卷积": "+ Temporal Conv1D",
    "+ 张量表达式": "+ Expression",
    "+ LM 输出头": "+ LM Head",
    "节点类型": "Node Type",
    "节点 ID": "Node ID",
    "显示名称": "Display Name",
    "克隆副本": "Clone",
    "定位到画布": "Center on Node",
    "删除节点": "Delete Node",
    "删除节点 (Delete)": "Delete node (Delete)",
    "参数设置": "Parameters",
    "此节点无可调参数": "No parameters for this node",
    "内部矩阵与专家结构图": "Internal Matrix & Expert Structure",
    "矩阵权重块内部尺寸": "Matrix Block Internal Dimensions",
    "循环体内部结构": "Loop Body Structure",
    "内部节点 / 边": "Inner nodes / edges",
    "每步内部参数量": "Params per iteration",
    "解包编辑内部 (Unpack)": "Unpack to Canvas (Edit Inner)",
    "想修改循环体内部的层、宽度或连线，点击「解包编辑内部」把内部节点铺回画布，改完后再框选点「打包循环体」即可。": "Click Unpack to spread inner nodes onto the canvas. Edit them, then marquee-select and click Pack Loop Body to repackage.",
    "连接与张量形状": "Connections & Tensor Shapes",
    "输入连接": "Incoming Wires",
    "输出分发": "Outgoing Wires",
    "未连接": "Not connected",
    "自动/空": "Auto / empty",
    "未分发": "Not wired",
    "断": "x",
    "断开": "Disconnect",
    "选中的连线": "Selected Wire",
    "特征维度": "Feature dim",
    "张量形状": "Tensor shape",
    "源节点": "Source",
    "目标节点": "Target",
    "删除此连线": "Delete Wire",
    "快速上手": "Quick Start",
    "① 调维度": "1. Tune widths",
    "② 换顺序": "2. Reorder",
    "③ 加视觉/音频": "3. Add vision/audio",
    "④ 接 VRM 动作": "4. Motion bridge",
    "：左侧改全局 D 或选中某层改中间维，连线粗细实时变化。": ": edit global D on the left or per-layer widths; edge widths update live.",
    "：节点右上角 ↑↓，或顶部「层栈排序」拖动列表。": ": use ↑↓ on node headers or drag in Layer Stack.",
    "：左侧点 ViT 或音频塔，从右侧输出拖线到主干层左侧": ": click ViT or Audio Tower on the left, wire its output to a block's left ",
    " 端口。": " port.",
    "：添加「64D 层桥」连到任意中间层。": ": wire a 64D Motion Bridge head to any intermediate layer.",
    "查看完整原理指南": "Open Full User Guide",
    "查看完整指南": "Open User Guide",
    "结构校验": "Validation",
    "通过": "Pass",
    "有问题": "Issues",
    "总参数量": "Total Params",
    "每 token 激活(主干)": "Active/token (backbone)",
    "每 token 激活 (主干+适配器)": "Active/token (backbone+adapters)",
    "Transformer 层数": "Transformer Blocks",
    "图结构与维度检查": "Graph & Shape Validation",
    "✓ 所有连接、维度与参数约束校验通过": "✓ All connections, dimensions and parameter constraints passed",
    "✕ 错误：": "✕ Error: ",
    "⚠ 提醒：": "⚠ Warning: ",
    "可训练参数梯度": "Gradients (trainable)",
    "优化器状态 (占显存)": "Optimizer states (GPU)",
    "另占 CPU 内存 (优化器动量)": "Optimizer momentum (CPU RAM)",
    "激活 + 词表 logits 缓冲": "Activations + vocab logits buffers",
    "估算总显存": "Estimated total VRAM",
    "纯权重体积 (BF16/FP16)": "Weights size (BF16/FP16)",
    "权重 (BF16)": "Weights (BF16)",
    "RTX 5080 训练显存预算估算": "RTX 5080 Training VRAM Estimate",
    "预算": "Budget",
    "调整估算条件（同步到全局超参）": "Budget Conditions (syncs to globals)",
    "微批大小 micro_bs": "Micro batch size",
    "训练序列长度 seq_len": "Training sequence length",
    "GPU 显存预算 GB": "GPU VRAM budget (GB)",
    "可训练参数 (冻结": "Trainable (frozen",
    "PyTorch 真实实例化验证": "PyTorch Instantiation Check",
    "两层检查：": "Two-level verification:",
    "运行 PyTorch 前向 + 反向验证": "Run PyTorch Forward + Backward Check",
    "跑扩散/去噪采样循环实测": "Run Diffusion / Denoise Sampling Loop",
    "可选：对比本地 .pth 权重的键名与形状匹配率": "Optional: compare canonical key & shape matches against local weights",
    "不对比": "None",
    "尚未运行。验证不占用你的训练 GPU，CPU 上数秒即可完成。": "Not run yet. Runs on CPU without touching your training GPU.",
    "验证结果": "Verification Results",
    "全部通过": "All Passed",
    "耗时": "Elapsed",
    "meta 全尺寸参数核对": "Full-size param check (meta)",
    "canonical 权重键数": "Canonical weight keys",
    "logits 输出形状": "Logits output shape",
    "文本长度自动对齐": "Text length auto-align",
    "主 CE Loss": "Main CE Loss",
    "MoE 辅助 Loss": "MoE Aux Loss",
    "MTP 辅助 Loss": "MTP Aux Loss",
    "反向梯度参数数": "Params with gradients",
    "纯文本模式前向": "Text-only forward",
    "与权重文件键名形状匹配": "Checkpoint Key & Shape Match",
    "源权重键数": "Source keys",
    "模型 canonical 键数": "Model canonical keys",
    "精确匹配键数": "Exact key+shape matches",
    "测试口径说明": "How the check works",
    "从预训练权重继承生成初始模型": "Inherit Pretrained Weights",
    "源权重 .pth（只读，绝不覆盖）": "Source weights (read-only, never overwritten)",
    "源权重 .pth（mmap 只读，绝不修改或覆盖）": "Source weights .pth (mmap read-only)",
    "层对应规则": "Layer mapping rule",
    "层权重对应规则": "Layer mapping rule",
    "按层身份 origin_layer_id": "By layer identity (origin_layer_id)",
    "按层身份 origin_layer_id（推荐：上下拖动重排层序后，每层仍继承自己原来的权重）": "By origin_layer_id (recommended: each layer keeps its own pretrained weights after reordering)",
    "按执行位置 position": "By execution position",
    "按执行位置 position（新第 i 层依次取源第 i 层权重）": "By execution position (new layer i takes source layer i)",
    "新初始权重保存路径 (.pth)": "Output new initial weights path (.pth)",
    "输出权重保存路径（以 .pth 或 .safetensors 结尾）": "Output checkpoint path (ending in .pth or .safetensors)",
    "自动换一个新文件名": "Generate fresh filename",
    "开始继承权重并生成新 .pth": "Inherit & Generate New .pth",
    "继承源层起始 origin_layer_id (留空=新层)": "Start origin_layer_id for inheritance (blank = new layers)",
    "加载权重并真实生成一句话": "Load Weights & Run Live Generation",
    "加载模型并生成": "Load Model & Generate",
    "提示词 (prompt)": "Prompt",
    "新 token 数": "Max new tokens",
    "温度 (0=贪婪)": "Temperature (0=greedy)",
    "ChatML 包装": "ChatML wrap",
    "模型生成的回复：": "Model generated reply:",
    "填 V5 SFT": "Use V5 SFT",
    "填刚导出的权重": "Use last exported",
    "清空（测随机初始化）": "Clear (random init)",
    "导出可独立运行的 PyTorch 工程": "Export Standalone PyTorch Project",
    "导出完整工程并自动验证": "Export Project & Verify Standalone",
    "下载 graph.json": "Download graph.json",
    "下载 model_custom.py": "Download model_custom.py",
    "下载设计备份": "Download design backup",
    "导出目录（留空自动建到 exports/ 下带时间戳新目录）": "Export directory (blank = timestamped folder under exports/)",
    "运行环境": "Runtime",
    "生成耗时 / 速度": "Gen time / speed",
    "源权重继承比例": "Source weights inherited",
    "新模型继承参数占比": "In inherited share of model",
    "Checkpoint 已写出": "Checkpoint Written",
    "继承完成": "Done",
    "继承预训练权重": "Inherit pretrained",
    "继承预训练权重（推荐）": "Inherit pretrained weights (recommended)",
    "纯新初始化导出": "Fresh random initialization",
    "继承源权重": "Inherited",
    "文件大小": "File size",
    "结果": "Result",
    "复制路径": "Copy path",
    "复制文件路径": "Copy file path",
    "浏览器下载此 .pth": "Download .pth in browser",
    "自动裁非文本": "Auto-strip non-text",
    "循环体内部错误": "Loop body error",
    "MoE 内视": "MoE Inspector",
    "MoE 内部专家与路由分配实测": "MoE Experts & Live Router Assignment",
    "测试 token ID 列表（逗号或空格分隔，留空用内置 16 个样本）": "Test token IDs (comma/space separated; blank = built-in 16 sample tokens)",
    "真实权重 .pth 路径（实测时 mmap 只读 Router 和词嵌入行）": "Checkpoint path (.pth/.safetensors; mmap reads only router & embedding rows)",
    "模拟路由分布": "Simulated Routing",
    "用真实权重实测": "Real Checkpoint Test",
    "在画布收起专家": "Collapse on canvas",
    "在画布展开专家": "Expand on canvas",
    "模拟路由": "Simulate",
    "真实 V5 路由实测": "Real Router Test",
    "右侧专家详情": "Details on Right",
    "收起 ▾": "Collapse ▾",
    "收起": "Collapse",
    "▸ 展开 8 个专家矩阵 + 1 共享专家": "▸ Expand 8 experts + 1 shared",
    "共享权重": "Shared weights",
    "独立权重": "Independent",
    "主干冻结": "Frozen trunk",
    "残差": "Residual",
    "原始输入": "Input Source",
    "投影变换": "Linear Proj",
    "二元算子": "Binary Op",
    "表达式": "Expression",
    "权重绑定": "Tied weights",
    "权重绑定": "Tied weights",
    "MTP 辅助头": "MTP Head",
    "层桥": "Bridge",
    "序列注入": "Seq Inject",
    "残差融合": "Residual Add",
    "RMS 归一化，不改变维度": "RMSNorm, dimension unchanged",
    "无 FFN (Attention-only 子层)": "No FFN (Attention-only)",
    "Logits": "Logits",
    "仅Attn": "Attn-only",
    "专家数 E / top_k (MoE 时)": "Experts E / top_k",
    "矩阵块模式 (matrix)": "Matrix block mode",
    "块原型": "Block archetype",
    "隐藏宽度 D (hidden_size)": "Hidden width D (hidden_size)",
    "中间宽度 inner_dim (矩阵块中间层宽)": "Inner width inner_dim",
    "头数 Q / KV 头数": "Heads Q / KV heads",
    "注意力掩码 (扩散/双向选第二项)": "Attention mask (bidirectional for diffusion)",
    "块内连接 (串行 / 并行残差)": "Block style (serial / parallel)",
    "Norm 位置": "Norm position",
    "循环次数 T / 共享权重": "Iterations T / shared weights",
    "批量生成块数 count": "Number of blocks to generate",
    "生成后放置方式": "Placement",
    "自动接入当前主干末端": "Append to main chain",
    "只摆放出来，手动自由连线": "Place on canvas only (wire manually)",
    "生成块并排版": "Generate Blocks & Layout",
    "块快速生成器 · 选中层块，调宽度规模与连接方式": "Block Builder · Pick blocks, set widths & connections",
    "现成 Transformer 块 (Dense / MoE / Hash-MoE)": "Ready Transformer block (Dense / MoE / Hash-MoE)",
    "矩阵权重块 (Linear / SwiGLU 门控，宽度可调)": "Matrix block (Linear / SwiGLU gated, tunable widths)",
    "纯自注意力子层 (仅 Attention 无 FFN)": "Attention-only sublayer (no FFN)",
    "循环迭代块 (内部 1 个 Transformer 层循环 T 次)": "Loop block (1 inner Transformer block repeated T times)",
    "潜变量扩散去噪骨架 (z_t + t 条件 + 双向层 + 噪声头)": "Latent diffusion denoiser chain (z_t + t + bidirectional + noise head)",
    "因果 Causal": "Causal",
    "双向 Bidirectional": "Bidirectional",
    "串行 Serial": "Serial",
    "并行 Parallel": "Parallel",
    "从零新建一个模型": "Create a Model From Scratch",
    "1 · 完全空白画布": "1 · Completely Blank Canvas",
    "2 · 最小可运行语言骨架（推荐起步）": "2 · Minimal Runnable LM Skeleton (Recommended)",
    "3 · 纯原子积木自定义块（演示图形化编程）": "3 · Primitive-Only Custom Block (Graphical Programming)",
    "0 个节点的纯白纸。输入源、嵌入表、算子、外挂、输出头全部自己决定，100% 自由。": "Zero nodes. Choose every input, layer, operator and head yourself. 100% freedom.",
    "已连好 Token 输入源 → 词嵌入 Embedding → LM 输出头。开箱即可跑通前向/生成，在中间自由插入你的层与支路。": "Pre-wired Token Input -> Embedding -> LM Head. Runs out of the box; insert your own blocks in between.",
    "不用任何现成 Transformer 块：用 LayerNorm + 线性 + Conv1D + Sigmoid 门控 + 张量表达式残差拼一个原创混合块，框选它再点「复制并串联」即可叠成深层网络。": "No built-in Transformer block: a custom hybrid block made of LayerNorm, Linear, Conv1D, Sigmoid gate and expression residual. Marquee-select it and Duplicate & Chain to stack deep.",
    "导入权重文件 (.pth / .safetensors / 模型目录) 或 config.json": "Import Weights (.pth / .safetensors / folder) or config.json",
    "权重文件 / 模型目录路径": "Weight file or model directory path",
    "V5 SFT 最终权重": "V5 SFT final weights",
    "V5 SFT 权重": "V5 SFT weights",
    "V5 预训练权重": "V5 pretrained weights",
    "V5 预训练": "V5 Pretrain",
    "本工坊导出目录": "Studio export folder",
    "只读 mmap 方式读取张量形状与键名，不会把 3GB 权重全载入内存，也不会修改原文件。": "Reads shapes and keys lazily via mmap / safe_open without loading gigabytes into RAM or modifying files.",
    "读取并解析权重": "Inspect Weights",
    "或粘贴 HuggingFace": "Or paste HuggingFace",
    "解析 config.json 并生成图结构": "Parse config.json & Build Graph",
    "本地设计版本快照（保存在浏览器 localStorage）": "Local Design Snapshots (browser localStorage)",
    "给当前画布设计起个名字": "Name for the current canvas design",
    "保存快照": "Save Snapshot",
    "恢复": "Restore",
    "下载": "Download",
    "删除": "Delete",
    "导出当前设计的权重 Checkpoint (.pth / .safetensors)": "Export Checkpoint (.pth / .safetensors)",
    "允许覆盖目标输出文件（源文件仍受保护绝不覆盖）": "Allow overwriting target output file (source file never overwritten)",
    "允许覆盖同名输出文件（源权重仍绝不覆盖）": "Allow overwriting target file (source never overwritten)",
    "切换格式 (.pth / safetensors)": "Toggle format (.pth / safetensors)",
    "生成并写出权重 Checkpoint": "Generate & Write Checkpoint",
    "精度": "Dtype",
    "纯 torch 模型定义": "standalone torch model",
    "完成": "Done",
    "后台任务执行中": "Background job running",
    "后台任务运行中": "Background job running",
    "正在生成权重文件": "Writing weights file",
    "正在 mmap 读取权重头与张量元数据…": "Reading weight metadata via mmap…",
    "正在构建模型并运行 PyTorch 前向/反向测试，请稍候…": "Building model and running forward/backward check…",
    "MoE 辅助 Loss": "MoE Aux Loss",
    "原": "Orig",
    "新": "New",
  };

  const EN_RULES = [
    [/^已选\s*(\d+)\s*项$/, "$1 selected"],
    [/^第\s*(\d+)\s*层$/, "Layer $1"],
    [/^第\s*(\d+)\s*层\s*\((.+)\)$/, "Layer $1 ($2)"],
    [/^执行#(\d+)$/, "Exec#$1"],
    [/^源L(\d+)$/, "SrcL$1"],
    [/^专家\s*#(\d+)\s*●?$/, "Expert #$1"],
    [/^专家\s*(\d+)$/, "Expert $1"],
    [/^●\s*#(\d+)(?:\s*×(\d+))?$/, (m, a, b) => b ? `● #${a} ×${b}` : `● #${a}`],
    [/^共享\s*#(\d+)$/, "Shared #$1"],
    [/^预算\s*([\d.]+)\s*GB$/, "Budget $1 GB"],
    [/^预算\s+([\d.]+)\s+GB$/, "Budget $1 GB"],
    [/^token\s+(\d+)\s*→$/, "token $1 →"],
    [/^命中\s*(\d+)\s*个$/, "$1 hits"],
    [/^逐 token 命中专家与路由权重$/, "Per-token expert routing & weights"],
    [/^路由占比\s*([\d.]+)%\s*·\s*平均 top-k 权重\s*([\d.]+)%$/, "Share $1% · mean top-k w $2%"],
    [/^样本 token:\s*(.+)$/, "Sample tokens: $1"],
    [/^单专家参数\s+(.+)$/, "Per-expert params $1"],
    [/^本层参数\s+(.+)\s*·\s*激活\s+(.+)$/, "Block params $1 · active $2"],
    [/^本块参数\s+(.+)$/, "Block params $1"],
    [/^每专家参数/, "Expert params"],
    [/^参数匹配率/, "Param match"],
    [/^训练显存估算\s+([\d.]+)\s*\/\s*([\d.]+)\s*GB$/, "Est. VRAM $1 / $2 GB"],
    [/^估算训练显存/, "Est. training VRAM"],
    [/^可训练参数 \(冻结\s+(.+)\)$/, "Trainable (frozen $1)"],
    [/^每 token 激活\s*\((.+)\)$/, "Active/token ($1)"],
    [/^(\d+)\s*个节点\s*·\s*参数量\s+(.+)$/, "$1 nodes · params $2"],
    [/^桥宽\s*(\d+)D\s*·\s*(\d+)\s*动作通道\s*·\s*(\d+)\s*表情$/, "Bridge ${$1}D · $2 motion ch · $3 emotions"],
    [/^桥宽\s*(.+?)D\s*·\s*(.+?)\s*动作通道\s*·\s*(.+?)\s*表情$/, "Bridge $1D · $2 motion ch · $3 emotions"],
    [/^核\s*k=(\d+)\s*·\s*stride=(\d+)\s*→\s*(.+)\s*通道$/, "k=$1 · stride=$2 → $3 ch"],
    [/^额外预测 depth=(.+?)\s*·\s*权重\s*(.+)$/, "Extra depth=$1 · loss w $2"],
    [/^门控 tanh\((.+)\)\s*·\s*(.+)\s*头$/, "gate tanh($1) · $2 heads"],
    [/^输出维度\s*V\s*=\s*(.+)$/, "Output vocab V = $1"],
    [/^out\s*=\s*(.+?)·a\s*\+\s*(.+?)·b$/, "out = $1·a + $2·b"],
    [/^(out = .+?\(自动投影\))$/, "out (auto-project)"],
    [/^\+(\d+)共享$/, "+$1 shared"],
    [/^(\d+)专家·top(\d+)$/, "$1 exp · top$2"],
    [/^(\d+)专家·哈希$/, "$1 exp · hash"],
    [/^多路并联×(\d+)·(.+)$/, "Multi-in ×$1"],
    [/^多源ctx×(\d+)联合$/, "Multi-ctx ×$1"],
    [/^图像 token 数 ≈\s*(.+?)\s*×\s*(.+)$/, "Image tokens ≈ $1 × $2"],
    [/^音频 token 数 ≈\s*(.+?)\s*×\s*(.+)$/, "Audio tokens ≈ $1 × $2"],
    [/^共享专家 shared_experts ×\s*(\d+)（所有 token 始终激活，不经路由选择）$/, "Shared experts × $1 (always active, un-routed)"],
    [/^共享专家\s*\(shared_experts\)$/, "Shared experts"],
    [/^展开\s*(\d+)\s*个专家矩阵\s*\+\s*(\d+)\s*共享专家$/, "Expand $1 experts + $2 shared"],
    [/^▸\s*展开\s*(.+)$/, "▸ Expand $1"],
    [/^真实权重演示：(.+)$/, "Real-weight demo: routing hit distribution shown on cards"],
    [/^模拟演示：(.+)$/, "Simulated demo shown on cards"],
  ];

  function translateString(str) {
    if (!str || !/[㐀-鿿]/.test(str)) return str;
    const trimmed = str.trim();
    if (EN_MAP[trimmed]) {
      return str.replace(trimmed, EN_MAP[trimmed]);
    }
    let s = str;
    for (const [re, rep] of EN_RULES) {
      if (re.test(s.trim())) {
        s = s.replace(re, rep);
      }
    }
    // 通用短语清理（处理含动态拼接片段）
    const phraseMap = [
      ["专家中间维 I=", "expert inner width I="],
      ["（已接 ctx）", " (ctx connected)"],
      ["关注 K/V", "attends K/V"],
      ["路由器", "Router"],
      ["单输入", "single input"],
    ];
    for (const [a, b] of phraseMap) s = s.split(a).join(b);
    s = s.replace(/\((可选),\s*默认\s*([^)]+)\)/g, "(optional, default $2)");
    s = s.replace(/ctx \(外挂上下文·可选\)/g, "ctx (modality ctx · optional)");
    s = s.replace(/pixels \(可选, 默认 pixel_values\)/g, "pixels (optional, default pixel_values)");
    s = s.replace(/mel \(可选, 默认 audio_mel\)/g, "mel (optional, default audio_mel)");
    s = s.split("(可选)").join("(optional)");
    return s;
  }

  function walkNodes(root, cb) {
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT | NodeFilter.SHOW_ELEMENT, {
      acceptNode(node) {
        if (node.nodeType === Node.ELEMENT_NODE) {
          const tag = node.tagName;
          if (tag === "SCRIPT" || tag === "STYLE" || tag === "INPUT" || tag === "TEXTAREA") return NodeFilter.FILTER_REJECT;
          if (node.closest && (node.closest(".lang-en") || node.closest(".no-i18n"))) {
            // 英文帮助块自带英文不需要翻译
          }
          return NodeFilter.FILTER_ACCEPT;
        }
        const p = node.parentElement;
        if (p && (p.tagName === "SCRIPT" || p.tagName === "STYLE")) return NodeFilter.FILTER_REJECT;
        return NodeFilter.FILTER_ACCEPT;
      },
    });
    const list = [];
    let n;
    while ((n = walker.nextNode())) list.push(n);
    for (const x of list) cb(x);
  }

  function translateCurrentTree(root) {
    if (!root) return;
    for (const el of root.querySelectorAll("[placeholder], [title]")) {
      if (el.closest(".lang-en")) continue;
      if (el.hasAttribute("placeholder")) {
        const p = el.getAttribute("placeholder");
        el.setAttribute("placeholder", translateString(p));
      }
      if (el.hasAttribute("title")) {
        const t = el.getAttribute("title");
        el.setAttribute("title", translateString(t));
      }
    }
    walkNodes(root, (node) => {
      if (node.nodeType === Node.TEXT_NODE) {
        if (node.parentElement && node.parentElement.closest(".lang-en")) return;
        const nv = translateString(node.nodeValue);
        if (nv !== node.nodeValue) node.nodeValue = nv;
      } else if (node.nodeType === Node.ELEMENT_NODE) {
        if (node.hasAttribute("title")) {
          const t = node.getAttribute("title");
          const nt = translateString(t);
          if (nt !== t) node.setAttribute("title", nt);
        }
        if (node.hasAttribute("placeholder")) {
          const p = node.getAttribute("placeholder");
          const np = translateString(p);
          if (np !== p) node.setAttribute("placeholder", np);
        }
      }
    });
  }

  const DYNAMIC_SELECTOR = "#rtab-props, #rtab-check, #rtab-verify, #rtab-export, #palette, #stack-list, #sel-bar, #empty-canvas-hint, #nodes-layer, #verify-result-box, #export-result-box, #mig-status-box";

  function isInDynamic(node) {
    const el = node.nodeType === Node.ELEMENT_NODE ? node : node.parentElement;
    return !!(el && el.closest && el.closest(DYNAMIC_SELECTOR));
  }

  function applyStatic(lang) {
    // 缓存静态 DOM 原文；英文模式翻译，中文模式恢复原文
    walkNodes(document.body, (node) => {
      if (isInDynamic(node)) return;
      if (node.nodeType === Node.TEXT_NODE) {
        if (node.parentElement && node.parentElement.closest(".lang-en")) return;
        if (!ORIG_TEXT.has(node)) ORIG_TEXT.set(node, node.nodeValue);
        const orig = ORIG_TEXT.get(node);
        node.nodeValue = lang === "en" ? translateString(orig) : orig;
      } else if (node.nodeType === Node.ELEMENT_NODE) {
        if (node.hasAttribute("title")) {
          if (!ORIG_TITLE.has(node)) ORIG_TITLE.set(node, node.getAttribute("title"));
          const orig = ORIG_TITLE.get(node);
          node.setAttribute("title", lang === "en" ? translateString(orig) : orig);
        }
        if (node.hasAttribute("placeholder")) {
          if (!ORIG_PH.has(node)) ORIG_PH.set(node, node.getAttribute("placeholder"));
          const origP = ORIG_PH.get(node);
          node.setAttribute("placeholder", lang === "en" ? translateString(origP) : origP);
        }
      }
    });
    for (const el of document.body.querySelectorAll("[placeholder]")) {
      if (isInDynamic(el)) continue;
      if (!ORIG_PH.has(el)) ORIG_PH.set(el, el.getAttribute("placeholder"));
      const origP = ORIG_PH.get(el);
      el.setAttribute("placeholder", lang === "en" ? translateString(origP) : origP);
    }
    const brandSub = document.querySelector(".brand-sub");
    if (brandSub) brandSub.textContent = lang === "en" ? "Visual LLM / MoE Architecture & Weight Studio" : "MiniMind / Nightmare 可视化架构设计器";
    const brandTitleSpan = document.querySelector(".brand-title span");
    if (brandTitleSpan) brandTitleSpan.textContent = lang === "en" ? "Matrix Studio" : "矩阵工坊";
    const btn = document.getElementById("btn-lang-toggle");
    if (btn) btn.textContent = lang === "en" ? "中文" : "EN";
  }

  function applyDynamic() {
    if (state.lang !== "en") return;
    for (const sel of ["#rtab-props", "#rtab-check", "#rtab-verify", "#rtab-export", "#palette", "#stack-list", "#sel-bar", "#empty-canvas-hint", "#nodes-layer"]) {
      const el = document.querySelector(sel);
      if (el) translateCurrentTree(el);
    }
    const vrb = document.getElementById("vram-pill");
    if (vrb) vrb.textContent = translateString(vrb.textContent);
    const cnt = document.getElementById("sel-count");
    if (cnt) cnt.textContent = translateString(cnt.textContent);
  }

  function tToast(msg) {
    if (state.lang !== "en") return msg;
    let s = translateString(msg);
    s = s.replace(/^已载入「(.+)」（按 Ctrl\+Z 可撤销返回原图）$/, "Loaded \"$1\" (Ctrl+Z to undo)");
    s = s.replace(/^已把选中的\s*(\d+)\s*个节点复制串联为\s*(\d+)\s*份.+$/, "Duplicated and chained $1 selected nodes into $2 copies");
    s = s.replace(/^已添加「(.+)」，请从端口拖线连接$/, "Added \"$1\" — wire ports together");
    s = s.replace(/^已新建一层.+$/, "Added a new block and appended to main chain");
    s = s.replace(/^已把层移动到执行位置\s*#(\d+).+$/, "Moved layer to execution position #$1 (origin_layer_id preserved)");
    s = s.replace(/^已把该层从 #(\d+) 拖动到 #(\d+).+$/, "Moved layer from #$1 to #$2");
    s = s.replace(/^已保存设计快照：(.+)$/, "Saved snapshot: $1");
    return s;
  }

  function ensureHelpBilingual() {
    const hc = document.querySelector(".help-content");
    if (!hc || hc.dataset.bilingReady === "1") return;
    hc.dataset.bilingReady = "1";
    const zhWrap = document.createElement("div");
    zhWrap.className = "lang-zh";
    zhWrap.innerHTML = hc.innerHTML;
    const enWrap = document.createElement("div");
    enWrap.className = "lang-en";
    enWrap.innerHTML = `
      <h4>1. Core Concept: Width = Dimension &amp; Matrix Shapes</h4>
      <p>Every wire represents a tensor stream: <b>line thickness scales with feature dimension D (√D)</b> and the pill shows D. Selecting a block shows its <b>Q/K/V/O projection sizes, MoE expert matrix cards (top-k, shared experts) and router</b> in the right panel. Dashed lines are cross-layer skips.</p>
      <h4>2. From Scratch &amp; Graphical Programming</h4>
      <ul>
        <li><b>+ New From Scratch</b> offers: a completely blank canvas (with quick-add hints), a minimal runnable LM skeleton (Token Input → Embedding → LM Head), or a primitive-only custom block.</li>
        <li><b>Block Builder</b> creates ready Transformer blocks, width-tunable Matrix blocks, Loop blocks or latent diffusion chains with your chosen widths, FFN style and mask mode, and appends them to the main chain.</li>
        <li><b>Marquee select</b> with Shift+drag (or Ctrl+click) to move a group, apply a batch width, chain them, <b>Duplicate &amp; Chain</b> into N copies, save as a reusable template, or <b>Pack Loop Body</b>.</li>
      </ul>
      <h4>3. Loop Architectures (LoopLM / Universal Transformer style)</h4>
      <p>Marquee-select nodes and click <b>Pack Loop Body</b> (or use Block Builder → Loop block). The single <code>loop_block</code> node executes its inner graph T times. Enable <code>share_weights</code> so the same parameters run T times, plus sinusoidal step encoding so shared weights know which step it is. Use <b>Unpack to Canvas</b> in the inspector to edit the inner structure. Outer connections stay a DAG (no visual cycle arrows).</p>
      <h4>4. Diffusion Models (Two Supported Paths)</h4>
      <ul>
        <li><b>Masked Diffusion LM (LLaDA style)</b>: set Transformer layers to <code>Bidirectional</code> attention + LM Head. Use <code>model.generate_diffusion(prompt_ids, mask_token_id, ...)</code> for iterative unmasking.</li>
        <li><b>Latent / Sequence DiT Denoiser</b>: <code>input_latent</code> (z_t) + <code>timestep_embed</code> added via <code>merge_add</code> (broadcast [B,1,D]) + bidirectional blocks + <code>noise_pred_head</code>. Pass <code>noise_target</code> to forward for automatic MSE loss, and call <code>model.sample_latents((B,L,C), steps=...)</code> for DDIM sampling.</li>
      </ul>
      <h4>5. MoE Expert Visualization &amp; Real Router Test</h4>
      <p>Expand experts on any MoE card. <b>Real Router Test</b> reads just the router weight and embedding rows via mmap (no 3GB model load) and shows how many tokens each expert receives, plus per-token top-k assignments.</p>
      <h4>6. Exporting Checkpoints &amp; Code</h4>
      <p>Topbar <b>Export Weights</b> builds a new <code>.pth</code> or <code>.safetensors</code> checkpoint (inheriting base weights by <code>origin_layer_id</code> or fresh init) and writes a sidecar <code>.graph.json</code> so re-importing restores the exact custom topology. <b>Export Code Project</b> writes a pure-torch standalone <code>model_custom.py</code> (with <code>.generate()</code>), <code>migrate_weights.py</code> and a Muon training template.</p>
      <p class="muted-small">Shortcuts: Delete remove selection · Ctrl+D clone · Ctrl+Z undo · Esc clear selection · Ctrl+S download graph JSON</p>`;
    hc.innerHTML = "";
    hc.appendChild(enWrap);
    hc.appendChild(zhWrap);
  }

  function setBodyLangClass(lang) {
    document.body.classList.toggle("ui-lang-en", lang === "en");
    document.body.classList.toggle("ui-lang-zh", lang === "zh");
  }

  ensureHelpBilingual();
  setBodyLangClass(state.lang);

  return {
    get lang() { return state.lang; },
    set lang(v) { state.lang = v; localStorage.setItem("matrix_studio_lang", v); },
    PRESET_EN, applyStatic, applyDynamic, tToast, setBodyLangClass, ensureHelpBilingual,
  };
})();
