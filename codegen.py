"""把当前设计导出为自包含 PyTorch 工程（model_custom.py / migrate_weights.py / train_custom.py）。"""
from __future__ import annotations

import json
import re
from pathlib import Path

STUDIO_DIR = Path(__file__).resolve().parent


def generate_model_py(graph: dict) -> str:
    schema_src = (STUDIO_DIR / "graph_schema.py").read_text(encoding="utf-8")
    runtime_src = (STUDIO_DIR / "runtime_model.py").read_text(encoding="utf-8")
    # 去掉跨文件 import，使两个文件合并到同一命名空间后可独立运行
    runtime_lines = [
        ln for ln in runtime_src.splitlines()
        if not ln.strip().startswith("from graph_schema import")
    ]
    runtime_clean = "\n".join(runtime_lines)
    # 去掉文件开头的 coding docstring 外的 __future__ 重复（放最前统一声明）
    schema_clean = schema_src.replace("from __future__ import annotations", "")
    runtime_clean = runtime_clean.replace("from __future__ import annotations", "")
    graph_json = json.dumps(graph, ensure_ascii=False, indent=2)

    return (
        '"""Matrix Studio 导出的自包含模型定义。仅依赖 PyTorch，无需 transformers。\n'
        "用法:\n"
        "    from model_custom import build_model_from_config, load_checkpoint_mmap\n"
        "    model = build_model_from_config()\n"
        "    model.load_minimind_state_dict(torch.load('base.pth', map_location='cpu'))\n"
        '"""\n'
        "from __future__ import annotations\nimport json\n\n"
        + schema_clean
        + "\n\n"
        + runtime_clean
        + "\n\nDEFAULT_GRAPH_CONFIG = json.loads(r'''\n"
        + graph_json.replace("'''", "\\'\\'\\'")
        + "\n''')\n\n"
        + (
            "def build_model_from_config(graph=None, dtype=None):\n"
            "    g = copy.deepcopy(graph) if graph is not None else copy.deepcopy(DEFAULT_GRAPH_CONFIG)\n"
            "    if dtype is not None:\n"
            "        old = torch.get_default_dtype()\n"
            "        torch.set_default_dtype(dtype)\n"
            "        try:\n"
            "            m = GraphModel(g)\n"
            "        finally:\n"
            "            torch.set_default_dtype(old)\n"
            "        return m\n"
            "    return GraphModel(g)\n\n\n"
            "def save_canonical_weights(model, path):\n"
            "    save_model_weights(model, path)\n"
        )
    )


MIGRATE_PY_TEMPLATE = r'''"""从 Nightmare V4/V5 或 MiniMind 权重继承匹配参数到新设计模型。

示例:
    python migrate_weights.py --source "/path/to/base_model.pth" --out "./init_custom.pth" --mode origin
"""
import argparse
import gc
import json
from pathlib import Path

import torch

from model_custom import build_model_from_config, load_checkpoint_mmap, inherit_weights, save_model_weights


def main():
    here = Path(__file__).resolve().parent
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="", help="源权重 .pth 路径（只读；留空则按设计随机初始化导出全新权重）")
    ap.add_argument("--out", required=True, help="新初始权重输出 .pth 路径（不能与 source 相同）")
    ap.add_argument("--graph", default=str(here / "model_graph.json"), help="图结构 JSON")
    ap.add_argument("--mode", choices=["origin", "position"], default="origin",
                    help="origin=按 origin_layer_id 继承原层权重（拖动重排后推荐）；position=按新执行位置继承")
    ap.add_argument("--dtype", choices=["fp16", "bf16"], default="fp16")
    args = ap.parse_args()

    src_path = Path(args.source).resolve() if args.source else None
    out_path = Path(args.out).resolve()
    if src_path is not None:
        if src_path == out_path:
            raise SystemExit("安全拒绝：输出路径与源权重相同，绝不覆盖原权重。")
        if not src_path.is_file():
            raise SystemExit(f"源权重不存在: {src_path}")

    graph = json.loads(Path(args.graph).read_text(encoding="utf-8"))
    dt = torch.float16 if args.dtype == "fp16" else torch.bfloat16
    print(f"[1/3] 构建模型 (dtype={dt}) ...")
    model = build_model_from_config(graph, dtype=dt)
    if src_path is not None:
        print(f"[2/3] 继承权重: {src_path} (mode={args.mode})")
        report = inherit_weights(model, str(src_path), mode=args.mode, dtype=dt)
    else:
        print("[2/3] 未指定 --source，保留随机初始化权重")
        report = {"mode": "fresh_init", "matched_param_ratio": 0.0, "matched_params": 0,
                  "total_model_params": sum(p.numel() for p in model.parameters()),
                  "new_tensors": len(list(model.canonical_state_dict().items()))}
    out_path.parent.mkdir(parents=True, exist_ok=True)
    print(f"[3/3] 保存新权重: {out_path}")
    save_model_weights(model, out_path)
    out_path.with_suffix(".graph.json").write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    report["source"] = str(src_path) if src_path else ""
    report["output"] = str(out_path)
    report["graph_name"] = graph.get("name")
    report_path = out_path.with_suffix(".inherit_report.json")
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"完成: 参数匹配率 {report['matched_param_ratio']*100:.2f}% "
          f"({report['matched_params']:,}/{report['total_model_params']:,})，"
          f"新增/初始化张量 {report['new_tensors']} 个，报告: {report_path}")


if __name__ == "__main__":
    main()
'''


TRAIN_PY_TEMPLATE = r'''"""自包含训练脚本：支持 JSONL SFT 数据、可选图像/Mel 字段、Muon(动量可放 CPU)/AdamW、bf16。

数据格式 (jsonl 每行一条):
  {"messages": [{"role":"user","content":"..."}, {"role":"assistant","content":"..."}]}
  或 {"text": "..."}
  可选字段: "image": "path/to/img.jpg" (若图中接了 pixel_values 视觉编码器)
            "mel": "path/to/mel.npy"    (若图中接了 audio_mel 音频编码器)

示例 (RTX 5080 16GB):
    python train_custom.py --data your_sft.jsonl --tokenizer /path/to/tokenizer --from_weight ./init_v5.pth --optimizer muon --muon_cpu --batch_size 1 --accum_steps 8 --seq_len 1024
"""
import argparse
import json
import math
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from model_custom import build_model_from_config, load_checkpoint_mmap, save_canonical_weights, load_checkpoint_mmap


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    assert G.ndim == 2
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.float()
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X


class Muon(torch.optim.Optimizer):
    """轻量 Muon 优化器，支持 momentum 存 CPU 以节省 16GB 显存。"""

    def __init__(self, params, lr=1e-4, momentum=0.95, weight_decay=0.0, momentum_on_cpu=True):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay))
        self.momentum_on_cpu = momentum_on_cpu

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            lr, mom, wd = group["lr"], group["momentum"], group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.float()
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p, dtype=torch.float32, device="cpu" if self.momentum_on_cpu else p.device)
                buf = state["momentum_buffer"]
                buf.mul_(mom).add_(g.cpu() if self.momentum_on_cpu else g)
                u = buf.to(p.device) if self.momentum_on_cpu else buf
                u = u.reshape(p.shape[0], -1)
                u = zeropower_via_newtonschulz5(u).reshape_as(p).to(p.dtype)
                if wd:
                    p.mul_(1 - lr * wd)
                p.add_(u, alpha=-lr)


def load_tokenizer(path, vocab_size):
    p = Path(path)
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(str(p), trust_remote_code=True)
    except Exception:
        pass
    from tokenizers import Tokenizer
    json_file = p if p.is_file() else p / "tokenizer.json"
    raw = Tokenizer.from_file(str(json_file))

    class _TokWrap:
        eos_id = 2

        def encode(self, text):
            return raw.encode(text).ids
    return _TokWrap()


def encode_sample(tok, item, seq_len):
    if "messages" in item:
        parts = []
        for m in item["messages"]:
            role = m.get("role", "user")
            prefix = "<|im_start|>" + role + "\n"
            suffix = "<|im_end|>\n"
            parts.append((prefix, suffix, m.get("content", "")))
        ids = []
        for pre, suf, content in parts:
            ids.extend(tok.encode(pre + content + suf))
    else:
        ids = tok.encode(item.get("text", ""))
    ids = ids[: seq_len + 1]
    if len(ids) < 2:
        ids = [1, 2]
    return ids


class SimpleDataset(torch.utils.data.Dataset):
    def __init__(self, path, tok, seq_len):
        self.items = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    self.items.append(json.loads(line))
        self.tok = tok
        self.seq_len = seq_len

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        it = self.items[idx]
        ids = encode_sample(self.tok, it, self.seq_len)
        x = torch.tensor(ids[:-1], dtype=torch.long)
        out = {"input_ids": x}
        if it.get("image"):
            from PIL import Image
            import numpy as np
            img = Image.open(it["image"]).convert("RGB").resize((224, 224))
            arr = torch.tensor(np.asarray(img), dtype=torch.float32).permute(2, 0, 1) / 255.0
            out["pixel_values"] = (arr - 0.5) / 0.5
        if it.get("mel"):
            import numpy as np
            mel = torch.tensor(np.load(it["mel"]), dtype=torch.float32)
            out["audio_mel"] = mel
        return out


def collate(batch):
    maxlen = max(b["input_ids"].numel() for b in batch)
    ids, masks = [], []
    for b in batch:
        n = b["input_ids"].numel()
        pad = maxlen - n
        ids.append(F.pad(b["input_ids"], (0, pad), value=0))
        masks.append(F.pad(torch.ones(n, dtype=torch.long), (0, pad), value=0))
    out = {
        "input_ids": torch.stack(ids),
        "attention_mask": torch.stack(masks),
    }
    if all("pixel_values" in b for b in batch):
        out["pixel_values"] = torch.stack([b["pixel_values"] for b in batch])
    if all("audio_mel" in b for b in batch):
        out["audio_mel"] = torch.stack([b["audio_mel"] for b in batch])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--graph", default=str(Path(__file__).resolve().parent / "model_graph.json"))
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", default="", help="留空时按词表自动选：64k→tokenizer_v5_64k，小词表→minimind model 目录")
    ap.add_argument("--from_weight", default="", help="初始权重 .pth（由 migrate_weights.py 或上次训练产出）")
    ap.add_argument("--out_dir", default="./out_custom")
    ap.add_argument("--batch_size", type=int, default=1)
    ap.add_argument("--accum_steps", type=int, default=8)
    ap.add_argument("--seq_len", type=int, default=1024)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max_steps", type=int, default=0, help=">0 时限制优化器步数，便于冒烟测试")
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--warmup_steps", type=int, default=100)
    ap.add_argument("--optimizer", choices=["muon", "adamw"], default="muon")
    ap.add_argument("--muon_cpu", action="store_true", default=True, help="Muon 动量放 CPU 内存（默认开启）")
    ap.add_argument("--no_muon_cpu", dest="muon_cpu", action="store_false")
    ap.add_argument("--save_interval", type=int, default=500)
    ap.add_argument("--log_interval", type=int, default=10)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    graph = json.loads(Path(args.graph).read_text(encoding="utf-8"))
    vocab = graph.get("globals", {}).get("vocab_size", 64000)
    tok_path = args.tokenizer or os.environ.get("TOKENIZER_PATH", "")
    if not tok_path:
        for cand in (str(Path.cwd() / "tokenizer"), str(Path.cwd() / "model")):
            if Path(cand).is_dir() and (Path(cand) / "tokenizer.json").is_file():
                tok_path = cand
                break
    if not tok_path:
        raise SystemExit("请通过 --tokenizer 指定 tokenizer 目录或 tokenizer.json 文件路径（或设置环境变量 TOKENIZER_PATH）")
    tok = load_tokenizer(tok_path, vocab)
    model = build_model_from_config(graph, dtype=torch.bfloat16 if device == "cuda" else torch.float32)
    if args.from_weight:
        sd = load_checkpoint_mmap(args.from_weight)
        missing, unexpected = model.load_minimind_state_dict(sd, strict=False)
        print(f"加载初始权重: 匹配参数完成，missing={len(missing)} unexpected={len(unexpected)}")
        del sd

    muon_params, adamw_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and "embed_tokens" not in name and "lm_head" not in name and "projector" not in name:
            muon_params.append(p)
        else:
            adamw_params.append(p)
    opt_muon = Muon(muon_params, lr=args.lr, momentum_on_cpu=args.muon_cpu) if muon_params and args.optimizer == "muon" else None
    opt_adamw = torch.optim.AdamW(adamw_params, lr=args.lr * 0.2 if opt_muon else args.lr, betas=(0.9, 0.95), weight_decay=0.01) if adamw_params else None
    for opt in (opt_muon, opt_adamw):
        if opt is not None:
            for g in opt.param_groups:
                g["_base_lr"] = g["lr"]

    ds = SimpleDataset(args.data, tok, args.seq_len)
    dl = torch.utils.data.DataLoader(ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=0)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "model_graph.json").write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")

    model.to(device)
    model.train()
    step, micro = 0, 0
    t0 = time.time()
    total_updates = args.max_steps or (len(dl) // args.accum_steps * args.epochs + 1)

    def lr_scale(s):
        if s < args.warmup_steps and args.warmup_steps > 0:
            return max(1e-2, (s + 1) / args.warmup_steps)
        prog = min(1.0, max(0.0, (s - args.warmup_steps) / max(1, total_updates - args.warmup_steps)))
        return 0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * prog))

    print(f"开始训练: device={device}, samples={len(ds)}, muon_params={len(muon_params)}, adamw_params={len(adamw_params)}")
    done = False
    for ep in range(args.epochs):
        if done:
            break
        for batch in dl:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            # labels 长度与 input_ids 对齐
            labels = batch["input_ids"].clone()
            labels[batch["attention_mask"] == 0] = -100
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=(device == "cuda")):
                out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
                            pixel_values=batch.get("pixel_values"), audio_mel=batch.get("audio_mel"), labels=labels)
                loss = out["loss"] / args.accum_steps
            if loss is None or not torch.isfinite(loss):
                print(f"[警告] step={step} micro={micro} 非有限 loss，跳过该 micro batch")
                model.zero_grad(set_to_none=True)
                micro = 0
                continue
            loss.backward()
            micro += 1
            if micro % args.log_interval == 0:
                print(f"ep={ep} update~{step} micro={micro} loss={out['loss'].detach().item():.4f} "
                      f"mem={torch.cuda.max_memory_allocated()/1024**3 if device=='cuda' else 0:.2f}GB elapsed={time.time()-t0:.0f}s", flush=True)
            if micro % args.accum_steps == 0:
                lr_k = lr_scale(step)
                for opt in (opt_muon, opt_adamw):
                    if opt is not None:
                        for g in opt.param_groups:
                            g["lr"] = g["_base_lr"] * lr_k
                        torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], args.grad_clip)
                        opt.step()
                        opt.zero_grad(set_to_none=True)
                step += 1
                if step % args.save_interval == 0:
                    save_canonical_weights(model, out_dir / f"step_{step}.pth")
                    print(f"已保存 checkpoint: {out_dir / f'step_{step}.pth'}", flush=True)
                if args.max_steps and step >= args.max_steps:
                    done = True
                    break
    save_canonical_weights(model, out_dir / "final.pth")
    print(f"训练结束，最终权重: {out_dir / 'final.pth'}")


if __name__ == "__main__":
    main()
'''


README_TEMPLATE = """# {name} — 导出自定义模型工程

本文件夹由 **Matrix Studio（大模型矩阵可视化工坊）** 导出，自包含、仅依赖 `torch`（训练与 tokenizer 额外使用 `numpy` / `PIL` / `tokenizers` 或 `transformers`）。

## 文件说明
- `model_custom.py`：模型完整定义与图执行引擎。读取 `model_graph.json` 或内置默认配置构建。
- `model_graph.json`：可视化设计的完整图结构（节点、连接、参数、全局配置）。导出的自定义 `.pth` 旁也会生成同名 `.graph.json` 拓扑副本，便于在工坊里一键完整还原自定义跳连与并联结构。
- `migrate_weights.py`：从预训练权重 (`.pth` / `.safetensors` / HF 模型目录) 继承匹配参数到新模型初始权重。
- `train_custom.py`：SFT 训练脚本（支持 Muon 动量存 CPU、bf16、梯度累积、可选图像/Mel 字段）。

## 1. 继承现有预训练权重（推荐起点）
```bash
python migrate_weights.py --source "/path/to/base_model.pth" --out "./init_custom.pth" --mode origin --dtype fp16
# 或使用 HuggingFace 模型目录（含分片 .safetensors）：
python migrate_weights.py --source "/path/to/hf_model_dir" --out "./init_custom.safetensors" --mode position
```
- `--mode origin`：按 `origin_layer_id` 继承层权重。在工坊里上下拖动重排了层顺序时，每一层会带走它原本训练好的权重。
- `--mode position`：按新模型执行位置依次继承 `model.layers.0..N`。
- 输入 `.pth` 只以 `mmap` 只读方式打开，绝不修改或覆盖。

## 2. 快速加载并跑一次前向
```python
import torch
from model_custom import build_model_from_config, load_checkpoint_mmap
from pathlib import Path
import json

graph = json.loads(Path("model_graph.json").read_text(encoding="utf-8"))
model = build_model_from_config(graph, dtype=torch.bfloat16)
state = load_checkpoint_mmap("init_custom.pth")
model.load_minimind_state_dict(state)
model.to("cuda").eval()
ids = torch.randint(0, {vocab}, (1, 32), device="cuda")
with torch.no_grad():
    out = model(input_ids=ids, labels=ids)
print("logits:", out["logits"].shape, "loss:", out["loss"].item())
```

## 3. 训练（16GB 显存建议）
```bash
python train_custom.py --data your_sft.jsonl --tokenizer /path/to/tokenizer --from_weight ./init_custom.pth
  --optimizer muon --muon_cpu --batch_size 1 --accum_steps 8 --seq_len 512 --max_steps 20
```
> 提示：`train_custom.py` 请通过 `--tokenizer` 指定与你模型 `vocab_size` 匹配的 tokenizer 目录（含 `tokenizer.json`/`tokenizer_config.json`）或 `tokenizer.json` 文件路径。
> 注意：正式长训前请先用小 `--max_steps` 冒烟，并用你自己的数据门禁与评测流程验证效果。
"""


def export_project(graph: dict, target_dir) -> dict:
    out = Path(target_dir)
    out.mkdir(parents=True, exist_ok=True)
    model_py = generate_model_py(graph)
    (out / "model_custom.py").write_text(model_py, encoding="utf-8")
    (out / "model_graph.json").write_text(json.dumps(graph, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "migrate_weights.py").write_text(MIGRATE_PY_TEMPLATE, encoding="utf-8")
    (out / "train_custom.py").write_text(TRAIN_PY_TEMPLATE, encoding="utf-8")
    vocab = graph.get("globals", {}).get("vocab_size", 64000)
    (out / "README_使用说明.md").write_text(README_TEMPLATE.format(name=graph.get("name", "自定义模型"), vocab=vocab), encoding="utf-8")
    # 同时给出 MiniMind 风格参数摘要，方便对照
    g = graph.get("globals", {})
    args_summary = {
        "hidden_size": g.get("hidden_size"),
        "vocab_size": g.get("vocab_size"),
        "num_attention_heads": g.get("num_attention_heads"),
        "num_key_value_heads": g.get("num_key_value_heads"),
        "head_dim": g.get("head_dim"),
        "note": "自定义图模型请使用 model_custom.py + model_graph.json 加载；此文件仅为关键超参速查。",
    }
    (out / "model_args_summary.json").write_text(json.dumps(args_summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "dir": str(out.resolve()),
        "files": sorted(p.name for p in out.iterdir() if p.is_file()),
        "model_py": model_py,
    }
