# minimind-v 视觉编码器侧 LoRA/Adapter 落地报告

## 执行摘要
在 minimind-v 现有“SigLIP2 视觉编码器+MLP 投影”架构上，为视觉编码器注入 LoRA/Adapter，实现低成本视觉侧适配；同步修复仓库默认过滤 `vision_encoder.*` 的保存逻辑，保证 LoRA 权重可保存/加载可复现；用 val LM loss、VQAv2 Accuracy、训练参数量/显存/吞吐等形成可写简历的量化闭环。citeturn7view0turn8view1turn9view1turn5search1

## 基线理解与目标定义

minimind-v 采用 `<image>` 占位符输入，并在内部用 64 个 `<|image_pad|>` token 作为图像占位；SigLIP2 输出的 256 个 patch 特征经 reshape+MLP 压缩为 64 个视觉 token，再用 2 层 MLP Projection 对齐到语言模型空间。citeturn7view0turn2view7  
项目 README 明确说明训练分两阶段（pretrain 与 SFT），并指出两阶段均冻结 Visual Encoder，仅训练 Projection 与 LLM（SFT 阶段还会混入 t2t 数据缓解遗忘）。citeturn7view3turn10view5  
代码层面，`model/model_vlm.py` 在 `get_vision_model()` 中加载 `Siglip2VisionModel` 后对其全部参数设置 `requires_grad=False`（默认冻结视觉编码器）。citeturn2view6  
训练脚本的 loss 采用 `res.loss + res.aux_loss`，并在保存权重时过滤掉 `vision_encoder.*` 前缀参数。citeturn7view7turn9view1turn8view1

**方案 B 目标**  
在“默认冻结 SigLIP2 视觉编码器参数”的前提下，为视觉编码器注入 LoRA/Adapter，让模型能以很少可训练参数实现视觉侧适配（例如 domain gap、指令分布差异），并确保：  
- LoRA/Adapter 参数在训练时能被正确 `requires_grad=True`；citeturn8view1  
- checkpoint 保存/加载不会把 LoRA/Adapter 参数随 `vision_encoder.*` 一起过滤掉；citeturn8view1turn9view1  
- 形成可复现评测闭环（推荐 VQAv2 accuracy + val LM loss + 资源指标）。citeturn5search1turn9view0

**为何 LoRA**  
LoRA 的核心是冻结预训练权重、在层内注入低秩可训练矩阵以降低可训练参数与显存成本，并在质量上可接近/优于全量微调。citeturn4search0  
此外，minimind-v 的投影模块选择与 LLaVA-1.5 类似的 MLP projection 思路，LLaVA-1.5 结果也强调“简单 connector + VQA 数据 + 格式化”可得到强基线，因此用 VQAv2 做评测很契合主流路线。citeturn7view0turn4search2

**未指定项（按你的要求原样标注）**  
开发环境（OS、Python 版本）、可用 GPU 预算、是否需要提供演示界面（web/streamlit）均为“未指定”。  

> 参考：README 给出作者测试环境示例（含 Ubuntu、Python、CUDA、3090 等），可作为你估算资源的参照，但不代表你的环境已指定。citeturn6view0

## 方案B实施计划与时间表

### 工期、难度与资源概览（对外可复现的最小配置）
| 项目 | 建议值（MVP 可跑通） | 更稳妥配置（更少踩坑/更快收敛） | 难度 | 工时估算 |
|---|---|---|---|---|
| LoRA 注入与跑通训练（小步数） | 1×24GB（RTX 3090/4090 级） | 2×24GB（DDP） | 中 | 1–2 天 |
| 修复保存/加载（保留 LoRA）+ 完整 SFT | 1×24GB + 梯度累积 | 2–8×24GB（更快） | 中 | 3–5 天 |
| VQAv2 评测接入与结果产出 | 1×16–24GB（推理为主） | 1×24GB+（更快生成） | 中 | 6–10 天 |

minimind-v 本身宣称“单卡 3090 可在 1 epoch 做演示性训练”，且脚本支持 DDP、bfloat16、torch.compile 等。citeturn6view0turn10view5  

### MVP 时间表（你要求的 1–2 / 3–5 / 6–10 天粒度）

| 时间段 | 交付物 | 关键动作 | GPU/显存建议 | 难度 |
|---|---|---|---|---|
| 1–2 天 | LoRA 注入可训练、loss 正常下降、可保存最小权重 | 新增 `vision_peft` 参数；完成 LoRA 注入函数；修正 `requires_grad` 策略；在 SFT 上跑 200–1000 steps 烟雾测试 | 1×24GB；batch=1–2 + accumulation | 中 |
| 3–5 天 | Save/Load 闭环、与 baseline 对照的 SFT 结果（val loss/资源指标） | 修复 `vision_encoder.*` 过滤导致的 LoRA 丢失；补充 eval/infer 加载逻辑；跑 baseline vs LoRA 的同预算对照（相同步数/epoch） | 1×24GB（更稳）；或 DDP | 中 |
| 6–10 天 | VQAv2 Accuracy 报告 + 消融（r/alpha） | 接入 VQAv2 数据下载/转换/推理；用官方评测规则计算 accuracy；做 r=4/8/16 等小消融；输出参数量/吞吐/显存对比表 | 推理：1×16–24GB；可分批生成 | 中 |

### 训练与评测流程图（含保存/加载关键点）

```mermaid
flowchart TB
  A[下载依赖: siglip2-base-p16-ve + parquet数据] --> B[构建MiniMindVLM]
  B --> C[注入Vision LoRA/Adapter]
  C --> D[设置requires_grad策略<br/>open: vision_proj + (vision_lora) + (LLM可选)]
  D --> E[SFT训练: loss=res.loss + res.aux_loss]
  E --> F[保存ckpt: 过滤vision_encoder.*<br/>但必须保留lora/adapter键]
  F --> G[加载ckpt: 先注入LoRA再load_state_dict]
  G --> H[评测1: val LM loss / Δloss]
  G --> I[评测2: VQAv2 推理生成]
  I --> J[官方VQA评测: 10 choose 9 平均准确率]
```

训练阶段 loss 计算与保存位置可直接对应到 `train_sft_vlm.py` 与 `trainer_utils.py` 中的实现。citeturn9view0turn8view1turn5search1  

## 数据集与预处理要点

### 训练主数据（推荐）：minimind-v_dataset（Parquet，一体化 image_bytes）
README 推荐直接下载 `pretrain_i2t.parquet` 与 `sft_i2t.parquet` 放到 `./dataset` 下，并指出自 2025-12-27 起统一使用 Parquet（无需解压、加载更快）。citeturn10view1  
数据集页标注许可证为 Apache-2.0，文件大小：`pretrain_i2t.parquet` 约 2.14GB，`sft_i2t.parquet` 约 1.18GB，总约 3.33GB。citeturn3view0turn3view1  
数据卡说明 SFT 共约 58 万条，其中约 23.6 万条为 i2t、约 34.6 万条为 t2t。citeturn3view3turn10view5  

仓库数据读取逻辑在 `dataset/lm_dataset.py`：从 Parquet 读取 `image_bytes`（可为单张或多张列表），并把 `image_special_token` 重复 `image_token_len` 次拼进 prompt（默认 64）。citeturn2view8turn2view9turn2view7  

**是否需要额外数据清洗/标注：否。**  
（只需按 README 下载 Parquet；不需要人工造数据或标注。）citeturn10view1turn3view3

### 标准评测数据（推荐）：VQAv2（用于量化多模态理解）
VQAv2 官方提供下载与评测说明：训练/验证问题数分别为 443,757 与 214,354；评测采用与人类一致的“10 choose 9”平均机制。citeturn5search4turn5search1  
VQAv2 条款页说明：标注属于 VQA Consortium，许可为 CC BY 4.0。citeturn5search2  
若你采用 Hugging Face 的 `HuggingFaceM4/VQAv2` 数据集页，也能直接核对上述统计（含 train/val/images 数量）。citeturn5search0  
VQAv2 release 说明中也明确其 COCO 图像数量与问题/答案数量。citeturn5search21  

**是否需要额外数据清洗/标注：否（但需要脚本化格式转换）。**  
你需要做的是自动化下载 & 转换成 minimind-v 所需格式（`conversations` + `image_bytes`），并按官方评测脚本要求做答案规范化（大小写、标点等）。citeturn5search1turn2view9turn3view3  

### 数据集信息表（满足你要求的字段）

| 用途 | 数据集 | 获取/下载方式（示例） | 规模 | 许可 | 预处理要点 |
|---|---|---|---|---|---|
| 训练（主） | minimind-v_dataset: pretrain_i2t/sft_i2t | README 给出 `wget hf-mirror ...parquet` 示例（放到 `./dataset`）citeturn10view1 | 预训练约 113 万图文描述对；SFT 约 58 万条citeturn7view3turn10view5 | Apache-2.0citeturn3view0 | 无需解压；直接读 Parquet 的 `image_bytes`；token 占位符重复 64 次citeturn2view8turn7view0 |
| 评测（主推） | VQAv2 | 官方下载页/评测页；或 HF `HuggingFaceM4/VQAv2`citeturn5search4turn5search0 | train Q:443,757；val Q:214,354；10 answers/questionciteturn5search0turn5search21 | 标注 CC BY 4.0citeturn5search2 | 需脚本化转为对话格式；评测按官方 10 choose 9 机制citeturn5search1turn2view9 |

## 评估方案与实验设计（推荐闭环）

### 为什么推荐“VQAv2 Accuracy + val LM loss + 资源指标”
- **VQAv2 Accuracy**：是视觉问答的公认标准指标，且官方给出一致的评测规则（10 choose 9 平均），可重复、可信。citeturn5search1turn5search21  
- **val LM loss**：与你的训练目标 `res.loss + res.aux_loss` 完全一致，能快速比较 LoRA vs baseline 的收敛趋势与稳定性。citeturn9view0turn7view6  
- **资源指标（trainable params / 显存 / 吞吐）**：LoRA 的价值之一是减少可训练参数与硬件成本；LoRA 论文也强调可减少可训练参数与 GPU 需求。citeturn4search0turn8view1  

### 对照基线与实验矩阵（最少也要跑出来的 3 组）
1) **Baseline（原仓库）**：vision_encoder 完全冻结（默认），按 SFT 脚本训练。citeturn2view6turn9view2  
2) **B-LoRA（推荐主结果）**：vision_encoder 内注入 LoRA；训练 `vision_proj + vision_lora`，LLM 是否解冻做两阶段（先冻结快收敛、再小步解冻）。citeturn8view1turn4search0  
3) **B-Adapter（备选）**：若 LoRA 注入模块名匹配困难，可退而求其次实现 bottleneck Adapter（同样属于 PEFT，并可保留推理延迟可控）。

### MVP 实验步骤清单（可直接照做）
1. **跑通 baseline 训练 200–1000 steps**：确认 loss 正常下降；记录 `Trainable Params` 日志（trainer_utils 会打印）。citeturn8view1turn9view0  
2. **实现 LoRA 注入并打印“实际可训练参数”**：确保 LoRA 参数 `requires_grad=True`，且 optimizer 只更新这些参数（建议）。citeturn8view1turn4search0  
3. **保存/加载一致性测试（必须做）**：训练 50 steps 保存；新进程加载后对同一 batch 前向 loss 应近似一致（浮点误差允许）。当前仓库会过滤 `vision_encoder.*`，不修会直接丢 LoRA。citeturn9view1turn8view1  
4. **完整 SFT 对照**：相同步数/epoch、相同 seed（脚本默认设置 seed），对比 baseline vs LoRA 的 val loss 与训练速度。citeturn9view3turn9view0  
5. **接入 VQAv2 推理与评测**：  
   - 生成短答案（推荐 greedy/温度低）；  
   - 用官方评测规则计算 accuracy。citeturn5search1turn5search4  
6. **消融（至少 1 个维度）**：LoRA rank `r=4/8/16`；汇报“Accuracy vs trainable params vs 显存/吞吐”。  

### 关键超参（建议默认值与搜索范围）
SFT 脚本默认：batch_size=4、learning_rate=5e-6、max_seq_len=768、dtype=bfloat16、save_interval=1000。citeturn9view2turn9view3  

LoRA 超参（建议先固定再小范围搜索）：  
- `r`: 8（可试 4/8/16）  
- `alpha`: 32（可试 16/32）  
- `dropout`: 0.05（可试 0/0.05）  
- target modules：优先 attention 线性层（q/k/v/o），若模块名不匹配则扩大到所有 Linear 或仅最后几层。  

> 说明：LoRA 的一般原理来自论文；具体 r/alpha/dropout 属工程经验值，建议以“能稳定复现 + 有消融”为原则。citeturn4search0  

### 量化指标（建议你最后在报告/简历里至少给出这些）
- **VQAv2 Accuracy**（overall；可选 yes/no、number、other breakdown）citeturn5search1turn5search21  
- **val LM loss**（同训练目标）citeturn9view0turn7view6  
- **Trainable Params（M）**（trainer_utils 会打印）citeturn8view1  
- **峰值显存**（`torch.cuda.max_memory_allocated()`）  
- **吞吐**（tokens/s 或 step time；建议在相同 batch、dtype、compile 开关下对比）citeturn10view5  

## 代码改动清单、关键伪代码与可复现命令

### 代码改动清单（按文件/函数定位）
| 文件 | 改动点 | 目的 | 与现有代码的关键关系 |
|---|---|---|---|
| `model/model_vlm.py` | 可选：为 `MiniMindVLM` 增加 `apply_vision_peft()` 方法或预留钩子 | 更靠近模型侧封装 | 视觉编码器在 `get_vision_model()` 默认冻结参数citeturn2view6 |
| `trainer/trainer_utils.py` | 修改 `init_vlm_model()` 的冻结策略：允许 vision LoRA 参数被解冻；新增 `vision_peft` 配置传入 | 保证 LoRA 训练生效 | 现逻辑会把除 `vision_proj` 外全部冻结，且 `freeze_llm==0` 也会跳过 `vision_encoder`citeturn8view1 |
| `trainer/trainer_utils.py` | 修改 `vlm_checkpoint()`：不要把 LoRA 随 `vision_encoder.*` 一起过滤 | 保证 checkpoint 含 LoRA | 当前明确 `clean_state_dict = {k: v ... if not k.startswith('vision_encoder.')}`citeturn8view1 |
| `trainer/train_sft_vlm.py` | 新增 CLI：`--vision_peft {none,lora,adapter}`、`--vision_lora_r/alpha/dropout/target`；保存逻辑保留 LoRA 键 | 可复现训练入口 + 正确保存 | 当前脚本保存同样过滤 `vision_encoder.*`citeturn9view1turn9view2 |
| `trainer/train_pretrain_vlm.py` |（可选）同 SFT 增加 LoRA 支持与保存修复，便于统一实验 | 统一流程 | pretrain 同样过滤 `vision_encoder.*` 并用 `vlm_checkpoint`citeturn7view7turn7view9 |
| `eval_vlm.py` | 增加 `--vision_peft` 并在 load 前注入 LoRA；或单独加载 LoRA 文件 | 推理可复现 | 当前 eval 仅 `strict=False` load，并只过滤 `mask` 相关 keyciteturn0search1 |
| 新增 `trainer/vision_peft.py`（建议） | 实现 LoRA/Adapter 注入、保存/加载辅助函数 | 降低散落改动、便于测试 | 与 checkpoint 逻辑强耦合（必须有单元测试式 smoke check） |

### 关键伪代码要点（无需完整实现，但要“能照着写”）

#### LoRA 注入（两种实现路径：推荐先用轻量自实现，或用 PEFT 库）

**路径 A：轻量自实现（更可控、少依赖）**
```python
# trainer/vision_peft.py
class LoRALinear(nn.Module):
    def __init__(self, base_linear, r=8, alpha=32, dropout=0.0):
        super().__init__()
        self.base = base_linear
        self.r = r
        self.scaling = alpha / r
        self.dropout = nn.Dropout(dropout)
        # 低秩矩阵
        self.lora_A = nn.Linear(base_linear.in_features, r, bias=False)
        self.lora_B = nn.Linear(r, base_linear.out_features, bias=False)
        # 初始化：B 初始为 0 更稳（常见做法）
        nn.init.zeros_(self.lora_B.weight)

        # 冻结 base
        for p in self.base.parameters():
            p.requires_grad = False

    def forward(self, x):
        return self.base(x) + self.lora_B(self.lora_A(self.dropout(x))) * self.scaling

def inject_lora(module, name_filter=("q_proj","k_proj","v_proj","out_proj"), **cfg):
    for name, child in module.named_children():
        if isinstance(child, nn.Linear) and any(k in name for k in name_filter):
            setattr(module, name, LoRALinear(child, **cfg))
        else:
            inject_lora(child, name_filter=name_filter, **cfg)
```

**路径 B：使用 LoRA/PEFT 生态（实现更短，但需注意版本兼容）**  
思路是对 `Siglip2VisionModel` 指定 target modules 注入 LoRA；但你仍然要修复“冻结策略”和“保存过滤”。LoRA 原理与收益依据来自论文。citeturn4search0turn2view6turn8view1  

#### 训练时 requires_grad 策略修复（最关键：不要把 LoRA 也冻住）
当前 `init_vlm_model()` 先“全部冻结，只打开 vision_proj”，随后在 `freeze_llm==0` 时又“只解冻非 vision_encoder 参数”，因此 **vision_encoder 下的 LoRA 参数会被误冻**。citeturn8view1  

你需要把逻辑改成“显式解冻 LoRA”：
```python
# trainer/trainer_utils.py::init_vlm_model (伪代码)
# 0) build model, load weights
# 1) inject LoRA if enabled (IMPORTANT: before setting grad flags or after but re-enable)
if args.vision_peft == "lora":
    inject_lora(model.vision_encoder, r=args.vision_lora_r, alpha=args.vision_lora_alpha, dropout=args.vision_lora_dropout)

# 2) 全部冻结
for _, p in model.named_parameters():
    p.requires_grad = False

# 3) 永远打开投影
for n, p in model.named_parameters():
    if n.startswith("vision_proj."):
        p.requires_grad = True

# 4) 打开 vision LoRA / adapter
for n, p in model.named_parameters():
    if n.startswith("vision_encoder.") and ("lora_" in n or ".adapter." in n):
        p.requires_grad = True

# 5) 冻结策略沿用原有（LLM部分）
if freeze_llm == 0:
    # 解冻非vision_encoder（LLM全开）
elif freeze_llm == 1:
    # 仅解冻 layers.0
elif freeze_llm == 2:
    pass
```

#### Checkpoint 保存：修复“过滤 vision_encoder.*”导致 LoRA 丢失（必须详细说明）

**现状（为什么会丢）**  
- `trainer/train_sft_vlm.py` 保存时构造 `clean_state_dict`，明确过滤 `not key.startswith('vision_encoder.')`，因此 vision_encoder 下的任何参数（包括你新增的 LoRA）都会被丢弃。citeturn9view1  
- `trainer/train_pretrain_vlm.py` 同样过滤 `vision_encoder.*`。citeturn7view7  
- `trainer/trainer_utils.py::vlm_checkpoint()` 也做同样过滤。citeturn8view1  

**修复方式（推荐：白名单保留 lora/adapter 键）**
```python
def keep_key(k: str) -> bool:
    if not k.startswith("vision_encoder."):
        return True
    # vision_encoder.* 内只保留轻量PEFT参数
    return ("lora_" in k) or (".adapter." in k)

clean_state_dict = {k: v for k, v in state_dict.items() if keep_key(k)}
```

**加载注意点（否则“保存了也用不上”）**  
如果你把 LoRA 权重存在 `.pth` 里，但推理/评测时没有先注入 LoRA 模块，`load_state_dict(strict=False)` 会把这些 key 当成“unexpected keys”直接丢掉（不会生效）。因此你必须：
1) 构建模型  
2) 注入 LoRA  
3) 再 load `.pth`  

这也要求你同步修改 `eval_vlm.py` 的加载路径（当前 eval 仅 load 并过滤 `mask`，并不会注入 LoRA）。citeturn0search1  

**可选更稳方案：分离保存（推荐用于工程交付）**  
- “主权重”仍按原方式保存（不含 vision_encoder base）  
- 额外保存 `vision_lora.pth`（只含 LoRA key）  
这样加载时更清晰：先 load 主权重，再 load lora 文件（且便于发布 LoRA 小文件）。

### 可复现命令（说明运行目录假设）

**运行目录假设**：以下命令假设你在“仓库根目录”执行（例如 `minimind-v/`）。  
（README 中的默认数据路径/输出路径常以相对目录写法给出，你最好显式传 `--data_path/--save_dir` 以减少误差来源。）citeturn10view1turn9view2  

#### 环境与数据准备（按 README 提示）
```bash
# 1) 克隆
git clone --depth 1 https://github.com/jingyaogong/minimind-v
cd minimind-v

# 2) 下载视觉编码器权重到 ./model（README 示例）
git clone https://huggingface.co/jingyaogong/siglip2-base-p16-ve ./model/siglip2-base-p16-ve

# 3) 下载 Parquet 数据到 ./dataset（README 示例，hf-mirror）
mkdir -p ./dataset
wget -O ./dataset/pretrain_i2t.parquet https://hf-mirror.com/datasets/jingyaogong/minimind-v_dataset/resolve/main/pretrain_i2t.parquet
wget -O ./dataset/sft_i2t.parquet https://hf-mirror.com/datasets/jingyaogong/minimind-v_dataset/resolve/main/sft_i2t.parquet
```
上述下载方式与 Parquet 说明来自 README。citeturn10view1turn10view5  

#### Baseline：原始 SFT（不启用 LoRA）
```bash
python trainer/train_sft_vlm.py \
  --data_path ./dataset/sft_i2t.parquet \
  --save_dir ./out \
  --save_weight sft_baseline \
  --epochs 1 --batch_size 4 \
  --learning_rate 5e-6 --max_seq_len 768 \
  --dtype bfloat16 --freeze_llm 0
```
脚本默认超参与参数定义可在 `train_sft_vlm.py` 中核对。citeturn9view2turn9view3  

#### LoRA：视觉编码器侧 LoRA（你新增参数后的示例）
**阶段1（推荐先冻结 LLM：只训 vision_proj + vision_lora，便于稳定与验证保存/加载）**
```bash
python trainer/train_sft_vlm.py \
  --data_path ./dataset/sft_i2t.parquet \
  --save_dir ./out \
  --save_weight sft_vision_lora_stage1 \
  --epochs 1 --batch_size 4 \
  --learning_rate 5e-6 --max_seq_len 768 \
  --dtype bfloat16 --freeze_llm 2 \
  --vision_peft lora \
  --vision_lora_r 8 --vision_lora_alpha 32 --vision_lora_dropout 0.05 \
  --vision_lora_targets "q_proj,k_proj,v_proj,out_proj"
```

**阶段2（可选：解冻 LLM 做短程联合微调）**
```bash
python trainer/train_sft_vlm.py \
  --data_path ./dataset/sft_i2t.parquet \
  --save_dir ./out \
  --save_weight sft_vision_lora_stage2 \
  --from_weight sft_vision_lora_stage1 \
  --epochs 1 --batch_size 4 \
  --learning_rate 5e-6 --max_seq_len 768 \
  --dtype bfloat16 --freeze_llm 0 \
  --vision_peft lora \
  --vision_lora_r 8 --vision_lora_alpha 32 --vision_lora_dropout 0.05
```

#### VQAv2 评测（推荐流程：推理生成 JSON → 官方评测）
```bash
# 1) 生成 VQAv2 val 预测（你需要实现 eval/eval_vqav2.py）
python eval/eval_vqav2.py \
  --ckpt ./out/sft_vision_lora_stage2_768.pth \
  --vision_peft lora --vision_lora_r 8 --vision_lora_alpha 32 \
  --vqa_split val \
  --out_json ./eval_preds/vqav2_val_preds.json \
  --max_new_tokens 10 --do_sample 0

# 2) 调用官方 VQA 评测（你需要下载 VQAv2 annotations 并使用官方工具）
python third_party/VQA/PythonEvaluationTools/vqaEvaluation/vqaEvalDemo.py \
  --pred ./eval_preds/vqav2_val_preds.json \
  --ann /path/to/vqav2/annotations/v2_mscoco_val2014_annotations.json \
  --ques /path/to/vqav2/questions/v2_OpenEnded_mscoco_val2014_questions.json
```
VQAv2 评测需要遵循官方“10 choose 9”规则，并对答案做规范化处理。citeturn5search1turn5search4  

## 风险、替代方案与简历表述（含中英文亮点句）

### 主要风险与应对
**风险一：LoRA 训练根本没生效（requires_grad 被误冻）**  
- 触发原因：`init_vlm_model()` 先全局冻结，仅开 `vision_proj`，且 `freeze_llm==0` 又跳过所有 `vision_encoder` 参数；vision_encoder 下新增 LoRA 会一起被冻住。citeturn8view1  
- 应对：按本报告伪代码重构“先注入 LoRA，再统一设 grad flag”，并在启动时打印 trainable param 数与 trainable 名称前缀（至少验证 `vision_encoder.*lora*` 存在）。citeturn8view1turn4search0  

**风险二：训练有效但保存后 LoRA 丢了（最常见、最致命）**  
- 触发原因：SFT/Pretrain/Checkpoint 都过滤 `vision_encoder.*`，LoRA key 会被过滤掉。citeturn9view1turn7view7turn8view1  
- 应对：按“白名单保留 lora/adapter 键”修复三处保存点，并新增 save→load→同 batch loss 对齐的回归测试。

**风险三：推理/评测加载了权重但 LoRA 不起作用**  
- 触发原因：先 load 再注入 LoRA，或 eval 脚本根本不注入 LoRA（当前 `eval_vlm.py` 只做了普通 load）。citeturn0search1  
- 应对：统一“先注入再 load”；给 eval 加 `--vision_peft`；必要时采用“分离保存 LoRA 小文件”的方式降低歧义。

**风险四：LoRA target module 名称不匹配（注入不到层）**  
- 应对：  
  - 先打印 `model.vision_encoder.named_modules()` 查真实模块名；  
  - 若 SigLIP2 命名不含 `q_proj` 等，退而求其次：对所有 Linear 注入（但要控制参数量），或仅对最后 N 层注入；  
  - 备选：实现 Adapter（插在每层 MLP/attention 输出后），命名更可控。

**风险五：VQAv2 数据下载与评测链路复杂、耗时**  
- 应对：先用 `--limit 5k` 的 val 子集跑通“生成→评测”；完成闭环后再跑全量。VQAv2 官方提供下载与评测说明。citeturn5search4turn5search1  

### 如何在简历里表述（3–5条，中英文各一版）

**中文（建议你最终用“量化指标”替换花括号）**  
- 在 minimind-v 的 SigLIP2 视觉编码器侧实现 LoRA/Adapter 参数高效微调，实现视觉侧 domain adaptation，同时保持视觉 base 权重冻结。citeturn2view6turn4search0  
- 重构训练冻结策略：在原有 `freeze_llm` 策略上额外解冻 vision LoRA 参数，确保仅更新 `vision_proj + vision_lora`（或分阶段解冻 LLM），并输出 Trainable Params 报告。citeturn8view1  
- 修复 checkpoint 过滤 `vision_encoder.*` 导致 LoRA 权重丢失的问题：实现“白名单保留 LoRA/Adapter keys”的保存/加载闭环，并新增 save→load 一致性测试。citeturn9view1turn8view1  
- 在 VQAv2 val 上取得 {Acc}% Accuracy（baseline：{Acc0}%），并按官方 10 choose 9 规则评测；同时报告 val LM loss、峰值显存与吞吐对比。citeturn5search1turn9view0  

**English (3–5 bullets)**  
- Implemented **vision-side LoRA/Adapter tuning** on the SigLIP2 encoder in minimind-v to enable parameter-efficient visual domain adaptation while keeping base vision weights frozen. citeturn2view6turn4search0  
- Refactored training freeze policies to explicitly **unfreeze vision LoRA parameters** alongside `vision_proj`, supporting staged training with the existing `freeze_llm` strategy and reporting trainable parameter counts. citeturn8view1  
- Fixed checkpointing where `vision_encoder.*` was filtered out, by introducing a **LoRA/Adapter whitelist** in save/load paths and adding a save→load consistency smoke test. citeturn9view1turn8view1  
- Achieved {Acc}% **VQAv2** validation accuracy (baseline: {Acc0}%) under the official “10 choose 9” evaluation protocol, and reported val LM loss, peak memory, and throughput. citeturn5search1turn9view0  

### 可直接放在项目页/README 的一句话卖点（中英）
- 中文：在不解冻 SigLIP2 视觉 base 的情况下，通过视觉侧 LoRA 实现多模态对齐能力的低成本提升，并提供可复现 VQAv2 评测与完整保存/加载闭环。citeturn4search0turn5search1turn9view1  
- English: Parameter-efficient **vision-side LoRA** on SigLIP2 with reproducible VQAv2 evaluation and robust checkpointing (LoRA-safe save/load). citeturn4search0turn5search1turn9view1  

## 关键参考链接（原始 URL，便于你实现时逐条打开）

> 注：以下为原始 URL 列表（按你要求“文末列出关键参考链接”），放在代码块中以便复制；文中论据已在对应段落用引用标注。

```text
minimind-v（README / 训练脚本 / 关键代码）
https://github.com/jingyaogong/minimind-v
https://github.com/jingyaogong/minimind-v/blob/master/README.md
https://github.com/jingyaogong/minimind-v/blob/master/model/model_vlm.py
https://github.com/jingyaogong/minimind-v/blob/master/trainer/trainer_utils.py
https://github.com/jingyaogong/minimind-v/blob/master/trainer/train_sft_vlm.py
https://github.com/jingyaogong/minimind-v/blob/master/trainer/train_pretrain_vlm.py
https://github.com/jingyaogong/minimind-v/blob/master/eval_vlm.py

minimind-v_dataset（Hugging Face 数据集页）
https://huggingface.co/datasets/jingyaogong/minimind-v_dataset
https://huggingface.co/datasets/jingyaogong/minimind-v_dataset/tree/main

SigLIP2 / LoRA / LLaVA（arXiv 原始论文）
https://arxiv.org/abs/2502.14786
https://arxiv.org/abs/2106.09685
https://arxiv.org/abs/2310.03744

VQAv2（官方：下载/评测/条款）
https://visualqa.org/download.html
https://visualqa.org/evaluation.html
https://visualqa.org/terms.html
https://github.com/GT-Vision-Lab/VQA

VQAv2（HuggingFace 镜像页）
https://huggingface.co/datasets/HuggingFaceM4/VQAv2
```

在说明数据来源时，建议你在简历或项目页同时写明：minimind-v_dataset 的许可证为 Apache-2.0（数据集页标注），VQAv2 标注许可为 CC BY 4.0（官方 terms）。citeturn3view0turn5search2