# liruixiang_C2G 基线结构速查表（Phase 0 理解笔记）

> 提交人：李瑞翔（liruixiang）｜日期：2026-10-13｜状态：Phase 0 完成
> 用途：把 `train_gpt.py` 用大白话讲清楚，作为方案草案/设计的素材；也是你打开"训模型黑盒"的第一步。
> 配套代码位置：`parameter-golf-starter/parameter-golf-main/train_gpt.py`（已解压到工作区）

---

## 0. 一句话先懂这个脚本在干嘛
它干三件事，按顺序跑完就结束：
1. **搭模型 + 训练**：用官方 nanoGPT 改版，在 10 分钟/16MB 限制下训一个小语言模型。
2. **打分**：训完用 BPB（每字节比特数，越低越好）给模型打分。
3. **打包**：把模型压成 `final_model.int8.ptz`（<16MB），并验证"压完分数不变"，形成可直接提交的成果包。

> 你**不用从零写代码**，只改几个"旋钮"重新跑就行——这就是挑战的全部。

---

## 1. 文件夹结构地图（starter 真实结构）

```
parameter-golf-main/
├── train_gpt.py          ← 你要改的主脚本（1126 行，已含 Muon/int8/GQA）
├── train_gpt_mlx.py      ← 苹果芯片版（你用不上）
├── requirements.txt      ← 依赖清单（torch/sentencepiece/...）
├── README.md             ← 官方说明（必读）
├── data/                 ← 数据下载+分词器脚本
│   ├── cached_challenge_fineweb.py   ← 一键下载官方数据集/分词器（关键！）
│   ├── download_hf_docs_and_tokenize.py ← 自己重训分词器用
│   ├── tokenizer_specs.json           ← 分词器定义（⚠️ 只写了 sp1024）
│   └── README.md
└── records/track_10min_16mb/  ← 33 个真实提交范本（你的免费教材）
```

**⚠️ 重要更正（对照实施计划）**：计划里写的 `python train_gpt.py --config baselines/naive_9l512d.py` **不适用**——这个 starter **没有 `baselines/` 目录**。所有超参都通过**环境变量**传入（见第 4 节）。所以"跑 baseline"就是 `python train_gpt.py` 直接跑默认配置。

---

## 2. 代码 7 大块 · 大白话逐段讲解（附行号）

| 行号 | 块名 | 它在干嘛（大白话） |
|------|------|--------------------|
| 39–87 | `Hyperparameters` | **所有旋钮的仪表盘**。每个参数都能用环境变量覆盖，默认值 = 官方基线配置。改模型就改这里（或传环境变量）。 |
| 96–168 | `Muon` 优化器 | **"榜首同款教练"**。专门给"矩阵类"权重当教练，更新更高效。你不用动它，只需会用（默认已用）。 |
| 180–278 | 分词器无关的评估 | `eval_val()` 算 **BPB 分数**（把预测误差换算成"每字节比特数"）。这是你最终比的数字，越低越好。 |
| 310–422 | **int8 + zlib 量化** | 把模型权重从高精度"压成小体积"存盘，保证 <16MB；压完还能解压还原、分数不变。自动完成，你不用管。 |
| 429–494 | 数据加载 | `TokenStream` 把训练文章一条流顺序读进来（顺序固定，可复现）。 |
| 500–724 | `GPT` 模型本体 | 神经网络"身体"：注意力(`CausalSelfAttention`)+MLP(`MLP`)+残差块(`Block`)+外层(`GPT`)。含 GQA/RoPE/跳跃连接/QK-gain。 |
| 731–1126 | `main()` 总指挥 | 开显卡 → 建模型 → 训（受 600 秒墙钟限制）→ 验证 → **存 `final_model.int8.ptz` + 算分数 + roundtrip 校验**。 |

**你最该记住的两件事**：
- 改模型 = 改 `Hyperparameters` 里的默认值（或直接传环境变量）。
- 跑完**自动**产出 artifact + BPB，不用你自己打包。

---

## 3. 训练主循环在干什么（main 里 973–1056 行）

简单说就是"猜下一个字→看错了→教练调整→再猜"，循环到时间到（600 秒）或步数满：
- 每 `VAL_LOSS_EVERY`（默认 1000 步）测一次 BPB；
- 到点（`MAX_WALLCLOCK_SECONDS=600`）自动停，先存原始模型，再压成 int8 包，再解压测一遍分数确认没变差。
- 日志写进 `logs/<run_id>.txt`（你以后 `liruixiang_C2G_logs/` 要交的同款）。

---

## 4. 所有"旋钮"环境变量表（超参 + 优化器）

> 用法：`VOCAB_SIZE=8192 python train_gpt.py` 这样覆盖默认值。**只列你用得上的**，完整 40+ 个都在代码 39–87 行。

**模型形状（改这些 = 改结构）**
| 变量 | 默认 | 说明 | 你的 SP8192 要动？ |
|------|------|------|-------------------|
| `VOCAB_SIZE` | 1024 | 词表大小 | ✅ 改 8192 |
| `NUM_LAYERS` | 9 | 模型层数 | 不动 |
| `MODEL_DIM` | 512 | 每层宽度 | 不动 |
| `NUM_HEADS` / `NUM_KV_HEADS` | 8 / 4 | 注意力头数（GQA） | 不动 |
| `MLP_MULT` | 2 | MLP 倍率 | 不动 |
| `TIE_EMBEDDINGS` | 1 | 输入输出共享词表（省体积） | 不动 |
| `LOGIT_SOFTCAP` | 30 | 输出封顶防炸 | 不动 |

**训练长度（约束相关）**
| 变量 | 默认 | 说明 |
|------|------|------|
| `MAX_WALLCLOCK_SECONDS` | 600 | **10 分钟限制就在这**（你课程作业可设大点，同超参分数不变） |
| `ITERATIONS` | 20000 | 最多训练步数 |
| `SEED` | 1337 | 随机种子（对照实验换 42 / 2026） |

**路径（SP8192 必须改！）**
| 变量 | 默认 | 说明 |
|------|------|------|
| `DATA_PATH` | `./data/datasets/fineweb10B_sp1024` | 训练数据目录 |
| `TOKENIZER_PATH` | `./data/tokenizers/fineweb_1024_bpe.model` | 分词器文件 |

**优化器（默认已是最优，先别动）**
`MATRIX_LR`(0.04) 给矩阵用 Muon；`EMBED_LR`/`HEAD_LR`/`TIED_EMBED_LR`/`SCALAR_LR` 给其余用 AdamW；`MUON_MOMENTUM`(0.95) 等。

---

## 5. 你真正要跑的命令（修正版，无 `--config`）

**Step 1 · 装依赖**（云端 GPU 实例，如 AutoDL 4090/3090 上的命令）
```bash
pip install -r requirements.txt
# 注意：requirements.txt 里的 kernels 是 Muon 需要的自定义库，若 pip 失败按官方 README 装
```

**Step 2 · 下数据（基线 = sp1024）**
```bash
python3 data/cached_challenge_fineweb.py --variant sp1024
```

**Step 3 · 跑 baseline（拿到第一个 BPB ≈ 1.2244）**
```bash
python train_gpt.py
# 日志在 logs/<run_id>.txt；最终分数看日志里 final_int8_zlib_roundtrip val_bpb
```

**Step 4 · 跑 SP8192 改进**
```bash
# 先下 sp8192 的分词器+数据（官方仓库有这个变体）
python3 data/cached_challenge_fineweb.py --variant sp8192
# 再覆盖变量跑
VOCAB_SIZE=8192 DATA_PATH=./data/datasets/fineweb10B_sp8192 TOKENIZER_PATH=./data/tokenizers/fineweb_8192_bpe.model python train_gpt.py
```

> ⚠️ **SP8192 的真实工作量（别被"改一个数字"骗了）**：`VOCAB_SIZE=8192` 必须配**同词表的分词器**和**同词表的训练数据**。`tokenizer_specs.json` 只定义了 sp1024，所以你得先用上面的 `--variant sp8192` 把官方 sp8192 数据+分词器下下来（或自己用 `download_hf_docs_and_tokenize.py` 重训）。这一步是 Phase 2 的核心，不是点点鼠标。

---

## 6. 跑完会自动产出什么（你的提交包雏形）
- `final_model.int8.ptz`：压缩后的模型权重（自动 <16MB）。
- `final_model.pt`：未压缩原模型（调试用）。
- `logs/<run_id>.txt`：训练日志（含每步 loss、最终 BPB）。
- 分数就在日志最后一行：`final_int8_zlib_roundtrip val_bpb:X.XXXX`。

---

## 7. 从 records 看"能压到多低"（真实战况，33 个提交）
| 阶段 | 代表提交 | BPB |
|------|----------|-----|
| 起点 | `2026-03-17_NaiveBaseline` | 1.2244 |
| 第一次大跨 | `2026-04-01_Vocab4096_...` | ~1.19 |
| SP8192 显威 | `2026-04-05_SP8192_GPTQ-Embeddings_...` | 进入 1.1x |
| 登顶 | `2026-04-09_SP8192_3LayerRecur_ParResid_QK525_LegalTTT` | **1.0810** |

**结论**：你的 Level 2 目标（BPB<1.18）≈ 只做到 `Vocab4096`/`SP8192` 这一步，远低于登顶所需的 7 项技术堆叠。路线可行。

---

## 8. 给方案草案的现成素材（直接抄）
- "往哪压"：分词器升级 SP1024 → SP8192（单点、可解释、历史 -0.03~0.05）。
- "凭什么有效"：records 中多个 `SP8192_*` 提交证明该方向成立（如 `2026-04-05_SP8192_...` 从 1.22 跨进 1.1x）。
- "跑几次"：baseline(3 seed) + SP8192(3 seed) + 可选 LR 微调(3 seed)，共 9 次。
- "失败怎么办"：若 SP8192 反而变差 → 检查分词器/数据是否匹配（`VOCAB_SIZE` 与 `.model` 必须一致，否则脚本直接报错）；或回退只做 LR 微调。
