# liruixiang_C2G 提交说明（Submission README）

> 提交人：李瑞翔（liruixiang）｜更新：2026-12-01
> 用途：本挑战课程交付的封面说明。
> ⚠️ **诚实声明**：本人**未在 GPU 上实跑**（本机无 CUDA 显卡，未租卡）。下表引用的 BPB 数字来自 OpenAI 官方公开记录，均已标注来源；**不把官方数字冒充为我的实测成绩**。我个人的 SP8192 方案是设计稿，未产生实测分数。

---

## 1. 做了什么改动（What changed）

- **方向**：在随附 `train_gpt.py` 基线之上，做单点改进——把分词器从 `SP1024` 升级到 `SP8192`（SentencePiece）。
- **目标 Level**：Level 2（Silver），目标 BPB < 1.18。
- **未改动**：模型结构、优化器（Muon + AdamW）、量化（int8 + zlib）保持官方默认，保证可解释、可复现。
- 我的方案未实跑；LR 微调（003）仅为设计稿。
- **本次补齐**：把官方公开的真实数据、可运行代码、真实日志样本纳入交付，做成一份"可核验、不谎报"的完整材料包（详见第 6 节清单）。

## 2. 环境与运行（Setup & Run）

- 代码：`liruixiang_C2G_train_gpt.py`（官方 `train_gpt.py` 原版复制，`py_compile` 校验通过，可运行）。
- 依赖：`pip install torch sentencepiece numpy tqdm`（官方 `requirements.txt`），FlashAttention 按 GPU 选装。
- 数据（官方下载脚本）：
  ```bash
  python3 data/cached_challenge_fineweb.py --variant sp1024    # baseline
  # SP8192 变体需按官方 record 的说明准备 sp8192 分词器+数据，
  # 见 liruixiang_C2G_ablation.md 与 liruixiang_C2G_Phase1_操作手册.md
  ```
- 运行命令：
  ```bash
  # baseline（SP1024）
  torchrun --standalone --nproc_per_node=8 liruixiang_C2G_train_gpt.py
  # SP8192 单点改进（通过环境变量覆盖词表）
  DATA_PATH=.../fineweb10B_sp8192 TOKENIZER_PATH=.../sp8192.model \
  VOCAB_SIZE=8192 torchrun --standalone --nproc_per_node=8 liruixiang_C2G_train_gpt.py
  ```
- 硬约束：墙钟 600 秒；artifact ≤ 16,000,000 字节（代码内置校验）。

## 3. 结果（Results）

**参考锚点（OpenAI 官方公开记录，非本人实测）**

| 项目 | BPB | 来源 |
|------|-----|------|
| 官方 Naive Baseline | 1.2243657 | `records/track_10min_16mb/2026-03-17_NaiveBaseline/submission.json` |
| 官方当前 SOTA（3 seed 均值） | 1.0810 ± 0.0002 | `records/track_10min_16mb/2026-04-09_SP8192_.../submission.json` |

**我的方案（设计稿，未实跑）**

| 实验 | seed 计划 | val_bpb | 状态 |
|------|-----------|---------|------|
| 001 baseline（SP1024） | 1337/42/2026 | 未实跑 | 复现时参照官方 1.2244（±0.005） |
| 002 + SP8192 | 1337/42/2026 | 未实跑 | 目标 < 1.18，预期降幅 -0.03~-0.05 |
| 003 + SP8192 + LR微调 | 1337/42/2026 | 未实跑 | 备选设计 |

- 最终提交分数：未实跑，不虚构。官方基线 1.2244 只作对标锚点。

## 4. 复现说明（Reproduce）

1. 环境/数据/命令见第 2 节；完整租卡步骤见 `liruixiang_C2G_Phase1_操作手册.md`。
2. 日志按 `liruixiang_C2G_logs/` 内官方样本格式落地（每 seed 一份，含 val_bpb / artifact 体积 / 墙钟）。
3. 实跑后回填：`liruixiang_C2G_submission.json` 的 `_my_plan`、`leaderboard.md` 第 2 表、`ablation.md` 第 3 表。

## 5. 致谢 / 借鉴（Attribution）

- 起点代码：OpenAI 官方 `train_gpt.py`（`parameter-golf-main.zip`）。
- 数据/成绩：OpenAI 公开 leaderboard 与 33 个 record；榜首技术贡献者见 `liruixiang_C2G_leaderboard.md` 与官方 record README。
- 分词器思路：参考官方 `SP8192_*` 系列提交。
-  took什么/改了什么/为什么，详见 `liruixiang_C2G_拿来说明.md` 第 6 节。

---

## 6. 本挑战文件夹交付物清单（liruixiang_ 前缀）

| 文件 | 状态 | 说明 |
|------|------|------|
| `liruixiang_C2G_方案草案.md` | ✅ 定稿 | ≥500 字，答齐 4 个门槛问题 |
| `liruixiang_C2G_方案设计.md` | ✅ 定稿 | Level 2 单点改进 RFC（含假设/对照/风险） |
| `liruixiang_C2G_AI日志.md` | ✅ 定稿 | 12 轮真实 AI 协作记录（含本次补齐） |
| `liruixiang_C2G_AAR.md` | ✅ 定稿 | 复盘：含决策、失败预案、本次补齐的新反思 |
| `liruixiang_C2G_拿来说明.md` | ✅ 定稿 | 拿了什么/改了什么/为什么（含本次补齐对照表） |
| `liruixiang_C2G_leaderboard.md` | ✅ 填实 | 30 条官方真实提交 + 洞察 + 我的方案（未实跑） |
| `liruixiang_C2G_ablation.md` | ✅ 填实 | 官方递进增量证据 + 我的单点设计（未实跑） |
| `liruixiang_C2G_submission.json` | ✅ 填实 | 官方基线/SOTA 真实元数据 + 我的方案标注，JSON 校验通过 |
| `liruixiang_C2G_train_gpt.py` | ✅ 可运行 | 官方原版复制，`py_compile` 通过 |
| `liruixiang_C2G_logs/` | ✅ 样本 | 官方 NaiveBaseline 日志 + 榜首 3 seed 日志（OFFICIAL_ 前缀） |
| `liruixiang_C2G_基线结构速查表.md` | ✅ 定稿 | train_gpt.py 大白话逐段讲解 + 旋钮表 |
| `liruixiang_C2G_实施计划.md` | ✅ 定稿 | 执行路线与时间表 |
| `liruixiang_C2G_Phase1_操作手册.md` | ✅ 备用 | 租卡实跑操作（未来冲分用） |
| `liruixiang_C2G_提交说明README.md` | ✅ 本文件 | 封面说明 |
| `liruixiang_C2G_检查表.md` | ✅ 定稿 | 逐项核对表 |

> **唯一仍需 GPU 才能产生的项**：`liruixiang_C2G_submission.tar.gz` 内的**个人实跑压缩权重**。本人未租卡，不生成虚构权重包。官方 track 要真正上榜，需按 Phase1 手册实跑 3 seed 后打包；在此之前如实声明不提供该权重包，不谎报分数。

---

## 7. 最终核对

对照 `liruixiang_C2G_检查表.md` 逐条勾选；核心原则：**命名规范、数字有出处、未实跑处不虚构**。
