# C2G 参数高尔夫 —— 极限约束下的语言模型训练

> 提交人：李瑞翔（liruixiang）｜学号 2025105230155｜2026-12-01
> 挑战 ID：ch-20260717031359-b8wyg0

本仓库是 C2G 挑战的完整交付包：方案草案、方案设计（RFC）、AI 协作日志、AAR 复盘，以及可运行的基线代码副本、官方公开记录与日志样本。

## ⚠️ 诚实声明（先读这一条）

本人**未在 GPU 上实跑**（本机无 CUDA 显卡，未租卡）。仓库中出现的所有 BPB 数字均来自 **OpenAI 官方公开记录（parameter-golf）**，在文档中统一标注为「官方 / 非本人实测」。个人提出的 SP8192 单点改进方案是**设计稿，未产生实测分数**，也不提供虚构的权重包。

## 必交交付物（挑战要求 4 项）

| 挑战要求 | 文件 | 说明 |
|---|---|---|
| 方案草案 | [`liruixiang_C2G_方案草案.md`](liruixiang_C2G_方案草案.md) | 答齐 4 个门槛问题（目标 / 方法 / 证据 / 风险），约 6.3 KB |
| 方案设计 | [`liruixiang_C2G_方案设计.md`](liruixiang_C2G_方案设计.md) | Level 2 单点改进 RFC：假设、对照实验、失败预案，约 6.6 KB |
| AI日志 | [`liruixiang_C2G_AI日志.md`](liruixiang_C2G_AI日志.md) | 12 轮真实 AI 协作记录（提示词、产出、纠错、采纳/否决），约 13 KB |
| AAR | [`liruixiang_C2G_AAR.md`](liruixiang_C2G_AAR.md) | 复盘：关键决策、失败预案、未实跑的判断、下一步改进，约 4.6 KB |

## 补充材料

- [`liruixiang_C2G_提交说明README.md`](liruixiang_C2G_提交说明README.md)：封面说明，含改动点、环境、结果、复现步骤、致谢。
- [`liruixiang_C2G_拿来说明.md`](liruixiang_C2G_拿来说明.md)：拿了什么 / 改了什么 / 为什么。
- [`liruixiang_C2G_leaderboard.md`](liruixiang_C2G_leaderboard.md)：30 条官方真实提交整理 + 洞察。
- [`liruixiang_C2G_ablation.md`](liruixiang_C2G_ablation.md)：官方递进增量证据 + 个人单点设计。
- [`liruixiang_C2G_基线结构速查表.md`](liruixiang_C2G_基线结构速查表.md)：`train_gpt.py` 逐段讲解与可调旋钮表。
- [`liruixiang_C2G_实施计划.md`](liruixiang_C2G_实施计划.md)、[`liruixiang_C2G_Phase1_操作手册.md`](liruixiang_C2G_Phase1_操作手册.md)、[`liruixiang_C2G_检查表.md`](liruixiang_C2G_检查表.md)：执行路线、租卡实跑手册、逐项核对表。
- [`liruixiang_C2G_train_gpt.py`](liruixiang_C2G_train_gpt.py)：官方 `train_gpt.py` 原版副本，`py_compile` 校验通过。
- [`liruixiang_C2G_submission.json`](liruixiang_C2G_submission.json)：官方基线/SOTA 真实元数据 + 我的方案（标注未实跑）。
- [`liruixiang_C2G_logs/`](liruixiang_C2G_logs)：官方 NaiveBaseline 训练日志 + 榜首 3 个 seed 日志（`OFFICIAL_` 前缀标明来源）。
- `materials/parameter-golf-main.zip`：官方起点代码包（原始来源）。
- `challenge.json` / `challenge.yaml` / `CHALLENGE.md` / `rubric.json`：挑战原始配置与评分标准，便于核对。

## 环境与运行（Setup & Run）

```bash
# 依赖
pip install torch sentencepiece numpy tqdm      # FlashAttention 按 GPU 选装

# 数据（官方脚本）
python3 data/cached_challenge_fineweb.py --variant sp1024

# 基线运行
torchrun --standalone --nproc_per_node=8 liruixiang_C2G_train_gpt.py

# 我的设计稿（SP8192 单点改进）
DATA_PATH=.../fineweb10B_sp8192 TOKENIZER_PATH=.../sp8192.model VOCAB_SIZE=8192 \
  torchrun --standalone --nproc_per_node=8 liruixiang_C2G_train_gpt.py
```

硬约束：墙钟 600 秒；artifact ≤ 16,000,000 字节（代码内置校验）。

## 结果

| 项目 | val_bpb | 来源 |
|---|---|---|
| 官方 Naive Baseline | 1.2243657 | `records/track_10min_16mb/2026-03-17_NaiveBaseline/submission.json` |
| 官方 SOTA（SP8192，3 seed 均值） | 1.08100 ± 0.00020 | 官方 track 公开记录 |
| 我的 002 方案（SP8192 单点） | 目标 < 1.18（Level 2） | **未实跑，无实测分数** |

## 复现与待补

1. 按 `liruixiang_C2G_Phase1_操作手册.md` 租卡实跑 3 个 seed（1337 / 42 / 2026）。
2. 实跑后回填 `liruixiang_C2G_submission.json` 的 `_my_plan`、`leaderboard.md` 第 2 表、`ablation.md` 第 3 表。
3. 官方 track 真正上榜还需 `submission.tar.gz`（权重包）；**未租卡，故不提供虚构权重包**。

## 致谢

起点代码与成绩数据来自 OpenAI `parameter-golf` 官方仓库与公开 leaderboard；分词器思路参考官方 `SP8192_*` 系列提交。
