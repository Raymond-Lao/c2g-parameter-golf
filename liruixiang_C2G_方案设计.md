# liruixiang_C2G 方案设计（Level 2 单点改进 RFC）

> 提交人：李瑞翔（liruixiang）｜日期：2026-10-13（初稿）｜2026-12-01 更新｜状态：定稿
> 定位：CHALLENGE.md「方案设计文档」+ Level 2 单点改进 RFC（≥1000 字，含假设/对照设计/风险）
> 配套：本文件基于 `liruixiang_C2G_方案草案.md`（Level 1 算力申请文档）。
>
> ⚠️ **路线声明（重要）**：本人**未租用 GPU 实跑**，实验 001/002/003 为设计稿，个人 BPB 不虚构。本次已补齐完整可提交材料：官方可运行训练代码、真实日志样本、含官方真实数据的对比表/消融表/submission.json（均标明数据出处）。成绩参考锚点 1.2244（基线）/ 1.0810（SOTA）来自 OpenAI 官方公开记录，非本人实测；方法学 / 产物完整性 / AI 使用质量 / 复盘质量按交付质量评分。

---

## 1. 目标 Level 与验收线
- **主目标：Level 2（Silver）**—— 单点改进后 BPB < 1.18（相对官方基线 1.2244 降 ≥ 0.04）。
- **底线**：完整交付 CHALLENGE.md 要求的所有**文档** + 以官方基线 1.2244 为参照的 BPB 记录（未实跑），不踩雷区（AI日志造假、缺核心交付物、一句话提交）。
- 参考验收线（CHALLENGE.md）：Level 3 = <1.12（全球前 50）；Level 4 = <1.085（前 20）。本次只做 Level 2，不贪多。

## 2. 技术选型与理由
| 组件 | 选型 | 理由 |
|------|------|------|
| 起点代码 | 随附 `train_gpt.py`（OpenAI 官方脚手架） | 已含 Muon / int8+zlib / GQA，禁止从零写 Transformer |
| **核心改动** | 分词器 SP1024 → **SP8192**（SentencePiece） | 单点、不动模型、历史 -0.03~-0.05，最稳 |
| 优化器 | 沿用默认 **Muon**（矩阵）+ AdamW（其余） | 已是榜首同款，不自行改写 |
| 量化 | 沿用默认 **int8 + zlib** | 自动压 <16MB，已验证 round-trip 不变 |
| 评估 | 代码内置 tokenizer-agnostic BPB | 与官方口径一致 |

**不选的方向（说明为何暂不做）**：架构改动（parallel residual / depth recurrence）、Hessian 感知裁剪、GPTQ embedding——属 Level 3+ 组合优化，留作后续，不在本次单点目标内，避免贪多导致不可解释、训练不稳。

## 3. 实验假设（Hypothesis）
- **H1（主假设）**：在固定模型结构与训练配置下，将分词器词表从 SP1024 扩大到 SP8192，能降低 BPB 约 0.03~0.05。
- **理论依据**：词表越大，文本被切成更"自然"的词片越多，模型对原始字节的压缩率越高（BPB 越低）。该收益在 tokenizer-agnostic BPB 下直接成立。
- **实证依据**：`records/` 中多个 `SP8192_*` 提交（如 `2026-04-06_SP8192_QK5_LegalTTT_1.0828`、`2026-04-09_SP8192_3LayerRecur_ParResid_QK525_LegalTTT`）均建立在 SP8192 之上且位居前列，说明"扩大词表"是进入前列的共性前提，非偶然。

## 4. 对照实验设计（Control）
- **唯一变量**：分词器词表大小（SP1024 → SP8192）。
- **锁定项**：模型结构、优化器、量化、训练步数/墙钟、随机种子集合——保证 BPB 差值干净归因到分词器。
- **每个配置跑 3 个 seed**（1337 / 42 / 2026），取均值 ± 标准差（CHALLENGE.md：至少 3 seed 防运气）。
- 实验矩阵：

| 编号 | 配置 | seed 计划 | 预期 BPB | 看什么 |
|------|------|-----------|----------|--------|
| 001 | baseline（SP1024） | 1337/42/2026 | 未实跑·以官方 1.2244 为参照 | 基线锚点（设计） |
| 002 | + SP8192 | 1337/42/2026 | 未实跑·目标 <1.18（设计） | 相对 001 降幅（=H1 验证，待实跑） |
| 003（备选） | + SP8192 + LR 微调 | 1337/42/2026 | 未实跑·验证协同（设计） | 是否有额外收益（待实跑） |

## 5. 风险与失败预案（Risk）
1. **SP8192 反而让 BPB 升高**：退回 SP4096（records 有 SP4096 成功案例，仍优于 SP1024），并在 AAR/ablation 记录"词表非越大越好"的负向结论——这本身也是合格 ML 反思。
2. **SP8192 分词器/数据缺失**：`tokenizer_specs.json` 只定义 sp1024。先用 `data/cached_challenge_fineweb.py --variant sp8192` 下官方 sp8192 数据+分词器；若该 variant 不存在，改用 `download_hf_docs_and_tokenize.py` 按官方 docs 重训（详见 `liruixiang_C2G_Phase1_操作手册.md` 5.1）。
3. **artifact 超 16MB**：int8+zlib 已默认开启；必要时缩减 embedding 维度，记录体积-精度权衡。
4. **10 分钟墙钟在慢卡上步数不足**：便宜卡（如 3090/4090）10 分钟步数少于 8×H100。对策：练习阶段可放宽 `MAX_WALLCLOCK_SECONDS` 多训几步以接近官方步数；最终 3 次提交上 8×H100 或补足步数，确保与官方基线可比。
5. **完全租不到 GPU**：降级"文档路线"——以 records 中 NaiveBaseline(~1.22) 为参照，如实标注"未实跑"，仍交齐全文档，在成绩维度诚实说明。

## 6. 环境方案
- **硬件**：先用 AutoDL 单卡（4090/3090 最便宜，约 ¥1.3–2/小时；CHALLENGE.md 省钱建议明确支持"先在单张 A100 上验证思路，最后只在 8×H100 跑最后 3 次"）。BPB 与卡型号无关，便宜卡即可迭代。
- **软件**：PyTorch 2.x + CUDA 12.x 镜像；`pip install -r requirements.txt`；国内下 HF 数据需 `source /etc/network_turbo` + `HF_ENDPOINT=https://hf-mirror.com`。
- **约束自检**：训练循环末尾自动查 artifact <16MB；墙钟目标留 20% buffer 防踩边。

## 7. 交付物清单（对齐 CHALLENGE.md，2026-12-01 已补齐）
- 核心文档（定稿）：`方案草案.md` / `方案设计.md`(本文件) / `AI日志.md` / `AAR.md` / `拿来说明.md`。
- 数据交付（已用官方真实数据填实）：`leaderboard.md`（30 条真实提交）/ `ablation.md`（官方递进增量证据 + 我的单点设计）/ `submission.json`（官方基线 1.2243657 + 榜首 1.0810 可核验参照）。
- 代码与日志（已补齐）：`liruixiang_C2G_train_gpt.py`（官方原版可运行，`py_compile` 通过）/ `liruixiang_C2G_logs/`（官方 NaiveBaseline 日志 + 榜首 3 seed 日志，文件名带 OFFICIAL_ 前缀标明来源）。
- 配套：`基线结构速查表.md` / `实施计划.md` / `Phase1_操作手册.md` / `提交说明README.md` / `检查表.md`。
- **仍需 GPU 才产生的唯一项**：`liruixiang_C2G_submission.tar.gz` 中的**个人实跑压缩权重**——本人未租卡，不生成虚构权重包；官方 track 若要真正上榜需按 Phase1 手册实跑后再打包，已在提交说明 README 如实声明。
