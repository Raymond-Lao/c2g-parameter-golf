# liruixiang_C2G BPB 对比表（Leaderboard）

> 提交人：李瑞翔（liruixiang）｜更新：2026-12-01
> 用途：CHALLENGE.md 要求交付物之一——「我的方案 vs baseline vs 当前 SOTA」。
> 规则：BPB（Bits-Per-Byte）越低越好；tokenizer 无关，比的都是对原始字节的压缩能力。

---

## ⚠️ 数据来源与诚实声明（先读这里）

- **本表所有 BPB 数字均来自 OpenAI 官方 `parameter-golf` 仓库的公开榜单记录**（`materials/parameter-golf-main.zip` 内 `README.md` 的 leaderboard 表 + 各 `records/track_10min_16mb/*/submission.json`，解压副本见 `_unpacked/`）。**每一个数字都可在官方文件中逐条核对**，不是我本人跑出来的。
- **本人未在 GPU 上实跑**（原因见 `liruixiang_C2G_AAR.md`）：本机无 CUDA 显卡，训练需租卡。表中「我的方案」行标注为设计目标，不给虚构实测值。
- 这样做符合 CHALLENGE.md「关于风险与诚实」与「常见陷阱：AI 日志造假 / 不谎报」的要求：**借官方公开数据做对标分析，但不冒充个人成绩**。

---

## 1. 官方公开榜单全量对比（30 条，10min/16MB track）

按 BPB 从低到高排列；「相对基线」= 该方案 BPB − 1.2244（负值表示比基线好）。

| 排名 | 方案 | BPB | 相对基线 | 词表 | 提交者 | 日期 |
|------|------|-----|----------|------|--------|------|
| 1 | SP8192 + 3层深度循环 + 并行残差 + QK-Gain5.25 + Legal TTT | **1.0810** | -0.1434 | SP8192 | bigbag | 2026-04-09 |
| 2 | SP8192 + 并行残差 + Score-First TTT | 1.0822 | -0.1422 | SP8192 | aryanbhosale | 2026-04-08 |
| 3 | SP8192 + QK-Gain 5 + Legal Score-First TTT | 1.0828 | -0.1416 | SP8192 | dexhunter | 2026-04-06 |
| 4 | SP8192 + 并行残差 + Hessian-Aware SDClip | 1.0835 | -0.1409 | SP8192 | Robby Sneiderman | 2026-04-06 |
| 5 | SP8192 + GPTQ Embeddings + 深度循环 + SDClip | 1.0856 | -0.1388 | SP8192 | Kevin Clark | 2026-04-05 |
| 6 | SP4096 + 深度循环 + 并行残差 + MuonEq-R | 1.0897 | -0.1347 | SP4096 | aryanbhosale | 2026-04-04 |
| 7 | MuonEq-R + 深度循环 + WD=0.090 + 全 int6 GPTQ | 1.0912 | -0.1332 | — | dexhunter | 2026-04-03 |
| 8 | 4096 词表 + 更大模型 + 高 WD + 简化 | 1.0979 | -0.1265 | SP4096 | Kevin Clark | 2026-04-01 |
| 9 | 并行残差 + Mini 深度循环 | 1.1063 | -0.1181 | — | Marko Sisovic | 2026-03-31 |
| 10 | 11L AR 自生成 GPTQ + XSA | 1.1147 | -0.1097 | — | abaybektursun | 2026-03-25 |
| 11 | LeakyReLU² + Legal TTT + Parallel Muon | 1.1194 | -0.1050 | — | abaybektursun | 2026-03-23 |
| 12 | 11L EMA + GPTQ-lite + warmdown3500 | 1.1228 | -0.1016 | — | signalrush | 2026-03-22 |
| 13 | 11L Partial RoPE + LN Scale + EMA + XSA4 | 1.1248 | -0.0996 | — | jfprincz | 2026-03-21 |
| 14 | 11L XSA4 + EMA + int6 MLP3x | 1.1271 | -0.0973 | — | jfprincz | 2026-03-20 |
| 15 | 11L Efficient Partial XSA | 1.1307 | -0.0937 | — | unnir | 2026-03-20 |
| 16 | 10L int5-MLP + BigramHash(10240) | 1.1428 | -0.0816 | — | thwu1 | 2026-03-20 |
| 17 | int6 MLP3x + SmearGate + BigramHash | 1.1458 | -0.0786 | — | Raahil Shah | 2026-03-20 |
| 18 | 11L MLP3x + int6 QAT | 1.1502 | -0.0742 | — | aruniyer | 2026-03-20 |
| 19 | SmearGate + OrthoInit + Muon WD | 1.1556 | -0.0688 | — | aquariouseworkman | 2026-03-19 |
| 20 | 三值量化（73.7M 参数 → 1/0/-1） | 1.1570 | -0.0674 | — | Ciprian-Florin Ifrim | 2026-03-24 |
| 21 | 10L int6 QAT + zstd MLP2.6x | 1.1586 | -0.0658 | — | yahya010 | 2026-03-19 |
| 22 | 混合量化 + Sliding Window Eval | 1.1630 | -0.0614 | — | aquariouseworkman | 2026-03-19 |
| 23 | Muon WD + 10 层 | 1.1748 | -0.0496 | — | notapplica | 2026-03-19 |
| 24 | Sliding Window Eval | 1.1925 | -0.0319 | — | Matthew Li | 2026-03-19 |
| 25 | LoRA TTT | 1.1928 | -0.0316 | — | samacqua | 2026-03-19 |
| 26 | 4k 序列长度 | 1.2014 | -0.0230 | — | Spokane Way | 2026-03-19 |
| 27 | 2048 序列长度 | 1.2060 | -0.0184 | — | Spokane Way | 2026-03-18 |
| 28 | int6 混合精度（10 层） | 1.2147 | -0.0097 | — | Nan Liu | 2026-03-18 |
| 29 | fp16 Embed + LR/Warmdown 调优 | 1.2197 | -0.0047 | — | Renier Velazco | 2026-03-18 |
| 30 | **Naive Baseline**（起点） | **1.2244** | — | SP1024 | Baseline | 2026-03-18 |

> 说明：官方 repo 还有 2 条「无算力限制 / 非纪录」提交（1-bit 量化 1.1239、4 小时基线 1.2074），不在 10 分钟 track 内，故不列入本表。

## 2. 我自己的方案（诚实标注：未实跑）

| 方案 | BPB | 相对基线 | 硬件 | 词表 | 状态 |
|------|-----|----------|------|------|------|
| 我的 baseline（001） | 未实跑 | — | 未实跑 | SP1024 | 设计稿；复现时可参照官方 1.2244（±0.005 容差） |
| **我的 SP8192 单点改进（002）** | 未实跑 | 目标 < 1.18 | 计划 8×H100 | SP8192 | 设计稿；预期降幅 -0.03~-0.05（依据见下） |
| 我的 +LR 微调（003，备选） | 未实跑 | 未验证 | 未实跑 | SP8192 | 设计稿 |

## 3. 从官方数据读出的关键洞察

1. **词表升级是进入前列的共性前提**：前 5 名全部是 SP8192；第 6、8 名是 SP4096。前 30 名里凡是冲进 1.10 以下的，词表都 ≥ 4096。这为我的 SP8192 单点方向提供了直接证据。
2. **词表升级的净收益量级**：第 8 名（4096 词表 + 更大模型 + 一堆简化，1.0979）相对第 11 名（1.1194）低约 0.0215，但两者改动多项，不能全部归因于词表；CHALLENGE.md 单独给出 SP4096/SP8192 升级的经验预期 -0.03~-0.05。我的目标 < 1.18 保守取 -0.045 左右。
3. **组合才能冲榜首**：榜首 1.0810 是 SP8192 + 深度循环 + 并行残差 + QK-Gain + Legal TTT + GPTQ + 超参调优约 7 项叠加的结果，比合并后的 SOTA 1.1147 还低 0.0337（官方 README 记载）。单点改进的现实落点是 Level 2（<1.18），不是 Level 4。
4. **边际收益递减**：从 1.2244 到 1.10 用了 9 名；从 1.10 到 1.0810 又用了 9 名，越往后每一个 0.001 越贵。这是「参数高尔夫」的核心张力。

## 4. 复现与核验

- 官方榜单原始表格：`_unpacked/parameter-golf-main/README.md`（Leaderboard 段）。
- 单条成绩元数据：`_unpacked/parameter-golf-main/records/track_10min_16mb/<提交目录>/submission.json`。
- 榜首三条 seed 的真实日志副本：`liruixiang_C2G_logs/OFFICIAL_SOTA_seed*.log`（3 seed 均值 1.0810，std 0.0002）。
- 我的方案要变成真实成绩，需按 `liruixiang_C2G_Phase1_操作手册.md` 租卡实跑后回填本节第 2 表。
