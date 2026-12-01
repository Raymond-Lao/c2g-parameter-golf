# liruixiang_C2G 拿来说明（Nap主义说明）

> 提交人：李瑞翔（liruixiang）｜日期：2026-10-13（初稿）｜2026-12-01 更新｜状态：定稿
> 用途：按 CHALLENGE.md「拿来主义原则」，说明我从 nanoGPT / OpenAI 官方 repo / 历史 top 方案**拿了什么、改了什么、为什么改**。
> 这是工程能力证明的三句话：拿了什么、改了什么、为什么改。

---

## 1. 从 nanoGPT（Karpathy）拿了什么
- **架构范式**：GPT 类因果语言模型的整体结构——词嵌入 + 多层 Transformer block（因果自注意力 + MLP + 残差/层归一化）+ 输出层。
- **训练循环骨架**：mini-batch 训练、学习率 warmup + 衰减、梯度裁剪、tokenizer-agnostic 评估思路。
- **为什么拿**：CHALLENGE.md 明确禁止从零写 Transformer，nanoGPT 是所有参数高尔夫方案的共同祖先，是正确起点。

## 2. 从 OpenAI 官方 `train_gpt.py`（parameter-golf-main）拿了什么
随附 starter 代码（非我原创）直接提供了完整脚手架，我**未重写、仅在其上改旋钮**：
- **I/O 与数据加载**：`TokenStream` 顺序流式读取训练/验证分片，顺序固定可复现。
- **Muon 优化器**：给矩阵类权重当"高效教练"（Newton-Schulz 迭代），已是榜首同款。
- **int8 + zlib 量化**：自动把权重压成 `final_model.int8.ptz`，保证 < 16MB 且 round-trip 分数不变。
- **BPB 评估**：内置 tokenizer-agnostic 的 `eval_val()`，与官方口径一致。
- **16MB artifact 自动打包 + 600 秒墙钟控制**：约束内自动停训、校验体积。
- **辅助脚本与范本**：`data/cached_challenge_fineweb.py`（下载数据集/分词器）、`records/track_10min_16mb/` 中 33 个真实提交（含 README + submission.json + 日志）作为参考。

## 3. 从历史 top 方案（records/）受启发于什么
- **核心方向来自历史提交**：`records/` 中带 `SP8192` 前缀的提交（如 `2026-04-05_SP8192_GPTQ-Embeddings_...`、`2026-04-06_SP8192_QK5_LegalTTT_1.0828`、`2026-04-09_SP8192_3LayerRecur_ParResid_QK525_LegalTTT`）**全部建立在 SP8192 分词器之上**，说明"扩大词表"是进入前列的共性前提。
- 我**没有照搬**这些方案的复杂组合（深度循环、并行残差、QK-gain、GPTQ 等），而是只取其"第一块"——分词器升级，作为我的单点改进，以保证可解释、可复现。

## 4. 我改了什么（相对官方 baseline）
在官方 `train_gpt.py` 默认配置之上，**仅改动分词器相关变量**，模型结构/优化器/量化保持官方默认：
- `VOCAB_SIZE`: 1024 → **8192**
- `DATA_PATH`: `fineweb10B_sp1024` → `fineweb10B_sp8192`
- `TOKENIZER_PATH`: `fineweb_1024_bpe.model` → sp8192 对应的 `.model`
- 其余（NUM_LAYERS=9、MODEL_DIM=512、Muon、int8+zlib、GQA）全部沿用官方默认。

## 5. 为什么这样改（我的工程判断）
- **单点、可解释**：只动一个变量（分词器），BPB 的差值就能干净地归因到"词表扩大"，符合 CHALLENGE.md Level 2「先写假设→跑对照→看差值→写分析」的要求。
- **历史已验证**：SP8192 在 records 中反复出现且领先，方向风险低。
- **不动模型**：避免引入我不理解的架构改动导致训练不稳（CHALLENGE.md 常见陷阱：不理解 Muon 照抄后 loss 不收敛）。

> 注：若后续要冲更高 Level，再在 SP8192 基础上叠加 Muon 调参 / int6 embedding 量化等，并补做消融实验逐组件归因。

---

## 6. 2026-12-01 补齐材料——再明确一次"拿了什么/改了什么/为什么"

| 拿了什么 | 来源 | 改了什么 | 为什么 |
|---|---|---|---|
| 完整可运行 `train_gpt.py`（47,686 字节） | `materials/parameter-golf-main.zip` 根目录 | 原样复制为 `liruixiang_C2G_train_gpt.py`，仅在文件头 docstring 加来源/改动方式注释（不影响执行，`py_compile` 通过） | 产物完整性要求"代码可运行"；不重写、不破坏官方脚手架 |
| 30 条真实 BPB 成绩 | 官方 `README.md` leaderboard + 各 `submission.json` | 归纳进 `leaderboard.md`，按 BPB 排序并算相对基线差值 | 成绩达成维度要有"可核验的分数记录" |
| 官方递进式增量证据 | 官方 33 个 record 的 README/submission.json | 归纳进 `ablation.md`，逐项标注"单变量/组合" | 方法学维度要有"对照、可解释"；不把组合降幅冒充单变量消融 |
| 官方真实训练日志 | `2026-03-17_NaiveBaseline/train.log` + 榜首 3 seed 日志 | 复制到 `liruixiang_C2G_logs/`，文件名加 `OFFICIAL_` 前缀 | 日志完整性；前缀表明是官方样本而非个人实跑 |
| 官方基线 1.2243657 / 榜首 1.0810 元数据 | 对应 `submission.json` | 作为参照写入 `liruixiang_C2G_submission.json`，并加 disclaimer 字段 | 元数据要真实可核对，同时不谎报为个人成绩 |

> 以上均为官方公开素材的**引用与归纳**，不是个人原创实验。我的原创贡献是：单点方向选择 + 实验设计 + 数据归纳分析；个人实测成绩未产生（无 GPU，未租卡），不虚构。
