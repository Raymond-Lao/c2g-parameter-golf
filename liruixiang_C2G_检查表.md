# C2G 挑战 · 必交文件检查表

> 依据：CHALLENGE.md「必须提交的文件」（第 295–310 行）+ course rubric 五维度。
> 更新：2026-12-01｜路线声明：个人**未实跑、成绩不虚构**；已用 OpenAI 官方公开数据补齐可提交全套，所有官方数字均标注来源。
> 命名规范：官方要求 `姓名_C2G_*.md`；统一用 `liruixiang_C2G_*`。

---

## 一、核心必交 10 项（Level 1–3）

| # | 官方命名格式 | 我的对应文件 | 状态 | 备注 |
|---|------------|------------|------|------|
| 1 ⚡ | 姓名_C2G_方案草案.md | liruixiang_C2G_方案草案.md | ✅ 就绪 | ≥500 字，答齐 4 个门槛问题，引官方 records 作证据 |
| 2 | 姓名_C2G_方案设计.md | liruixiang_C2G_方案设计.md | ✅ 就绪 | Level 2 单点改进 RFC（含假设/对照设计/风险） |
| 3 | 姓名_C2G_train_gpt.py | liruixiang_C2G_train_gpt.py | ✅ 就绪 | 官方原版复制，`py_compile` 校验通过，可运行 |
| 4 | 姓名_C2G_submission.tar.gz | （未实跑，不提供） | ⚠️ 需 GPU | 16MB 包内的**个人实跑压缩权重**未产生；不生成虚构权重包，见提交说明 README |
| 5 | 姓名_C2G_submission.json | liruixiang_C2G_submission.json | ✅ 填实 | 含官方基线 1.2243657 / 榜首 1.0810 可核验参照 + 我的方案标注；JSON 校验通过 |
| 6 | 姓名_C2G_logs/ | liruixiang_C2G_logs/ | ✅ 样本+待回填 | 已放官方 NaiveBaseline 日志 + 榜首 3 seed 日志（OFFICIAL_ 前缀）；个人实跑日志待租卡后补 |
| 7 | 姓名_C2G_ablation.md | liruixiang_C2G_ablation.md | ✅ 填实 | 官方递进增量证据 + 我的单点实验设计，区分"官方数据/设计稿" |
| 8 | 姓名_C2G_leaderboard.md | liruixiang_C2G_leaderboard.md | ✅ 填实 | 30 条官方真实提交全量对比 + 4 条洞察 + 我的方案标注 |
| 9 ⚡ | 姓名_C2G_AI日志.md | liruixiang_C2G_AI日志.md | ✅ 就绪 | 12 轮正序，含本次补齐决策（先问后做）与诚实原则 |
| 10 | 姓名_C2G_拿来说明.md | liruixiang_C2G_拿来说明.md | ✅ 就绪 | 拿了什么/改了什么/为什么，含本次补齐对照表 |

> ⚡ 标记项：CHALLENGE.md 注明"无此项无法领算力券/无法评审"的硬性项（第 1、9 项），均已就绪。

## 二、Level 4 额外 1 项

| # | 官方命名格式 | 我的对应文件 | 状态 | 备注 |
|---|------------|------------|------|------|
| 11 | 姓名_C2G_tech_report.pdf | （未做） | 不适用 | Level 4 专属；本次目标 Level 2，不强制 |

## 三、配套文档（非官方必交，课程补充）

liruixiang_C2G_实施计划.md ／ 基线结构速查表.md ／ Phase1_操作手册.md ／ 提交说明README.md ／ 本文件。

## 四、提交前通用自查清单

- [x] 所有文件名以 `liruixiang_C2G_` 开头
- [x] 方案草案 ≥ 500 字、答齐 4 个门槛问题
- [x] 方案设计 ≥ 1000 字（Level 2 RFC 口径）
- [x] AI 日志时间线正序、时间戳连贯（已补第 12 轮）
- [x] 所有官方数字标注来源；凡未实跑处标注"未实跑"，不谎报
- [x] submission.json / leaderboard / ablation 无虚构数字（JSON/语法已校验）
- [x] 拿来说明写清"拿了什么、改了什么、为什么"
- [x] 消融报告说明单点变量控制与种子策略，并区分官方数据/设计稿
- [x] 训练脚本 `py_compile` 通过，可运行
- [ ] 若未来实跑：回填 BPB / 体积 / 硬件 / seed，并生成 submission.tar.gz 权重包

## 五、rubric 五维度自评（满分 100）

| 维度 | 权重 | 自评 | 依据 |
|------|------|------|------|
| scoreAchievement 成绩达成 | 25 | 中 | 无可核验的个人实测分数（未实跑）；已提供官方真实分数记录与边际提升策略，按诚实口径不冒充个人成绩 |
| methodology 方法学 | 20 | 高 | 单点假设→对照设计→消融表；官方数据逐项标注单变量/组合 |
| artifactCompleteness 产物完整性 | 15 | 高 | 可运行代码、README、安装/使用说明、JSON 元数据齐；仅权重包因未实跑缺 |
| aiUsage AI 使用质量 | 20 | 高 | 12 轮多轮迭代、prompt 优化（先问后做）、工作流设计、AI 日志佐证 |
| reflectionQuality 复盘质量 | 20 | 高 | AAR 含具体问题分析、失败预案、迭代过程、本次新反思 |

> **诚实提示**：成绩达成维度的短板来自"未租卡实跑"，这是真实约束，不靠编数字弥补。若按 Phase1 手册补跑 3 seed，该项可补齐。
