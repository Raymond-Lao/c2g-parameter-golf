# liruixiang_C2G Phase 1 操作手册（租卡跑 baseline + SP8192）

> 提交人：李瑞翔（liruixiang）｜日期：2026-10-13｜状态：待你照做
> 目的：拿到第一个真实 BPB 数字（baseline ≈ 1.2244），并可选跑 SP8192 改进。
> 重要前提：**BPB 数字和显卡型号无关**（同一套超参，在哪张卡上训出来质量一样）。所以这个模型(~15MB)用最便宜的卡就行，别为"A100"多花钱。
> ⛳ **开跑前门槛（CHALLENGE.md）**：必须先把 `liruixiang_C2G_方案草案.md` 交挑战组审核、领到 Level 1 算力券（或自费 / 申请 OpenAI $1M 积分），**之后**才能租卡。所以本手册是"通过审核后"的动作。

---

## 0. 预算心里有数
- 推荐显卡：**4090（约 ¥1.98/时）** 或 **3090（约 ¥1.32/时）**；想要官方同款 A100 也行（价格以平台实时为准，通常更贵）。任选，结果一样。
- 一次 baseline 实跑墙钟约 10–15 分钟（训练 600 秒 + 加载/下载）。加上数据下载时间，单次开机约 30–60 分钟。
- **总花费预估：¥20–50**（含 baseline + 1~2 次改进 + 数据下载）。租完记得关机停计费。
- 数据盘：租实例时把"数据盘"调到 **50GB**（数据要下约 16GB）。

---

## 1. 注册 + 充值 AutoDL
1. 打开 https://www.autodl.com ，微信扫码注册。
2. 点"充值"，充 **¥50** 足够（用完再充）。
3. 实名随便填一下（按需），不影响使用。

## 2. 租用实例（关键选择）
1. 控制台 → **租用实例**。
2. **地区**：随便选有卡的（北京/武汉/成都/贵阳等），看哪个有你要的卡且便宜。
3. **GPU 型号**：选 **RTX 4090** 或 **3090**（最便宜够用）。若列表里有 A100 且你不差钱也可选。
4. **镜像（框架）**：选 **PyTorch** 官方镜像（如 PyTorch 2.4+ / CUDA 12.1）。别选"裸机/Miniconda 无框架"，省得自己装 torch。
5. **数据盘**：调成 **50GB**（默认可能只有几 GB，不够下数据）。
6. 点"立即创建"。创建后点 **"我的实例"→ 该实例 → 快捷工具 → JupyterLab**（浏览器里直接用，不用折腾 SSH）。

## 3. 把代码传到实例上
你本地代码在：`E:\workbuddy\2026-10-11-17-02-02\parameter-golf-starter\parameter-golf-main\`
- 做法（推荐）：在本地把这个文件夹**压缩成 zip** → 在 AutoDL 文件管理器点 **"上传"** 传上去 → 在 JupyterLab 终端里 `unzip parameter-golf-main.zip`（若没有 unzip，用 `python -c "import zipfile;zipfile.ZipFile('parameter-golf-main.zip').extractall('.')"`）。
- 上传时**只传代码，别传 data/**（数据我们在实例上直接下，省上传流量）。
- 解压后 `cd parameter-golf-main` 进入目录。

## 4. 在终端里逐条执行（复制粘贴即可）

### 4.1 先开国内下载加速 + HF 镜像（否则数据下不动）
```bash
source /etc/network_turbo
export HF_ENDPOINT=https://hf-mirror.com
```

### 4.2 装依赖
```bash
pip install -r requirements.txt
```
> 说明：requirements 里的 `kernels` 若装不上**一般不影响**（train_gpt.py 顶部没有直接 import 它）；其他包装好即可。若 `torch` 已随镜像装好，pip 会跳过，正常。

### 4.3 下载 baseline 数据（sp1024，约 16GB，慢慢下）
```bash
python3 data/cached_challenge_fineweb.py --variant sp1024
```
> 若嫌慢/空间紧，可加 `--train-shards 40` 只下 40 个分片（够训出可信 BPB）。下完会生成 `./data/datasets/fineweb10B_sp1024/` 和 `./data/tokenizers/`。

### 4.4 跑 baseline（拿到第一个 BPB）
```bash
python train_gpt.py
```
> 训练最多 600 秒（10 分钟）自动停。全程日志写在 `logs/<run_id>.txt`。

> ⚠️ **10 分钟墙钟在慢卡上会步数不足**：官方基线 1.2244 是在 8×H100 上 600 秒跑到约 13780 步得到的。你用单张 3090/4090，同样 600 秒步数会少，BPB 可能略高于 1.2244。
> - **练习阶段**：可临时放宽 `MAX_WALLCLOCK_SECONDS=1800`（跑 30 分钟多训几步），这样 BPB 才能和官方基线公平比。放宽后**只用于本地对照，别当成官方 10 分钟提交**。
> - **最终 3 次提交**：按 CHALLENGE.md 省钱建议，上 8×H100 跑最后 3 次（或用便宜卡但补足步数），确保在 10 分钟硬约束内可比。

### 4.5 看你的分数
```bash
cat logs/*.txt | tail -20
```
> 找这一行：`final_int8_zlib_roundtrip val_bpb: 1.2244`（数字以你跑的为准）。**这就是你要回填的真实 BPB**，抄进 `liruixiang_C2G_方案设计.md` / `submission.json` 的对应字段（当前为未实跑占位）。

---

## 5. （可选）跑 SP8192 改进
> ⚠️ 先跑通上面 baseline，确认拿到 1.22x 再说这步。

### 5.1 下 SP8192 的分词器 + 数据
```bash
python3 data/cached_challenge_fineweb.py --variant sp8192
```
> 若报"没有 sp8192 这个 variant"：说明这个下载脚本只内置了 sp1024。这时改用重训脚本：
> ```bash
> python3 data/download_hf_docs_and_tokenize.py --repo-id willdepueoai/parameter-golf --remote-root datasets --output-root ./data/datasets/fineweb10B_sp8192 --tokenizer-config ./data/tokenizer_specs.json
> ```
> （这一步更进阶，若报错把信息贴给我，我帮你定位。）

### 5.2 确认分词器文件名
```bash
ls data/tokenizers/
```
> 记下 sp8192 那个 `.model` 文件的真实名字（例如 `fineweb_8192_bpe.model`），下面命令要用真实名替换。

### 5.3 跑 SP8192
```bash
VOCAB_SIZE=8192 \
DATA_PATH=./data/datasets/fineweb10B_sp8192 \
TOKENIZER_PATH=./data/tokenizers/<上面记下的真实文件名> \
python train_gpt.py
```
> 目标：BPB 降到 < 1.18（Level 2）。把结果也抄进文档。

---

## 6. 省钱 & 收尾
- 每跑完一次，**在"我的实例"点"关机"** 就停止按 GPU 计费（数据盘里的代码/数据还在，下次开机接着用）。
- 想保留结果：把 `logs/` 和 `final_model.int8.ptz` 下载回本地，放进挑战文件夹的 `liruixiang_C2G_logs/`。
- 所有真实 BPB 回填后，课程"成绩达成"25 分就拿满。

## 7. 遇到问题怎么办
- **数据下载卡 0%**：确认 4.1 的两条命令执行了（必须在下载前设）。
- **CUDA / 显存报错（OOM）**：换更大显存单卡，或把 `TRAIN_BATCH_TOKENS` 调小（如 `TRAIN_BATCH_TOKENS=262144`）。
- **kernels 装不上**：忽略，通常不影响训练。
- **其他任何报错**：把终端红字整段贴给我，我帮你定位——别自己瞎改。

---

## 8. 操作顺序一句话版
注册充值 → 租 4090/3090(数据盘50G) → 传代码zip并解压 → 开镜像+下数据 → 跑 baseline 看 BPB →（可选）下 sp8192 跑改进 → 关机 → 回填文档。
