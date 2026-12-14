# deception-benchmark

多模态欺骗与策略识别基准代码库（中文三策略欺骗数据集 + 复旦 Joker Game 实验一）。
本仓库公开全部 benchmark 代码与参考结果，供复现论文实验。原始数据（人脸视频 / 音频 / 腕带生理）涉及隐私与伦理审批，**不随仓库发布**，获取方式见下文「数据获取」。

---

## 1. 两个数据集（重要：互不重叠）

| | 实验二（访谈，主数据集） | 实验一（Joker Game） |
|---|---|---|
| 采集年份 | 2025 | 2021 |
| 被试 | 76 人（编号 2-78，分两批存储：17-78 共 61 人 + 1-16 布局共 15 人） | 40 人（编号 6-45，复旦） |
| 样本 | 466 段有效（标注 497 事件） | 401 事件（v1 全量标注） |
| 模态 | 视频 30fps + 音频 16kHz + 腕带生理（仅 17-78） | 视频（**原始即无音轨**） |
| 条件 | all（动态说话）/ expression（动态不说话）/ voice（纯语音）/ JX（静息基线） | 静态 / 动态不说话 / 动态说话 |
| 策略 | CS（诚实）/ ZQ / JQ | 同策略体系，独立标注 |

> **v62 弃用声明**：`实验一40人.xlsx`（2021 复旦 Joker Game）与实验二**同编号不同人**。
> v62 起不再用实验一标注切分实验二视频；凡旧文档/旧结果把两个数据集混用者一律作废
> （详见 `docs/protocol.md` 与《实验总览表》沿革）。

任务定义：

- **T1** 二分类：诚实（CS）vs 欺骗（ZQ+JQ）
- **T2** 三分类：CS / ZQ / JQ 三策略
- **CSvsZQ、ZQvsJQ**：配对二分类
- **情绪三分类**：中性 / 高兴 / 厌恶（辅助任务）

划分协议：`fixed`（固定被试划分）、`5fold`（被试级 5 折）、`LOSO`（留一被试）、
`repcv 10×5`（重复交叉验证）。划分文件见 `results/exp2_interview/split_*.csv`。

## 2. 主要结果速览（宏 F1，被试级 5-fold，v62 口径）

实验二（2-78 整合，冻结特征 + LogReg/浅层探针）：

| 配置 | T1 | T2 | CSvsZQ | ZQvsJQ |
|---|---|---|---|---|
| S0 MAE-DFER-DFEW（单特征最优） | 见 `results/exp2_interview/v62_model_metrics.csv` | | | |
| A2 四路视觉 | .600（ZQvsJQ） | | | |
| B1 A3+声学 | **.548（T1 全表最优）** | | | |
| B3 A3+声学+生理 | | | **.635（fixed .791）** | |

- repcv 10×5 终值（`results/exp2_interview/repcv_final_10x5.csv`）：B3 CSvsZQ **.618±.059** 居首。
- FiLMseg（n=366，v62f 口径）：T1 5-fold .556（`probes/train_aligned_film_v16.py`）。
- Qwen3-Omni 零样本：音频条件 test 二分类 .554 最佳；视频条件 .292。
- 适配方法（GenLie / PECL / AFFAKT）：GenLie 坍缩（balAcc≈0.5）、PECL 仅 T1 持平、AFFAKT 全任务落后。
- 端到端微表情六方法（v48）：均不优于冻结特征 + 浅探针；HTNet ZQvsJQ fixed **.569**（旧值 .577/.687 作废）。

实验一（401 事件 / 40 人，`results/exp1_jokergame/`）：

- 主表 88 行：`exp1_main_table_v1ann.csv`；**VideoMAE-large 融合 ZvsJ 5-fold .7414** 为实验一纪录。
- 双向迁移（实验一 ↔ 实验二）：T1 .4961 / .4104，T2 .3162 / .1835（`exp1_transfer_results.csv`）。
- 事件级辅助任务（`exp1_aux_tasks.csv`）：效价 .539、情绪 .534、AU Top8 micro .652。

> 数值口径与作废历史以 `docs/protocol.md` 为准；论文写作请以 `results/` 下 CSV 为唯一数据源。

## 3. 仓库结构

```
deception-benchmark/
├── README.md  LICENSE  requirements.txt
├── docs/
│   ├── protocol.md        # 实验协议、命名、口径与作废声明
│   └── datacard.md        # 实验二数据卡（v62 终版）
├── exp2_interview/        # 实验二（访谈）全流程
│   ├── build_sample_index.py  clean_annotations.py
│   ├── extraction/        # 冻结特征提取（VideoMAE/MARLIN/HSEmotion/MAE-DFER/AU/openSMILE/rPPG…）
│   │   └── batch_1_16/    # 1-16 布局的同款提取（v62 对齐口径）
│   ├── probes/            # 浅探针主表 / FiLM / 融合 / AU / 情绪 / stats
│   ├── repcv/             # 10×5 重复交叉验证
│   ├── adapted_methods/   # GenLie / PECL / AFFAKT
│   ├── end2end_microexpr/ # 端到端微表情六方法（含 reference_impls 参考实现）
│   ├── qwen/              # Qwen3-Omni 零样本 / LoRA SFT
│   ├── analysis/          # 跨布局对照、宏微表情、t-SNE、情绪-欺骗耦合等
│   └── figures/           # 论文图数据生成
├── exp1_jokergame/        # 实验一（Joker Game）全流程
│   ├── build_stage1.py  build_event_meta.py
│   ├── extraction/        # VideoMAE(base/large)/HSEmotion/OpenFace AU
│   ├── probes/            # 主表、融合、辅助任务（效价/情绪/AU）
│   ├── transfer/          # 实验一 ↔ 实验二 双向迁移
│   └── analysis/          # AU·情绪·效价描述分析、Qwen 零样本
└── results/               # 参考结果 CSV（复现对齐用，见各文件头注释）
```

## 4. 环境

- Python ≥ 3.10，CUDA ≥ 12（特征提取与端到端训练需 GPU；探针可 CPU）。
- `pip install -r requirements.txt`
- 两个例外（需源码安装，详见各自上游 README）：
  - **py-feat**（AU 检测）：`pip install py-feat`
  - **MARLIN**（人脸自监督表征）：clone [ControlNet/MARLIN](https://github.com/ControlNet/MARLIN) 按上游安装，权重放入 `$HF_CACHE`。
- HuggingFace 模型缓存：代码默认 `HF_HUB_OFFLINE=1` + 本地缓存；国内网络可设
  `HF_ENDPOINT=https://hf-mirror.com` 预下载。

### 路径配置（环境变量，均有默认值，按本机覆盖即可）

| 变量 | 默认值（原始服务器） | 含义 |
|---|---|---|
| `DECEPTION_WORK` | `/mnt/disk3/deception_work` | 实验二工作目录（features/splits/models） |
| `DECEPTION_HOME` | `/home/lijt/deception_work` | venv 与杂项 |
| `RAW_VIDEOS` | `/mnt/disk3/compressed_videos_raw` | 实验二原始视频（17-78 与 1-16 两种布局） |
| `EXP1_OUT` | `/home/lijt/exp1` | 实验一工作目录 |
| `EXP1_DATA` | `/mnt/disk3/experiment_40subjects_faces` | 实验一原始数据 |
| `HF_CACHE` | `/home/lijt/hf_cache` | HF 模型缓存 |

Shell 脚本里对应 `${VAR:-default}` 写法。

## 5. 复现路径（各模块详见子目录 README）

实验二主表（最小链路）：

```bash
# 0) 数据准备（需原始视频与标注，见「数据获取」）
python exp2_interview/build_sample_index.py
python exp2_interview/clean_annotations.py

# 1) 冻结特征提取（GPU，可按卡并行；各脚本用法见文件头 docstring）
bash exp2_interview/extraction/extract_audio.sh          # 音频切片
python exp2_interview/extraction/extract_videomae_segments.py 0
python exp2_interview/extraction/extract_marlin.py 0
python exp2_interview/extraction/extract_hsemotion.py 0
python exp2_interview/extraction/extract_maedfer_dfew.py 0
python exp2_interview/extraction/extract_opensmile.py
python exp2_interview/extraction/extract_pyfeat_au.py
python exp2_interview/extraction/extract_physio_seg.py   # 生理（仅 17-78）
python exp2_interview/extraction/batch_1_16/extract_116_videomae.py 0   # 1-16 布局同理

# 2) 主表探针（v62 口径，输出逐样本折外预测）
python exp2_interview/probes/stats_main_v62.py 0
#    → features/stats_preds/v62_*.npz；对照 results/exp2_interview/v62_model_metrics.csv

# 3) repcv / FiLM / 融合 / AU / 情绪 / 跨布局对照
python exp2_interview/repcv/run_baseline_repcv_v54.py
python exp2_interview/probes/train_aligned_film_v16.py   # FiLMseg n=366
python exp2_interview/analysis/seg_crosslayout.py        # 8 行跨布局片段级对照
```

实验一：

```bash
python exp1_jokergame/build_stage1.py && python exp1_jokergame/build_event_meta.py
python exp1_jokergame/extraction/extract_videomae.py        # 及 _large / hsemotion / openface
python exp1_jokergame/probes/stats_main.py                  # 主表
python exp1_jokergame/probes/fuse_modalities.py             # 融合（VideoMAE-large 纪录 .7414）
python exp1_jokergame/probes/train_aux_tasks.py             # 效价/情绪/AU
python exp1_jokergame/transfer/train_exp1_exp2_transfer.py  # 双向迁移
```

跑完后将输出与 `results/` 下同名 CSV 对比（允许 ±0.001 的浮点噪声）。

## 6. 数据获取

- 原始数据（人脸视频 / 音频 / 生理）因伦理审批与隐私**不公开发布**，学术用途请联系作者申请，
  签署数据使用协议后提供脱敏特征或受限访问。
- 标注与划分：`results/` 内含 `annotations_exp1_v1_401.csv`、`split_fixed.csv`、`split_5fold.csv`、
  `exp1_event_meta.csv` 等非敏感元数据，可直接复用。
- 若无法获得原始数据，可用 `results/` 的参考结果直接对齐论文表格。

## 7. 引用

```bibtex
@misc{deception-benchmark,
  title  = {A Multi-modal Benchmark for Deception and Strategy Recognition
            in Chinese Interviews (with a Joker Game Cross-validation Set)},
  author = {【待补充】},
  year   = {2026},
  note   = {Code and reference results: <repo url>}
}
```

## 8. 许可

代码以 [MIT](LICENSE) 发布；`results/` 数据与文档 CC-BY-4.0；原始受试者数据不在本许可范围内。
