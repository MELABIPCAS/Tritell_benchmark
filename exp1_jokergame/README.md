# exp1_jokergame —— 实验一（Joker Game）模块

数据：2021 年复旦 Joker Game 独立实验，40 人（6-45 号），401 事件（v1 全量标注）。
**视频原始即无音轨**。统计分析已由 doi.org/10.1038/s41598-023-43716-4 完成，本模块只做智能分析。
与实验二（访谈）**同编号不同人**，两库不可互切（见 `docs/protocol.md` §1）。

处理顺序：

1. `build_stage1.py`：扫描 `EXP1_DATA` 三批目录 → `exp1_seg_meta.csv`（与实验二 meta 同构 schema），
   并解析标注 xlsx 对齐。
2. `build_event_meta.py`：事件级 meta（标注事件 ↔ 文件路径 ↔ 冻结划分）→ `exp1_event_meta.csv`。
3. `extraction/`：
   - `extract_videomae.py` / `extract_videomae_large.py`：VideoMAE CLS 特征
     （静态图片复制铺满 16 帧成伪 tube，image-as-video；日志含 embedding norm 质控）；
   - `extract_events_videomae.py`：事件级 VideoMAE（base/large）；
   - `extract_hsemotion.py`：HSEmotion enet_b0 特征（360/360）；
   - `aggregate_openface.py` / `aggregate_events_openface.py`：OpenFace AU 汇总。
4. `probes/`：
   - `stats_main.py`：主表（88 行）；
   - `fuse_modalities.py`：三模态融合（**VideoMAE-large 融合 ZvsJ 5-fold .7414，实验一纪录**）；
   - `train_hsemotion_probes.py`：HSEmotion 特征族探针（CvsZ .673）；
   - `train_aux_tasks.py`：事件级辅助任务 E1 效价（.539）/ E2 情绪（.534）/ E3 AU Top8（micro .652）。
5. `transfer/train_exp1_exp2_transfer.py`：实验一 ↔ 实验二双向迁移（T1 .4961/.4104，T2 .3162/.1835）。
6. `analysis/`：`analyze_au_emotion.py`（AU·情绪·效价描述分析，8 个 CSV）、
   `qwen_zeroshot.py`（Qwen 零样本，360/360，二分类全量 .533）。

参考输出：`results/exp1_jokergame/`（含 `au_emotion/` 8 个描述统计 CSV 与
`annotations_exp1_v1_401.csv` 全量标注）。
