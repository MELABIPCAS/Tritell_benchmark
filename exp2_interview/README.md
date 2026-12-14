# exp2_interview —— 实验二（访谈）模块

处理顺序（每步用法见脚本文件头 docstring）：

1. `build_sample_index.py`：扫描原始视频（`RAW_VIDEOS`，17-78 与 1-16 两种布局）生成样本索引。
2. `clean_annotations.py`：标注清洗 → `annotations_exp2.csv`。
3. `extraction/`：冻结特征提取（按需 GPU 并行）：
   - 视觉：`extract_videomae_segments.py`（片段级）、`extract_videomae_clips.py`、
     `extract_marlin.py`、`extract_hsemotion.py`、`extract_maedfer.py`、`extract_maedfer_dfew.py`、
     `extract_face_crops.py`（人脸框）、`extract_pyfeat_au.py`（AU，需 py-feat）、
     `extract_marlin_shortcut_controls.py`（捷径对照）
   - 音频：`extract_audio.sh` → `extract_opensmile.py` / `extract_opensmile_statement.py`、
     `extract_wavlm.py`、`extract_speech.py`、`asr_transcribe.py`（ASR 文本）、`cut_statement.py`
   - 生理：`extract_physio.py` / `extract_physio_seg.py`、`rppg.py`（rPPG，仅 17-78）
   - `batch_1_16/`：1-16 布局的同款提取（v62 对齐口径，extract_116_* 系列）
4. `probes/`：浅探针与统计——`stats_main_v62.py`（主表，核心）、`train_aligned_film_v16.py`（FiLMseg n=366）、
   `train_fusion_v6.py`（参数化融合，音频子集）、`train_baselines_v3/v4.py`、
   `train_au_v8b.py`、`train_emotion_v5.py`、`train_dferclip_v21.py`、`train_marlin_v19d.py`、
   `train_acoustic_v17b.py` / `train_acoustic_seg_v17c.py`、`stats_v35/37/40/43/45/47_pair_all.py`、
   `stats_pair_tests_v26.py`（McNemar/Wilcoxon 配对检验）。
5. `repcv/run_baseline_repcv_v54.py`：10×5 重复交叉验证四线（baseline/GenLie/PECL/AFFAKT）。
6. `adapted_methods/`：GenLie（v50a 提取 + v50b 训练）、PECL（v49）、AFFAKT（v51 系列）。
7. `end2end_microexpr/`：端到端微表情六方法（HTNet/STSTNet/BDCNN/MMNet/FGRL/DFER-CLIP，v48 pair 协议；
   `reference_impls/` 为官方参考实现，未改动）。
8. `qwen/`：Qwen3-Omni 零样本（`qwen_zeroshot.py`）、引导式（`qwen_guide_v13.py`）、LoRA SFT（`qwen_sft_lora.py`）。
9. `analysis/`：`seg_crosslayout.py`（跨布局片段级对照，8 行）、`run_in_domain_79.py`（79 段域内基线）、
   `analyze_micro_macro_v60/v61.py`、`analyze_expr_counts_v59.py`、`fusion_ab_v25.py`、
   `separability_v29.py`、`tsne_v27.py` / `tsne_fusion_v30.py`、`emotion_deception_v31.py`、
   `mtl_emotion_v32.py`、`agreement.py`。
10. `figures/`：论文图数据生成（v27/v28/v30、R14/R15、fig1_v3 等）。

参考输出：`results/exp2_interview/`（v62 主表三件套、repcv、跨布局、Qwen、划分文件）。
