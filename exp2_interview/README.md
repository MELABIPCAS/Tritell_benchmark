# exp2_interview — Exp2 (interview) module

Processing order (usage in each script's header docstring):

1. `build_sample_index.py`: scan raw videos (`RAW_VIDEOS`, 17-78 and 1-16 layouts) and build the sample index.
2. `clean_annotations.py`: annotation cleaning -> `annotations_exp2.csv`.
3. `extraction/`: frozen feature extraction (GPU-parallel as needed):
   - Visual: `extract_videomae_segments.py` (segment-level), `extract_videomae_clips.py`,
     `extract_marlin.py`, `extract_hsemotion.py`, `extract_maedfer.py`, `extract_maedfer_dfew.py`,
     `extract_face_crops.py` (face crops), `extract_pyfeat_au.py` (AU, needs py-feat),
     `extract_marlin_shortcut_controls.py` (shortcut controls)
   - Audio: `extract_audio.sh` -> `extract_opensmile.py` / `extract_opensmile_statement.py`,
     `extract_wavlm.py`, `extract_speech.py`, `asr_transcribe.py` (ASR text), `cut_statement.py`
   - Physio: `extract_physio.py` / `extract_physio_seg.py`, `rppg.py` (rPPG, 17-78 only)
   - `batch_1_16/`: the same extraction for the 1-16 layout (v62-aligned, extract_116_* series)
4. `probes/`: shallow probes and statistics — `stats_main_v62.py` (main table, core),
   `train_aligned_film_v16.py` (FiLMseg n=366), `train_fusion_v6.py` (parameterized fusion, audio subset),
   `train_baselines_v3/v4.py`, `train_au_v8b.py`, `train_emotion_v5.py`, `train_dferclip_v21.py`,
   `train_marlin_v19d.py`, `train_acoustic_v17b.py` / `train_acoustic_seg_v17c.py`,
   `stats_v35/37/40/43/45/47_pair_all.py`, `stats_pair_tests_v26.py` (McNemar/Wilcoxon paired tests).
5. [Repeated cross-validation](repcv/) uses the [frozen partitions](repcv/repcv_partitions.json) for all four entry points. See the [split definitions](../docs/protocol.md#3-split-protocols).
   - `run_baseline_repcv_v54.py` evaluates the frozen-feature baselines. Set `DECEPTION_WORK` to the directory containing the prepared features. Outputs default to `$DECEPTION_WORK/repcv_baselines`. Set `REPCV_BASELINE_OUT` to override this directory.
   - `train_genlie_repcv_v52.py`, `train_pecl_repcv_v53.py` and `train_affakt_repcv_v57.py` load the corresponding [training modules](adapted_methods/) from this checkout. Configure the original server paths for features, checkpoints, external dependencies and outputs in those modules and scripts before training.
   - The PECL verification script covers T2 only. The [reported results](../results/exp2_interview/repcv_final_10x5.csv) include all four tasks.
6. `adapted_methods/`: GenLie (v50a extraction + v50b training), PECL (v49), AFFAKT (v51 series).
7. `end2end_microexpr/`: six end-to-end micro-expression methods (HTNet/STSTNet/BDCNN/MMNet/FGRL/DFER-CLIP,
   v48 pairwise protocol; `reference_impls/` holds the untouched official reference implementations).
8. `qwen/`: Qwen3-Omni zero-shot (`qwen_zeroshot.py`), guided (`qwen_guide_v13.py`),
   LoRA SFT (`qwen_sft_lora.py`).
9. `analysis/`: `seg_crosslayout.py` (cross-layout segment-level controls, 8 rows),
   `run_in_domain_79.py` (79-segment in-domain baseline), `analyze_micro_macro_v60/v61.py`,
   `analyze_expr_counts_v59.py`, `fusion_ab_v25.py`, `separability_v29.py`,
   `tsne_v27.py` / `tsne_fusion_v30.py`, `emotion_deception_v31.py`, `mtl_emotion_v32.py`,
   `agreement.py`.
10. `figures/`: paper figure data generation (v27/v28/v30, R14/R15, fig1_v3, etc.).

Reference outputs: `results/exp2_interview/` (v62 main-table trio, repcv, cross-layout, Qwen, split files).
