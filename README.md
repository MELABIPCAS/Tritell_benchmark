# TriTell: A Multimodal Benchmark for Deception Detection Across Three Communication Strategies

Official code and reference results for the TriTell benchmark.
Raw recordings are subject to a data use agreement. See [Data access](#6-data-access).

## 1. Two datasets (important: they do NOT overlap)

| | Exp2 (interview, primary) | Exp1 (Joker Game) |
|---|---|---|
| Collected | 2025 | 2021 (Fudan) |
| Subjects | 76 (ids 2-78; two storage layouts: 17-78 = 61 subjects, 1-16 layout = 15 subjects) | 40 (ids 6-45) |
| Samples | 466 valid clips (497 annotated events) | 360 samples (401 annotated events) |
| Modalities | Video (30 fps), audio (16 kHz) and finger-clip pulse oximetry (main batch only) | Photographs and videos without audio tracks |
| Conditions | all (dynamic speaking) / expression (dynamic silent) / voice (audio only) / JX (rest baseline) | static / dyn_silent / dyn_speech |
| Strategies | CS=HTT (honest truth-telling) / ZQ=DTT (deceptive truth-telling) / JQ=FBD (falsehood-based deception) | same strategy scheme, independently annotated |

> **v62 deprecation notice**: `exp1_40subjects.xlsx` (2021 Fudan Joker Game) and Exp2 share
> subject-id ranges but **are different people**. Since v62, Exp1 annotations are no longer
> used to segment Exp2 videos; every earlier document/result that mixed the two datasets is
> void (see `docs/protocol.md`).

Tasks (strategy labels encode the sender's assigned goal, not the receiver's choice):

- **T1** binary intent: HTT vs (DTT + FBD), i.e. honest vs deceptive (CS vs ZQ+JQ)
- **T2** three strategies: HTT / DTT / FBD (CS / ZQ / JQ)
- **CSvsZQ** = HTT vs DTT — both statements are true; the contrast isolates misleading intent
- **ZQvsJQ** = DTT vs FBD — both are misleading; the contrast isolates statement veracity
- **Emotion** 3-class: neutral / happy / disgust (auxiliary task)

Observation windows used across the pipeline:

- **Trial window**: full recording, including pre-/post-statement context (trial-level features)
- **Facial-event window**: manually annotated event onset/offset (segment-level features)
- **Target-statement window**: word-aligned speech; 50-ms padding at each end
  (statement-window acoustics, `extract_opensmile_statement.py` / `cut_statement.py`)

Split protocols: `fixed` (frozen subject split), `5fold` (subject-level 5-fold — main-table default),
`LOSO` (leave-one-subject-out), `repcv 10x5` (repeated cross-validation).
Split files: `results/exp2_interview/split_*.csv`.

## 2. Key results at a glance (macro F1, subject-level 5-fold, v62 protocol)

Exp2 (subjects 2-78 combined, frozen features + LogReg / shallow probes):

- Main-table best: **B1 (A3+acoustic), T1 .548**; CSvsZQ **B3 .635** (fixed .791);
  repcv B3 CSvsZQ **.618+/-.059** (`results/exp2_interview/repcv_final_10x5.csv`).
- FiLMseg (n=366, v62f protocol): T1 5-fold .556 (`probes/train_aligned_film_v16.py`).
- Qwen3-Omni on 24 matched clips from seven participants (binary / three-strategy macro-F1) scored .374 / .267 with audio alone and .226 / .151 with audiovisual input. Audiovisual LoRA scored .413 / .313. Run `python exp2_interview/analysis/check_qwen_matched.py` to reproduce both matched subsets.
- Adapted methods (GenLie / PECL / AFFAKT): GenLie collapses (balAcc~0.5), PECL only ties on T1,
  AFFAKT lags on all tasks — none beats frozen features + shallow probes.
- End-to-end micro-expression methods (v48, six methods): none beats frozen features + probes;
  HTNet ZQvsJQ fixed **.569** (old values .577/.687 are void).
- T2 (3-strategy) is the hardest task: .38-.40 across configs.

Exp1 (401 events / 40 subjects, `results/exp1_jokergame/`):

- Main table (88 rows): `exp1_main_table_v1ann.csv`;
  **VideoMAE-large fusion, ZvsJ 5-fold .7414** is the Exp1 record.
- Bidirectional transfer (Exp1 <-> Exp2): T1 .4961 / .4104, T2 .3162 / .1835 (`exp1_transfer_results.csv`).
- Event-level auxiliary tasks (`exp1_aux_tasks.csv`): valence .539, emotion .534, AU Top8 micro .652.

> Use the CSVs under `results/` as the single source of truth for paper numbers;
> the protocol/void-history is documented in `docs/protocol.md`.

## 3. Repository layout

```
deception-benchmark/
├── README.md  LICENSE  requirements.txt
├── docs/
│   ├── protocol.md        # experimental protocol, naming, and deprecation list
│   └── datacard.md        # Exp2 data card (v62 final)
├── exp2_interview/        # Exp2 (interview) full pipeline
│   ├── build_sample_index.py  clean_annotations.py
│   ├── extraction/        # frozen feature extraction (VideoMAE/MARLIN/HSEmotion/MAE-DFER/AU/openSMILE/rPPG...)
│   │   └── batch_1_16/    # same extraction for the 1-16 layout (v62-aligned)
│   ├── probes/            # shallow probes: main table / FiLM / fusion / AU / emotion / stats
│   ├── repcv/             # 10x5 repeated cross-validation
│   ├── adapted_methods/   # GenLie / PECL / AFFAKT
│   ├── end2end_microexpr/ # six end-to-end micro-expression methods (with reference_impls/)
│   ├── qwen/              # Qwen3-Omni zero-shot / LoRA SFT
│   ├── analysis/          # cross-layout controls, micro/macro expressions, t-SNE, emotion-deception coupling...
│   └── figures/           # paper figure data generation
├── exp1_jokergame/        # Exp1 (Joker Game) full pipeline
│   ├── build_stage1.py  build_event_meta.py
│   ├── extraction/        # VideoMAE(base/large)/HSEmotion/OpenFace AU
│   ├── probes/            # main table, fusion, auxiliary tasks (valence/emotion/AU)
│   ├── transfer/          # Exp1 <-> Exp2 bidirectional transfer
│   └── analysis/          # AU/emotion/valence descriptive analysis, Qwen zero-shot
└── results/               # reference result CSVs (for reproduction alignment)
```

## 4. Environment

- Python >= 3.10, CUDA >= 12 (GPU required for feature extraction and end-to-end training; probes run on CPU).
- `pip install -r requirements.txt`
- Two exceptions (install from source, see their upstream READMEs):
  - **py-feat** (AU detection): `pip install py-feat`
  - **MARLIN** (face self-supervised representation): clone
    [ControlNet/MARLIN](https://github.com/ControlNet/MARLIN), place weights under `$HF_CACHE`.
- HuggingFace cache: the code defaults to `HF_HUB_OFFLINE=1` with a local cache; if huggingface.co
  is unreachable, set `HF_ENDPOINT=https://hf-mirror.com` to pre-download.

### Path configuration (environment variables; defaults point to the original server)

| Variable | Default (original server) | Meaning |
|---|---|---|
| `DECEPTION_WORK` | `/mnt/disk3/deception_work` | Exp2 working directory (features/splits/models) |
| `DECEPTION_HOME` | `/home/lijt/deception_work` | venv and misc |
| `RAW_VIDEOS` | `/mnt/disk3/compressed_videos_raw` | Exp2 raw videos (17-78 and 1-16 layouts) |
| `EXP1_OUT` | `/home/lijt/exp1` | Exp1 working directory |
| `EXP1_DATA` | `/mnt/disk3/experiment_40subjects_faces` | Exp1 raw data |
| `HF_CACHE` | `/home/lijt/hf_cache` | HuggingFace model cache |
| `BENCH_WORK` | `.` | workspace used by figure scripts |
| `BENCH_FIGS` | `figures` | figure output directory |

Shell scripts use the `${VAR:-default}` form.

## 5. Reproduction (see module READMEs for details)

Exp2 main table (minimal path):

```bash
# 0) data preparation (requires raw videos + annotations, see Data access)
python exp2_interview/build_sample_index.py
python exp2_interview/clean_annotations.py

# 1) frozen feature extraction (GPU; per-script usage in each file's docstring)
bash exp2_interview/extraction/extract_audio.sh          # audio slicing
python exp2_interview/extraction/extract_videomae_segments.py 0
python exp2_interview/extraction/extract_marlin.py 0
python exp2_interview/extraction/extract_hsemotion.py 0
python exp2_interview/extraction/extract_maedfer_dfew.py 0
python exp2_interview/extraction/extract_opensmile.py
python exp2_interview/extraction/extract_pyfeat_au.py
python exp2_interview/extraction/extract_physio_seg.py   # physio (17-78 only)
python exp2_interview/extraction/batch_1_16/extract_116_videomae.py 0   # same for the 1-16 layout

# 2) Place both manifests under $DECEPTION_WORK/features. Use 466 and 369 rows respectively.
SEG_META=videomae_seg_meta.csv TAG=ball_ python exp2_interview/probes/stats_main_v62.py 0
SEG_META=videomae_seg_meta_1778.csv TAG=b1778_ python exp2_interview/probes/stats_main_v62.py 0
# Compare pooled out-of-fold scores on matched clips with ball_model_metrics.csv
# and b1778_model_metrics.csv, respectively. Legacy v62_* CSVs duplicate b1778_*.
# Console fold means use available samples and differ from pooled scores.

# 3) repcv / FiLM / cross-layout controls
python exp2_interview/repcv/run_baseline_repcv_v54.py
python exp2_interview/probes/train_aligned_film_v16.py   # FiLMseg n=366
python exp2_interview/analysis/seg_crosslayout.py        # 8-row cross-layout segment-level control
```

Exp1:

```bash
python exp1_jokergame/build_stage1.py && python exp1_jokergame/build_event_meta.py
python exp1_jokergame/extraction/extract_videomae.py        # also _large / hsemotion / openface
python exp1_jokergame/probes/stats_main.py                  # main table
python exp1_jokergame/probes/fuse_modalities.py             # fusion (VideoMAE-large record .7414)
python exp1_jokergame/probes/train_aux_tasks.py             # valence / emotion / AU
python exp1_jokergame/transfer/train_exp1_exp2_transfer.py  # bidirectional transfer
```

After a run, compare your outputs against the same-named CSVs under `results/`
(tolerate +/-0.001 floating-point noise).

## 6. Data access

- Benchmark code is public. To request recordings for research, contact the authors and submit a signed data use agreement. Access and redistribution are subject to the agreement.
- For Part A event extraction, set `EXP1_MEDIA_ROOT` to the authorized media directory containing the relative paths in `exp1_event_meta.csv`.
- The Part B zero-shot file contains 255 test predictions and omits training records and free-text responses. The matched evaluations use the intersection of clip IDs across the required conditions.

## 7. Citation

```bibtex
@misc{tritell2026,
  title     = {TriTell: A Multimodal Benchmark for Deception Detection
               Across Three Communication Strategies},
  author    = {Zhou, Xingchen and Li, Jingting and Qian, Yu and Wang, Su-Jing},
  howpublished = {GitHub repository},
  url       = {https://github.com/MELABIPCAS/Tritell_benchmark},
  year      = {2026}
}
```

Affiliations: ¹ Liaoning Key Laboratory of Psychological Testing and Behavior Analysis,
Liaoning University; ² State Key Laboratory of Cognitive Science and Mental Health,
Institute of Psychology, Chinese Academy of Sciences; ³ Department of Psychology,
University of the Chinese Academy of Sciences. Corresponding author: Jingting Li.

## 8. License

Code is released under [MIT](LICENSE); reference results and docs under CC-BY-4.0.
Raw subject data are not covered by either license.
