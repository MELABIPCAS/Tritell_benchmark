# TriTell: A Multimodal Dataset and Benchmark for Deception Detection Beyond Truth and Lies

TriTell studies how people convey the same claim with different intentions. The benchmark combines imagined and live interactions in the Joker Game. The two participant groups are independent, even where participant IDs overlap.

[Data card](docs/datacard.md) · [Evaluation protocols](docs/protocol.md) · [Reference results](results/README.md) · [Data access](#6-data-access)

## 1. Dataset and tasks

| | Part A · Imagined interactions | Part B · Live interactions |
|---|---|---|
| Code directory | [exp1_jokergame](exp1_jokergame/) | [exp2_interview](exp2_interview/) |
| Collection year | 2021 | 2025 |
| Participants recruited | 40 | 77 |
| Participants in recognition analyses | 40 | 76 |
| Recognition inputs | 360 samples | 466 clips |
| Annotated events | 401 | 497 |
| Recordings | Photographs and videos without audio tracks | Facial video (30 fps), audio (16 kHz) and finger-clip pulse oximetry |
| Conditions | Photograph, nonspeaking video, speaking video | Speaking, nonspeaking, audio only and a resting baseline |

A recording delay made one Part B participant's facial video unusable. All 77 participants wore a finger-clip pulse oximeter. Clip-level physiological features are available for 366 main-batch clips.

### Communication strategies

Senders convey the claim that a card is safe. Strategy labels follow the assigned goal. The receiver's choice maintains the interaction and does not determine the label.

| Strategy | Code | Actual card | Intended judgment |
|---|---|---|---|
| Honest truth-telling (HTT) | CS | Safe | Safe |
| Deceptive truth-telling (DTT) | ZQ | Safe | Dangerous |
| Falsehood-based deception (FBD) | JQ | Dangerous | Safe |

| Paper | Part B code | Recognition task | Contrast |
|---|---|---|---|
| T1 | T1 | Binary intent | HTT vs. DTT + FBD |
| T2 | T2 | Three strategies | HTT vs. DTT vs. FBD |
| T3 | CSvsZQ | Intent at fixed veracity | HTT vs. DTT |
| T4 | ZQvsJQ | Veracity at fixed deceptive intent | DTT vs. FBD |

Part A result files abbreviate the pairwise contrasts as CvsZ and ZvsJ. See the [protocol](docs/protocol.md) for observation windows, auxiliary tasks, split definitions and superseded analyses.

## 2. Benchmark results

### Part B

Each cell gives the method with the highest observed macro-F1 within that row and task. The first row pools out-of-fold predictions on matched clips. The second reports the mean and standard deviation over 50 test folds on each method's available clips. The rankings are descriptive.

| Evaluation | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| [Five-fold, matched clips](results/exp2_interview/ball_model_metrics.csv) | B1 0.548 | B1 0.400 | B3 0.635 | A2 0.600 |
| [10 × 5-fold, repeated](results/exp2_interview/repcv_final_10x5.csv) | PECL 0.540 ± 0.077 | B3 0.386 ± 0.047 | B3 0.618 ± 0.059 | B3 0.601 ± 0.055 |

- On 366 clips with physiological features, aligned FiLM achieved a five-fold T1 macro-F1 of 0.556 under a separate protocol.
- On 24 matched clips from seven participants, Qwen3-Omni scored 0.374 / 0.267 (T1 / T2) with audio and 0.226 / 0.151 with audiovisual input in zero-shot evaluation. Audiovisual LoRA scored 0.413 / 0.313. Run `python exp2_interview/analysis/check_qwen_matched.py` to check the matched evaluations.
- See [adapted methods](exp2_interview/adapted_methods/) and [six end-to-end methods](exp2_interview/end2end_microexpr/) for training protocols.

### Part A

VideoMAE achieved the highest [five-fold score](results/exp1_jokergame/exp1_main_table_v1ann.csv) on nonspeaking videos for T3 (0.7484). Among [fused predictions](results/exp1_jokergame/exp1_fusion_table.csv), VideoMAE-Large scored highest for T4 (0.7414).

[Cross-collection transfer](results/exp1_jokergame/exp1_transfer_results.csv) yielded T1 / T2 macro-F1 of 0.4961 / 0.3162 from B to A and 0.4104 / 0.1835 from A to B. [Auxiliary results](results/exp1_jokergame/exp1_aux_tasks.csv) cover valence, emotion and action units.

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

The four repeated cross-validation scripts read the [original partitions](exp2_interview/repcv/repcv_partitions.json) from their own directory. See the [Part B instructions](exp2_interview/README.md) for prerequisites and script coverage.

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
python exp1_jokergame/probes/fuse_modalities.py             # fusion (VideoMAE-Large T4 fusion 0.7414)
python exp1_jokergame/probes/train_aux_tasks.py             # valence / emotion / AU
python exp1_jokergame/transfer/train_exp1_exp2_transfer.py  # bidirectional transfer
```

After a run, compare your outputs against the same-named CSVs under `results/`
(tolerate +/-0.001 floating-point noise).

## 6. Data access

- Benchmark code is public. To request access to the TriTell dataset, contact **Xingchen Zhou** at [zhouxingchen@lnu.edu.cn](mailto:zhouxingchen@lnu.edu.cn) and submit a signed data use agreement. Access and redistribution are subject to the agreement.
- For Part A event extraction, set `EXP1_MEDIA_ROOT` to the authorized media directory containing the relative paths in `exp1_event_meta.csv`.
- The Part B zero-shot file contains 255 test predictions and omits training records and free-text responses. The matched evaluations use the intersection of clip IDs across the required conditions.

### Ethics and responsible use

The ethics committee of Liaoning University approved the Part B study (2412PL0201). All Part B participants consented to scientific publication of their identifiable images, videos and voices. Part A reuses data from [Zhou et al. (2023)](https://doi.org/10.1038/s41598-023-43716-4) under the original ethics approval and scientific-use release. TriTell is intended for research on social behavior and computational modeling. It is unsuitable for individual lie detection, surveillance, employment screening or forensic decisions.

## 7. Citation

```bibtex
@misc{tritell2026,
  title     = {TriTell: A Multimodal Dataset and Benchmark for Deception Detection Beyond Truth and Lies},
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
