# Experimental protocol and versioning (protocol.md)

> Version: 2026-12-15. This document is the **single source of truth** for the paper
> and for reproduction. Where older documents (v48 and earlier) conflict, this file wins.

## 1. Datasets and batches

### Exp2 (interview, primary dataset, 2025)

- Part B recruited 77 participants and has 497 annotated events and 466 eligible clips from 76 participants.
- The early batch (IDs 2–16) contributes 97 clips and the main batch (IDs 17–78 excluding 76) contributes 369 clips. Both belong to the same experiment. The cross-batch evaluation tests transfer between participant groups.
- Conditions: `all` (dynamic speaking) / `expression` (dynamic silent) / `voice` (audio only) /
  `JX` (rest baseline).
- All 77 participants wore a finger-clip pulse oximeter. Only the main batch yielded clip-level physiological features (366 clips). Of the 466 clips, 464 have automated facial measures, 461 have acoustic features and 362 have all three feature families.
- The Qwen AVP prompts retain the original device wording for reproducibility. The prompts incorrectly describe the finger-clip sensor as wrist-worn. This discrepancy limits interpretation of the AVP results.

### Exp1 (Joker Game, 2021, Fudan)

- 40 participants, 360 samples and 401 annotated events.
- Each task and feature family uses one classifier trained across presentations per split. Fusion averages class probabilities within each participant and assigned strategy before classification. VideoMAE uses a photograph and both videos. OpenFace uses the two videos. This evaluation assumes known grouping across repeated presentations.
- **Videos are originally silent** (there is no "original version with audio"; do not attempt
  to download audio from OSF).
- Modalities: static / dynamic silent / dynamic speaking.
- The statistical analysis was published at doi.org/10.1038/s41598-023-43716-4;
  this repository covers only the intelligent-analysis part (representations + probes + transfer).

### Critical warning: same ids, different people

`exp1_40subjects.xlsx` (Exp1) and Exp2 share subject-id ranges but are different people.
Since v62:
- Exp1 annotations are **no longer** used to segment Exp2 videos;
- every earlier result that aligned the two datasets by subject id
  (including the old 549-segment FiLM and the old transfer protocol) is void.

## 2. Tasks

In Part B, the receiver's choices served only to sustain the interaction. Strategy labels and analyses follow the sender's assigned strategy. Senders received no trial-by-trial outcome feedback before final payment.
Terminology: **HTT** (honest truth-telling) = CS, **DTT** (deceptive truth-telling) = ZQ,
**FBD** (falsehood-based deception) = JQ.

| Task | Definition | Contrast | Classes |
|---|---|---|---|
| T1 | HTT vs (DTT + FBD) | binary intent: honest vs deceptive | 2 |
| T2 | HTT / DTT / FBD | three strategies | 3 |
| T3 (CSvsZQ) | HTT vs DTT | both true: isolates misleading intent | 2 |
| T4 (ZQvsJQ) | DTT vs FBD | both misleading: isolates statement veracity | 2 |
| Emotion | neutral / happy / disgust (auxiliary) | | 3 |

Observation windows used across the pipeline:

- **Trial window**: full recording, including pre-/post-statement context (trial-level features);
- **Facial-event window**: manually annotated event onset/offset (segment-level features);
- **Target-statement window**: word-aligned speech, 50-ms padding at each end
  (statement-window acoustics).

> Exp2 uses three expression classes because of class imbalance (20 disgust clips among 458 eligible clips). Exp1 includes an auxiliary valence task.

## 3. Split protocols

- `fixed`: frozen subject split (`results/exp2_interview/split_fixed.csv`);
- `5fold`: subject-level 5-fold (`split_5fold.csv`) — **main-table default**;
- `LOSO`: leave-one-subject-out (stress test; the physio gain reverses here);
- `repcv 10x5`: 10 repeats of 5-fold (`repcv_final_10x5.csv`), used for final values and paired tests.

The [frozen partitions](../exp2_interview/repcv/repcv_partitions.json) list test IDs for each of five folds in repeats 0–9. The original generator shuffled IDs 17–78 with NumPy `default_rng(9100 + r)` for repeat `r` and assigned every fifth ID starting at index `k` to fold `k`. ID 76 has no recordings. Keeping this unused ID preserves the original assignments for the 61 main-batch participants. Each method uses the available samples for its assigned IDs.

## 4. Naming and version history (selected)

- `v48`: end-to-end six-method pairwise protocol; HTNet ZQvsJQ fixed final value **.569**
  (.577/.687 were erroneous, void).
- `v54`: repcv final version (four lines: baseline / GenLie / PECL / AFFAKT).
- `v62`: Exp2-only main-table protocol after removing the Exp1 misuse;
  Use SEG_META=videomae_seg_meta.csv TAG=ball_ for combined training and SEG_META=videomae_seg_meta_1778.csv TAG=b1778_ for main-batch training. The untagged v62 reference CSVs duplicate the main-batch results.
- `v62f`: v62 correction batch (FiLMseg n=366 etc.; see `probes/*_v16.py`, `*_v6.py` logs).
- The `v46` wristband-flip analysis is void and not included in this repository.

## 5. Reference results

1. In 10 × 5-fold evaluation, PECL had the highest mean T1 macro-F1 (0.540). B3 led T2 (0.386), T3 (0.618) and T4 (0.601). These comparisons describe observed means.
2. On matched clips, the highest pooled five-fold macro-F1 scores were B1 on T1 (0.548) and T2 (0.400), B3 on T3 (0.635) and A2 on T4 (0.600).
3. T2 scored lowest within each of the six matched configurations. Class counts and balance differ across tasks.
4. Qwen3-Omni zero-shot binary macro-F1 on 24 matched Part B clips was .374 for audio and .226 for vision.
   Exp1 (V condition) binary full-set .533.
5. FiLMseg (n=366, v62f) T1 5-fold .556; the parameterized-fusion row (audio subset n=193)
   is a different setup — do not mix.
6. All 8 cross-layout segment-level control rows beat the majority-class prior
   (B1 T1 .684/.436; ZvsJ .585/.472).
7. Transfer from B to A and A to B yielded T1 scores of 0.4961 and 0.4104 and T2 scores of 0.3162 and 0.1835, respectively. In Part A, VideoMAE scored 0.7484 on nonspeaking T3 videos. VideoMAE-Large led fused predictions on T4 (0.7414).
8. Physio gain is protocol-dependent: +1.0 F1 under fixed, ties under 5-fold, reverses under
   LOSO — interpret with caution.
9. Known confounds: segment duration correlates with strategy (ZQ median 3.68s > CS 2.79s);
   expression and strategy had Cramér’s V = 0.195 (458 clips).

## 6. Deprecated list (must not be cited)

- All numbers under the old 549-segment FiLM protocol (including the 183 misused segments);
- HTNet .577 / .687; any pre-v48 fixed values of the six end-to-end methods;
- the v46 wristband-flip conclusions;
- any old table that used Exp1 annotations to segment Exp2
  (including the old "exp1_40subjects" main-benchmark column);
- the "7-class emotion task" for Exp2 (does not exist; see §2).
