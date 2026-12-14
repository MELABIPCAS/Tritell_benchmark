# Experimental protocol and versioning (protocol.md)

> Version: 2026-12-14. This document is the **single source of truth** for the paper
> and for reproduction. Where older documents (v48 and earlier) conflict, this file wins.

## 1. Datasets and batches

### Exp2 (interview, primary dataset, 2025)

- 76 valid subjects (ids 2-78; id 1 has no split assignment, id 76 has no valid segments),
  466 valid segments, 497 annotated events.
- **Two storage layouts (one experiment, not two)**:
  - `17-78` layout: 61 subjects, 369 segments, with wristband physio (PPG/HR/SpO2) and audio;
  - `1-16` layout: 15 subjects (ids 2-16), 97 segments, flat AVI files, no wristband physio.
  - Since v62 they are merged into the 2-78 full set; the cross-layout control
    (`analysis/seg_crosslayout.py`) is device/session-generalization evidence **within the same
    experiment**, not an independent pilot batch.
- Conditions: `all` (dynamic speaking) / `expression` (dynamic silent) / `voice` (audio only) /
  `JX` (rest baseline).
- Wristband physio exists only for 17-78: the valid input for FiLM-related experiments is
  **366 segments** (of the old 549 segments, 183 used the wrong Exp1 annotation windows and were removed).

### Exp1 (Joker Game, 2021, Fudan)

- 40 subjects (ids 6-45), 401 events (v1 full annotations, `annotations_exp1_v1_401.csv`).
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

Strategy labels encode the sender's assigned goal, not the receiver's choice.
Terminology: **HTT** (honest truth-telling) = CS, **DTT** (deceptive truth-telling) = ZQ,
**FBD** (falsehood-based deception) = JQ.

| Task | Definition | Contrast | Classes |
|---|---|---|---|
| T1 | HTT vs (DTT + FBD) | binary intent: honest vs deceptive | 2 |
| T2 | HTT / DTT / FBD | three strategies | 3 |
| CSvsZQ | HTT vs DTT | both true: isolates misleading intent | 2 |
| ZQvsJQ | DTT vs FBD | both misleading: isolates statement veracity | 2 |
| Emotion | neutral / happy / disgust (auxiliary) | | 3 |

Observation windows used across the pipeline:

- **Trial window**: full recording, including pre-/post-statement context (trial-level features);
- **Facial-event window**: manually annotated event onset/offset (segment-level features);
- **Target-statement window**: word-aligned speech, 50-ms padding at each end
  (statement-window acoustics).

> The Exp2 emotion task is 3-class, not 7-class: annotations were collected by valence/category,
> and disgust has only 41 samples, so 7-class is not supportable. Valence classification is an
> Exp1 auxiliary task (`train_aux_tasks.py`, E1).

## 3. Split protocols

- `fixed`: frozen subject split (`results/exp2_interview/split_fixed.csv`);
- `5fold`: subject-level 5-fold (`split_5fold.csv`) — **main-table default**;
- `LOSO`: leave-one-subject-out (stress test; the physio gain reverses here);
- `repcv 10x5`: 10 repeats of 5-fold (`repcv_final_10x5.csv`), used for final values and paired tests.

## 4. Naming and version history (selected)

- `v48`: end-to-end six-method pairwise protocol; HTNet ZQvsJQ fixed final value **.569**
  (.577/.687 were erroneous, void).
- `v54`: repcv final version (four lines: baseline / GenLie / PECL / AFFAKT).
- `v62`: Exp2-only main-table protocol after removing the Exp1 misuse;
  `stats_main_v62.py` writes with the `v62_` prefix.
- `v62f`: v62 correction batch (FiLMseg n=366 etc.; see `probes/*_v16.py`, `*_v6.py` logs).
- The `v46` wristband-flip analysis is void and not included in this repository.

## 5. Verified conclusions (citable in the paper)

1. Frozen large representations + shallow probes >= adapted methods (GenLie/PECL/AFFAKT)
   >= end-to-end micro-expression methods.
2. Main-table best: B1 (A3+acoustic) T1 5-fold .548; CSvsZQ B3 .635 (fixed .791);
   repcv B3 CSvsZQ .618+/-.059.
3. T2 (3-strategy) is the hardest: .38-.40 across configs.
4. Qwen3-Omni zero-shot: audio condition test .554 (best), video-only .292;
   Exp1 (V condition) binary full-set .533.
5. FiLMseg (n=366, v62f) T1 5-fold .556; the parameterized-fusion row (audio subset n=193)
   is a different setup — do not mix.
6. All 8 cross-layout segment-level control rows beat the majority-class prior
   (B1 T1 .684/.436; ZvsJ .585/.472).
7. Exp1 bidirectional transfer: T1 .4961/.4104, T2 .3162/.1835;
   VideoMAE-large fusion ZvsJ 5-fold .7414 (Exp1 record).
8. Physio gain is protocol-dependent: +1.0 F1 under fixed, ties under 5-fold, reverses under
   LOSO — interpret with caution.
9. Known confounds: segment duration correlates with strategy (ZQ median 3.68s > CS 2.79s);
   emotion-strategy coupling Cramér V=0.236.

## 6. Deprecated list (must not be cited)

- All numbers under the old 549-segment FiLM protocol (including the 183 misused segments);
- HTNet .577 / .687; any pre-v48 fixed values of the six end-to-end methods;
- the v46 wristband-flip conclusions;
- any old table that used Exp1 annotations to segment Exp2
  (including the old "exp1_40subjects" main-benchmark column);
- the "7-class emotion task" for Exp2 (does not exist; see §2).
