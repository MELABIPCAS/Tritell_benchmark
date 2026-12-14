# Data card — Chinese three-strategy deception dataset (Exp2, 76 subjects)

> Version: 2026-12-09 (v62 final protocol)

## Overview

- **Scale**: 78 recorded subjects -> **76 valid** (ids 2-78; id 1 has no split, id 76 has no
  valid segments) -> the v62 analysis base has **466 segments / 76 subjects**, stored in two
  batches: **17-78 (61 subjects, 369 segments)** and **1-16 (15 subjects, 97 segments)**.
  Event-level annotations: **497 events** (`annotations_exp2.csv`); 367 segments have wristband
  physio (17-78 only), 464 have usable audio, 362 have all three modalities (common-subset protocol).
- **Modalities**: synchronized video (30fps) + audio (16kHz) + wristband physio (PPG/HR/SpO2,
  17-78 only).
- **Conditions**: dynamic speaking `all` / dynamic silent `expression` / audio-only `voice` /
  rest baseline `JX`.
- **Tasks**: T1 binary intent (HTT vs DTT+FBD) connecting to prior work; T2 three strategies
  (HTT/DTT/FBD = CS/ZQ/JQ) probing strategy separability; pairwise contrasts HTT vs DTT
  (both true: misleading intent) and DTT vs FBD (both misleading: statement veracity);
  emotion 3-class (neutral/happy/disgust). Labels encode the sender's assigned goal.
- **Position of 1-16 (v62 correction)**: 1-16 is not an independent pilot batch; it is
  **another acquisition/storage layout of the same Exp2 subjects (ids 2-16)** (flat AVI, no
  wristband physio). It is merged with 17-78 into the 2-78 full set; cross-layout controls are
  device/session-generalization evidence within the same experiment.
- **v62 deprecation**: `exp1_40subjects.xlsx` belongs to the independent 2021 Fudan Joker Game
  experiment (40 subjects, ids 6-45) — same id range, different people. Since v62 it is no longer
  used to split/annotate Exp2 videos; all related old results are void.

## Annotation

- This dataset (Exp2, 2025) was annotated by dividing segments among annotators followed by a
  merged adjudication. Strategy labels come from the experimental instructions (directory naming);
  annotators are **not blind** to strategy. v62 note: the "Exp1 annotations" consulted in earlier
  years (dual annotation + adjudication; emotion kappa=0.377, AU12 positive agreement 0.82) belong
  to the independent 2021 Fudan Joker Game (40 subjects) and do not apply to this dataset.
- Two out-of-range segments (43-CS-expression/seg1, 72-ZQ-all/seg1) are registered in the sample manifest.

## Known confounds and limitations

- Segment duration correlates with strategy (ZQ median 3.68s > CS 2.79s, within-subject p<1e-4) —
  the duration baseline is quantified (T2 F1 0.33, above the class prior 0.17).
- Emotion-strategy coupling (Cramér V=0.236): ZQ is mostly "happy", JQ mostly "disgust".
- The physio-probe gain is +1.0 F1 under the fixed protocol, ties under 5-fold, and reverses under
  LOSO — protocol-dependent, interpret with caution.
- The disgust class has only 41 samples; the emotion task is limited to 3 classes.

## Ethics and release

- Ethics approval: 【TBD】; per-modality release scope is documented in the release checklist.
