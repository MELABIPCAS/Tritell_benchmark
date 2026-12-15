# TriTell data card — Part B (Exp2)

## Overview

- **Scale**. Part B recruited 77 participants (IDs 1–78 excluding 76). A recording delay made participant 1's facial video unusable. The 76 participants in the recognition analyses contributed 466 clips from 497 annotated events. The early batch comprises 15 participants and 97 clips, and the main batch comprises 61 participants and 369 clips.
- **Modalities**. Video (30 fps), audio (16 kHz) and finger-clip pulse oximetry (CONTEC CMS50E). All 77 participants wore the sensor. Automatic facial measures are available for 464 clips and acoustic features for 461. Only the main batch provides clip-level physiological features (366 clips). The three-way intersection contains 362 clips.
- **Conditions**: dynamic speaking `all` / dynamic silent `expression` / audio-only `voice` /
  rest baseline `JX`.
- **Tasks**: T1 binary intent (HTT vs DTT+FBD) connecting to prior work; T2 three strategies
  (HTT/DTT/FBD = CS/ZQ/JQ) probing strategy separability; pairwise contrasts T3 HTT vs DTT
  (both true: misleading intent) and T4 DTT vs FBD (both misleading: statement veracity);
  emotion 3-class (neutral/happy/disgust). Labels encode the sender's assigned goal.
- The early and main batches belong to the same experiment. Cross-batch evaluation measures transfer between participant groups and cannot isolate device effects.
- **v62 deprecation**: `exp1_40subjects.xlsx` belongs to the independent 2021 Fudan Joker Game
  experiment (40 subjects, ids 6-45) — same id range, different people. Since v62 it is no longer
  used to split/annotate Exp2 videos; all related old results are void.

## Annotation

- Two trained coders jointly reviewed eligible Part B clips and resolved disagreements before entering each event. This produced one consensus annotation per event. Strategy labels follow the experimental instructions. Independent agreement estimates for Part A do not apply to Part B.
- Two out-of-range segments (43-CS-expression/seg1, 72-ZQ-all/seg1) are registered in the sample manifest.

## Known confounds and limitations

- Segment duration correlates with strategy (ZQ median 3.68s > CS 2.79s, within-subject p<1e-4) —
  the duration baseline is quantified (T2 F1 0.33, above the class prior 0.17).
- Among 458 clips labeled neutral, happy or disgust, the association with assigned strategy was modest (Cramér’s V = 0.195). The FBD group comprised 91 neutral, 56 happy and 9 disgust clips. Only 20 clips overall were labeled disgust.
- The contribution of physiological features varied across evaluation protocols.

## Ethics and release

- The ethics committee of Liaoning University approved the study (2412PL0201). To request access to the TriTell dataset, contact **Xingchen Zhou** at [zhouxingchen@lnu.edu.cn](mailto:zhouxingchen@lnu.edu.cn) and submit a signed data use agreement.
