# exp1_jokergame — Exp1 (Joker Game) module

Data: the independent 2021 Fudan Joker Game experiment, 40 subjects (ids 6-45),
360 recognition samples and 401 annotated events. **Videos are originally silent.**
The statistical analysis was published at doi.org/10.1038/s41598-023-43716-4;
this module covers only intelligent analysis.
Exp1 and Exp2 (interview) **share subject-id ranges but are different people** — the two
datasets must never be split against each other (see `docs/protocol.md` §1).

Processing order:

1. `build_stage1.py`: scan the three batch directories under `EXP1_DATA` ->
   `exp1_seg_meta.csv` (schema isomorphic to the Exp2 meta), and parse the annotation xlsx.
2. `build_event_meta.py`: event-level meta (annotated events <-> file paths <-> frozen splits)
   -> `exp1_event_meta.csv`.
3. `extraction/`:
   - `extract_videomae.py` / `extract_videomae_large.py`: VideoMAE CLS features
     (static images duplicated to 16 frames as pseudo tubes, image-as-video; the log includes
     embedding-norm quality control);
   - `extract_events_videomae.py`: event-level VideoMAE (base/large);
   - `extract_hsemotion.py`: HSEmotion enet_b0 features (360/360);
   - `aggregate_openface.py` / `aggregate_events_openface.py`: OpenFace AU aggregation.
4. `probes/`:
   - `stats_main.py`: main table (88 rows);
   - `fuse_modalities.py`: three-modality fusion (**VideoMAE-Large led fused predictions on T4 with 0.7414. The highest single-presentation five-fold score was 0.7484 for VideoMAE on nonspeaking T3 videos**);
   - `train_hsemotion_probes.py`: HSEmotion feature-family probes (CvsZ .673);
   - `train_aux_tasks.py`: event-level auxiliary tasks E1 valence (.539) / E2 emotion (.534) /
     E3 AU Top8 (micro .652).
5. `transfer/train_exp1_exp2_transfer.py`: Exp1 <-> Exp2 bidirectional transfer
   (T1 .4961/.4104, T2 .3162/.1835).
6. `analysis/`: `analyze_au_emotion.py` (AU/emotion/valence descriptive analysis, 8 CSVs),
   `qwen_zeroshot.py` (Qwen zero-shot, 360/360, binary full-set .533).

Reference outputs: `results/exp1_jokergame/` (including `au_emotion/` 8 descriptive CSVs and
the full annotations `annotations_exp1_v1_401.csv`).
