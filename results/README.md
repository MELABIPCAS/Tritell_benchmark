# results/ — reference result CSVs

Use these files as the single source of truth for paper numbers and as alignment targets
when reproducing. All labels, headers and annotation notes are in English (glossary below).

## exp2_interview/

- `v62_model_metrics.csv` / `v62_pairwise.csv` / `v62_perclass_recall.csv` — main-table trio
  (v62 protocol, subjects 2-78 combined). `ball_*`, `b116_*`, `b1778_*` are the corresponding
  combined / 1-16-layout / 17-78-layout variants.
- `repcv_final_10x5.csv` — 10x5 repeated cross-validation final values
  (baseline / GenLie / PECL / AFFAKT).
- `seg_crosslayout_results.csv` — cross-acquisition-layout segment-level controls (8 rows).
- `qwen_zeroshot_results.csv`, `qwen_sft_preds_matched.csv` — Qwen3-Omni zero-shot / SFT
  predictions. NOTE: the `raw_output` column preserves the models' original (Chinese) raw
  responses verbatim as artifacts; every other column/label is in English.
- `split_fixed.csv`, `split_5fold.csv` — frozen subject-level splits used by all probes.

## exp1_jokergame/

- `exp1_main_table_v1ann.csv` — main table (88 rows, v1 full annotations).
- `exp1_fusion_table.csv` — three-modality fusion (VideoMAE-large fusion ZvsJ 5-fold .7414).
- `exp1_transfer_results.csv` — Exp1 <-> Exp2 bidirectional transfer.
- `exp1_aux_tasks.csv` — event-level auxiliary tasks (E1 valence / E2 emotion / E3 AU Top8).
- `exp1_hsemotion_table.csv` — HSEmotion feature-family probes.
- `exp1_event_meta.csv` — event-level meta (401 events).
- `annotations_exp1_v1_401.csv` — v1 full annotations (401 events; labels and notes translated
  to English).
- `exp1_qwen_zeroshot_results.csv` — Qwen zero-shot on Exp1 (`raw_output` preserved verbatim).
- `au_emotion/` — 8 descriptive CSVs (AU frequency, emotion/valence by strategy, intensity,
  window duration, coverage).

## figures_data/

t-SNE coordinates and separability/emotion-analysis tables backing the paper figures
(v29/v30/v31/v32).

## Label glossary

- Strategies: CS = HTT (honest truth-telling), ZQ = DTT (deceptive truth-telling), JQ = FBD (falsehood-based deception), JX = rest.
- Emotions: neutral / happy / disgust / sad / angry / fearful / surprised / indifferent.
- Valence: positive / neutral / negative.
- Modalities: static / dyn_silent / dyn_speech (Exp1); all / expression / voice / JX (Exp2).
- Configs: S0/S1 single features, A2 visual4, B1 A3+acoustic, B2 A3+physio, B3 A3+acoustic+physio.
