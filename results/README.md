# results/ — reference result CSVs

Use these files as the single source of truth for paper numbers and as alignment targets
when reproducing. All labels, headers and annotation notes are in English (glossary below).

## exp2_interview/

- `ball_*` contains the combined-batch results. Use `ball_model_metrics.csv` for the matched five-fold results.
- `b116_*` and `b1778_*` cover the early and main batches, respectively. The legacy `v62_*` files duplicate `b1778_*`.
- `repcv_final_10x5.csv` — 10x5 repeated cross-validation final values
  (baseline / GenLie / PECL / AFFAKT).
- `seg_crosslayout_results.csv` — cross-acquisition-layout segment-level controls (8 rows).
- `qwen_zeroshot_results.csv`, `qwen_sft_preds_matched.csv` — Qwen3-Omni zero-shot / SFT
  predictions. The Part B zero-shot file contains test predictions only. The SFT file retains the original model responses in `raw_output`.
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

- Paper tasks T1 and T2 denote binary intent and three-strategy recognition. T3 corresponds to CvsZ (Part A) or CSvsZQ (Part B). T4 corresponds to ZvsJ or ZQvsJQ, respectively.

- Strategies: CS = HTT (honest truth-telling), ZQ = DTT (deceptive truth-telling), JQ = FBD (falsehood-based deception), JX = rest.
- Emotions: neutral / happy / disgust / sad / angry / fearful / surprised / indifferent.
- Valence: positive / neutral / negative.
- Modalities: static / dyn_silent / dyn_speech (Exp1); all / expression / voice / JX (Exp2).
- Configs: S0/S1 single features, A2 visual4, B1 A3+acoustic, B2 A3+physio, B3 A3+acoustic+physio.
