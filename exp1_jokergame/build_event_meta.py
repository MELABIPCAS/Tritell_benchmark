#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp1 event-level meta construction (v1 full annotations, 401 events)
alignment: annotated events <-> file paths (exp1_seg_meta) <-> frozen splits.
output: /home/lijt/exp1/exp1_event_meta.csv  ends with EXP1_EVENT_META_DONE
"""

import os
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import csv
import pandas as pd

E1 = EXP1_OUT
ann = pd.read_csv(f'{E1}/annotations_exp1.csv', encoding='utf-8-sig')
meta = pd.read_csv(f'{E1}/exp1_seg_meta.csv', encoding='utf-8-sig')

# file path mapping: (subject, strategy, modality) -> file_path
fp = {(int(r.subject_id), r.strategy_code, r.modality): r.file_path
      for _, r in meta.iterrows()}

ann = ann.sort_values(['subject_id', 'strategy_code', 'modality', 'expr_idx']).reset_index(drop=True)
ann['ev_n'] = ann.groupby(['subject_id', 'strategy_code', 'modality']).cumcount() + 1
rows = []
n_miss = 0
for _, r in ann.iterrows():
    key = (int(r.subject_id), r.strategy_code, r.modality)
    path = fp.get(key)
    if path is None:
        n_miss += 1
        continue
    eid = f"{int(r.subject_id)}-{r.strategy_code}-{r.modality}__ev{r.ev_n}"
    rows.append(dict(event_id=eid, subject_id=int(r.subject_id),
                     strategy_code=r.strategy_code, modality=r.modality,
                     expr_idx=r.expr_idx, expr_intensity=r.expr_intensity,
                     au_list=r.au_list, au_intensity=r.au_intensity,
                     gaze_au=r.gaze_au, head_au=r.head_au,
                     valence=r.valence, emotion=r.emotion,
                     t_start=r.t_start, t_end=r.t_end, file_path=path))
em = pd.DataFrame(rows)

fixed = {int(r['subject_id']): r['split'] for r in csv.DictReader(open(f'{E1}/split_exp1_fixed.csv', encoding='utf-8-sig'))}
folds = {int(r['subject_id']): int(r['fold']) for r in csv.DictReader(open(f'{E1}/split_exp1_5fold.csv', encoding='utf-8-sig'))}
em['split'] = em.subject_id.map(fixed)
em['fold'] = em.subject_id.map(folds)

em.to_csv(f'{E1}/exp1_event_meta.csv', index=False, encoding='utf-8-sig')
print('events:', len(em), '| missing file:', n_miss, '| subjects:', em.subject_id.nunique())
print('dynamic with window:', ((em.modality != 'static') & em.t_start.notna()).sum())
print('static events:', (em.modality == 'static').sum())
print(em.groupby(['strategy_code', 'modality']).size().to_string())
print('EXP1_EVENT_META_DONE')
