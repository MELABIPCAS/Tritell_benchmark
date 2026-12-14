#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp1 stage 1: data organization and alignment
1) scan the three batch directories of experiment_40subjects_faces -> exp1_seg_meta.csv (schema isomorphic to the Exp2 meta)
2) parse exp1_40subjects.xlsx -> annotations_exp1.csv (for window alignment only, no statistics)
3) frozen 40-subject fixed split + 5fold
output directory: /home/lijt/exp1/
"""

import os
EXP1_DATA = os.environ.get("EXP1_DATA", "/mnt/disk3/experiment_40subjects_faces")
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import os, re, csv, random
import pandas as pd

ROOT = EXP1_DATA
OUT = EXP1_OUT
os.makedirs(OUT, exist_ok=True)

BATCH2CODE = {'honest truth-telling': 'CS', 'lie_deception': 'JQ', 'truth_deception': 'ZQ'}
BATCH2COND = {'honest truth-telling': 'C', 'lie_deception': 'J', 'truth_deception': 'Z'}
MOD2DIR = {'dyn_silent': 'D', 'static': 'J', 'dyn_speech': 'S'}
COND_CN = {'C': 'honest truth-telling', 'J': 'falsehood-based deception', 'Z': 'deceptive truth-telling'}
MOD_CN = {'static image': 'static', 'dynamic silent': 'dyn_silent', 'dynamic speaking': 'dyn_speech'}

# ---------- 1) file manifest -> meta ----------
rows = []
for batch, code in BATCH2CODE.items():
    cond = BATCH2COND[batch]
    bdir = os.path.join(ROOT, batch)
    for mod, suffix in MOD2DIR.items():
        d = os.path.join(bdir, f'{cond}{suffix}')
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            m = re.match(rf'0{cond}{suffix}(\d+)_', f)
            if not m:
                continue
            sid = int(m.group(1))
            seg_id = f'{sid}-{code}-{mod}/seg0'
            rows.append(dict(seg_id=seg_id, subject_id=sid, strategy_code=code,
                             modality=mod, t_start=0.0, t_end=-1.0,  # duration backfilled by the extraction script
                             au_list='', emotion='', valence='', expr_intensity='',
                             experiment='exp1_40subjects', file_path=os.path.join(d, f)))
meta = pd.DataFrame(rows).sort_values(['subject_id', 'strategy_code', 'modality'])
meta.to_csv(f'{OUT}/exp1_seg_meta.csv', index=False, encoding='utf-8-sig')
print('meta rows:', len(meta), '| subjects:', meta.subject_id.nunique())
print(meta.groupby(['strategy_code', 'modality']).size().to_string())

# ---------- 2) annotation parsing ----------
xl = pd.ExcelFile(f'{ROOT}/exp1_40subjects.xlsx')
df = xl.parse('Sheet1')
ann = pd.DataFrame(dict(
    subject_id=df['subject_id'].astype(int),
    strategy_code=df['deception_strategy'].map({'honest truth-telling': 'CS', 'falsehood-based deception': 'JQ', 'deceptive truth-telling': 'ZQ'}),
    modality=df['modality'].map(MOD_CN),
    expr_idx=df['expression_index'], expr_intensity=df['expression_intensity_1-5'],
    au_list=df['expression_AU'], au_intensity=df['expression_AU_intensity_(rank_A-E)'],
    gaze_au=df['gaze_AU'], head_au=df['head_turn_AU'],
    valence=df['valence'], emotion=df['emotion'],
    t_start=df['start_frame'], t_end=df['end_frame'], note=df['note']))
ann.to_csv(f'{OUT}/annotations_exp1.csv', index=False, encoding='utf-8-sig')
print('annotation rows:', len(ann), '| annotated subjects:', ann.subject_id.nunique())

# ---------- 3) frozen splits (40 subjects: 6-45) ----------
sids = sorted(meta.subject_id.unique())
rng = random.Random(42)
sh = sids[:]; rng.shuffle(sh)
fixed = {}
fixed.update({s: 'train' for s in sh[:28]})
fixed.update({s: 'val' for s in sh[28:34]})
fixed.update({s: 'test' for s in sh[34:40]})
pd.DataFrame([dict(subject_id=s, split=fixed[s]) for s in sids]).to_csv(
    f'{OUT}/split_exp1_fixed.csv', index=False, encoding='utf-8-sig')
folds = {}
for i, s in enumerate(sh):
    folds[s] = i % 5
pd.DataFrame([dict(subject_id=s, fold=folds[s]) for s in sids]).to_csv(
    f'{OUT}/split_exp1_5fold.csv', index=False, encoding='utf-8-sig')
print('fixed:', {k: list(v).count(k) for k in ['train', 'val', 'test'] for v in [list(fixed.values())]})
print('fold sizes:', [sum(1 for f in folds.values() if f == k) for k in range(5)])
print('EXP1_STAGE1_DONE')
