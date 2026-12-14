#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp1 full-annotation (401 events / 40 subjects) descriptive analysis of AU, emotion, and valence
input: /home/lijt/exp1/annotations_exp1.csv (v1 full)
output: 6 CSVs under /home/lijt/exp1/au_emotion_v1/ + console summary
"""

import os
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import os, re
import pandas as pd
import numpy as np

E1 = EXP1_OUT
OUT = os.path.join(E1, 'au_emotion_v1')
os.makedirs(OUT, exist_ok=True)

ann = pd.read_csv(f'{E1}/annotations_exp1.csv', encoding='utf-8-sig')
ann['subject_id'] = ann['subject_id'].astype(int)
STRAT = {'CS': 'honest truth-telling', 'JQ': 'falsehood-based deception', 'ZQ': 'deceptive truth-telling'}
MOD = {'static': 'static image', 'dyn_silent': 'dynamic silent', 'dyn_speech': 'dynamic speaking'}

def split_au(s):
    if pd.isna(s): return []
    return [x.strip() for x in re.split(r'[、,，;；\s]+', str(s)) if x.strip()]

INT_MAP = {'A':1,'B':2,'C':3,'D':4,'E':5}
def parse_au_intensity(s):
    """'24C、5B、6B、12B' -> {24:3, 5:2, 6:2, 12:2}"""
    out = {}
    if pd.isna(s): return out
    for tok in re.split(r'[、,，;；\s]+', str(s)):
        m = re.match(r'^(\d+)([A-Ea-e])$', tok.strip())
        if m: out[int(m.group(1))] = INT_MAP[m.group(2).upper()]
    return out

# ---------- 1) event counts strategy x modality ----------
ct = ann.groupby(['strategy_code','modality']).size().unstack(fill_value=0)
ct['total'] = ct.sum(axis=1)
ct.to_csv(f'{OUT}/events_by_strategy_modality.csv', encoding='utf-8-sig')

# ---------- 2) emotion category x strategy ----------
em = ann.groupby(['strategy_code','emotion'], dropna=False).size().unstack(fill_value=0)
em_pct = (em.T / em.sum(axis=1)).T.round(4)
em.to_csv(f'{OUT}/emotion_by_strategy.csv', encoding='utf-8-sig')
em_pct.to_csv(f'{OUT}/emotion_by_strategy_pct.csv', encoding='utf-8-sig')

# ---------- 3) valence x strategy ----------
va = ann.groupby(['strategy_code','valence'], dropna=False).size().unstack(fill_value=0)
va.to_csv(f'{OUT}/valence_by_strategy.csv', encoding='utf-8-sig')

# ---------- 4) AU frequency and mean intensity (expression/gaze/head-turn) ----------
rows = []
for strat in ['CS','JQ','ZQ']:
    sub = ann[ann.strategy_code==strat]
    n = len(sub)
    au_cnt, au_int_sum = {}, {}
    gaze_cnt, head_cnt = {}, {}
    for _, r in sub.iterrows():
        ints = parse_au_intensity(r['au_intensity'])
        for au in split_au(r['au_list']):
            au = int(au) if au.isdigit() else au
            au_cnt[au] = au_cnt.get(au,0)+1
            if au in ints:
                au_int_sum.setdefault(au,[]).append(ints[au])
        for au in split_au(r['gaze_au']):
            gaze_cnt[au] = gaze_cnt.get(au,0)+1
        for au in split_au(r['head_au']):
            head_cnt[au] = head_cnt.get(au,0)+1
    for au,c in sorted(au_cnt.items(), key=lambda x:-x[1]):
        rows.append(dict(strategy=strat, au_type='expression', au=au, count=c,
                         rate=round(c/n,4),
                         mean_intensity=round(float(np.mean(au_int_sum[au])),3) if au in au_int_sum else np.nan))
    for au,c in sorted(gaze_cnt.items(), key=lambda x:-x[1]):
        rows.append(dict(strategy=strat, au_type='gaze', au=au, count=c, rate=round(c/n,4), mean_intensity=np.nan))
    for au,c in sorted(head_cnt.items(), key=lambda x:-x[1]):
        rows.append(dict(strategy=strat, au_type='head', au=au, count=c, rate=round(c/n,4), mean_intensity=np.nan))
audf = pd.DataFrame(rows)
audf.to_csv(f'{OUT}/au_freq_by_strategy.csv', index=False, encoding='utf-8-sig')

# ---------- 5) window duration and expression intensity ----------
dyn = ann[ann.modality!='static'].copy()
dyn['dur'] = dyn['t_end'] - dyn['t_start']
dur = dyn.groupby(['strategy_code','modality'])['dur'].agg(['count','mean','std','min','max']).round(3)
dur.to_csv(f'{OUT}/window_duration_by_strategy_modality.csv', encoding='utf-8-sig')
inten = ann.groupby('strategy_code')['expr_intensity'].agg(['count','mean','std']).round(3)
inten.to_csv(f'{OUT}/expr_intensity_by_strategy.csv', encoding='utf-8-sig')

# ---------- 6) per-subject event coverage ----------
persub = ann.groupby('subject_id').size().rename('events').reset_index()
persub.to_csv(f'{OUT}/events_per_subject.csv', index=False, encoding='utf-8-sig')

# ---------- Summary ----------
print('=== event counts strategy x modality ===');  print(ct.to_string())
print('\n=== emotion category x strategy (row %) ===');  print(em_pct.to_string())
print('\n=== valence x strategy ===');  print(va.to_string())
print('\n=== Top8 expression AUs by strategy (count/rate/mean_intensity) ===')
for s in ['CS','JQ','ZQ']:
    top = audf[(audf.strategy==s)&(audf.au_type=='expression')].head(8)
    print(s, ':', ', '.join(f"AU{r.au}({r.count},{r.rate:.2f},{r.mean_intensity:.1f})" if pd.notna(r.mean_intensity) else f"AU{r.au}({r.count},{r.rate:.2f})" for _,r in top.iterrows()))
print('\n=== gaze/head-turn AU occurrence ===')
for s in ['CS','JQ','ZQ']:
    g = audf[(audf.strategy==s)&(audf.au_type=='gaze')]
    h = audf[(audf.strategy==s)&(audf.au_type=='head')]
    print(s, 'gaze:', dict(zip(g.au, g['count'])), '| head:', dict(zip(h.au, h['count'])))
print('\n=== dynamic window duration (seconds) ===');  print(dur.to_string())
print('\n=== expression intensity 1-5 ===');  print(inten.to_string())
print('\n=== subject coverage ===')
print('40 subjects, events per person min/mean/max: %d/%.1f/%d' % (persub.events.min(), persub.events.mean(), persub.events.max()))
print('EXP1_AU_EMOTION_DONE')
