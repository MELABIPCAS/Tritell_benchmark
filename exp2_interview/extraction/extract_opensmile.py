#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v17a: openSMILE acoustic feature extraction (eGeMAPSv02 functionals, 88d)
A) trial-level: all standalone voice of 1-16 + 17-78 -> features/opensmile_trial.csv
B) segment-level: 553 annotated segments, sliced from the corresponding wav by t_start/t_end -> features/opensmile_seg.csv
   (segments <0.5s are skipped and counted)
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv
import numpy as np
import soundfile as sf
import opensmile
from pathlib import Path

WORK = Path(DECEPTION_WORK)
OUT_T = WORK / 'features/opensmile_trial.csv'
OUT_S = WORK / 'features/opensmile_seg.csv'

smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                        feature_level=opensmile.FeatureLevel.Functionals)
FEATS = list(smile.feature_names)
print(f'features={len(FEATS)}', flush=True)

# ---------- A: trial-level ----------
rows = []
for root in ('1-16', '17-78'):
    base = WORK / 'audio16k/standalone' / root
    if not base.exists():
        continue
    for wav in sorted(base.rglob('*.wav')):
        tag = wav.stem  # {sid}-{code}-voice
        try:
            v = smile.process_file(str(wav)).iloc[0].values.astype(np.float32)
            sid, code = tag.split('-')[:2]
            rows.append({'trial': tag, 'subject_id': sid, 'strategy_code': code,
                         **dict(zip(FEATS, v))})
        except Exception as e:
            print(f'FAIL {tag}: {e}', flush=True)
with open(OUT_T, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=['trial', 'subject_id', 'strategy_code'] + FEATS)
    w.writeheader(); w.writerows(rows)
print(f'trial-level: n={len(rows)} -> {OUT_T}', flush=True)

# ---------- B: segment-level ----------
segs = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))
rows_s, n_short = [], 0
for i, r in enumerate(segs):
    sid, code, sfx = int(r['subject_id']), r['strategy_code'], r['modality']
    t0, t1 = float(r['t_start']), float(r['t_end'])
    if t1 - t0 < 0.5:
        n_short += 1
        continue
    if sfx == 'voice':
        wav = WORK / f'audio16k/standalone/17-78/{sid}/{sid}-{code}-voice/{sid}-{code}-voice.wav'
    else:
        wav = WORK / f'audio16k/video_tracks/17-78/{sid}/{sid}-{code}-{sfx}/{sid}-{code}-{sfx}.wav'
        if not wav.exists():
            # expression videos have no separate audio track: fall back to the same trial's all-track audio over the same time window
            wav = WORK / f'audio16k/video_tracks/17-78/{sid}/{sid}-{code}-all/{sid}-{code}-all.wav'
    if not wav.exists():
        continue
    try:
        y, sr = sf.read(str(wav))
        if y.ndim > 1:
            y = y.mean(axis=1)
        clip = y[int(t0 * sr):int(t1 * sr)].astype(np.float32)
        v = smile.process_signal(clip, sr).iloc[0].values.astype(np.float32)
        rows_s.append({'seg_id': r['seg_id'], 'subject_id': sid, 'strategy_code': code,
                       'modality': sfx, **dict(zip(FEATS, v))})
    except Exception as e:
        print(f'FAIL {r["seg_id"]}: {e}', flush=True)
    if (i + 1) % 100 == 0:
        print(f'seg {i+1}/{len(segs)} rows={len(rows_s)}', flush=True)
with open(OUT_S, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=['seg_id', 'subject_id', 'strategy_code', 'modality'] + FEATS)
    w.writeheader(); w.writerows(rows_s)
print(f'segment-level: n={len(rows_s)} short_skipped={n_short} -> {OUT_S}', flush=True)
print('OPENSMILE_DONE', flush=True)
