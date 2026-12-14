#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_116_opensmile_v62.py: batch 1-16 segment-level openSMILE eGeMAPSv02 (88d)
input: splits/seg_master_1_16_exp2.csv
audio track: audio16k/video_tracks/1-16/{sid:03d}/{trial}.wav (pre-extracted AVI audio tracks,
      isomorphic to the 17-78 pipeline; when the expression audio track is missing, fall back to the same trial's all track over the same time window,
      logic copied from v17a; segments <0.5s are skipped and counted)
output: appended to features/opensmile_seg.csv (identical column structure; header validated at startup,
      resume by seg_id without rewriting)
usage: python extract_116_opensmile_v62.py
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from pathlib import Path
import numpy as np
import soundfile as sf
import opensmile

WORK = Path(DECEPTION_WORK)
OUT_S = WORK / 'features/opensmile_seg.csv'
AUD = WORK / 'audio16k/video_tracks/1-16'

smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                        feature_level=opensmile.FeatureLevel.Functionals)
FEATS = list(smile.feature_names)
FIELDNAMES = ['seg_id', 'subject_id', 'strategy_code', 'modality'] + FEATS
print(f'features={len(FEATS)}', flush=True)

# header consistency check (against column misalignment)
with open(OUT_S, encoding='utf-8-sig') as f:
    header = f.readline().strip().split(',')
if header != FIELDNAMES:
    print('HEADER_MISMATCH, abort', flush=True)
    print('existing:', header[:6], flush=True)
    sys.exit(1)

# seg_id already exists (resume from checkpoint)
existing = set()
with open(OUT_S, encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        existing.add(r['seg_id'])
print(f'existing rows: {len(existing)}', flush=True)

segs = list(csv.DictReader(open(WORK / 'splits/seg_master_1_16_exp2.csv', encoding='utf-8-sig')))
print(f'target segments: {len(segs)}', flush=True)

n_ok = n_short = n_fail = n_skip = 0
fails = []
fout = open(OUT_S, 'a', newline='', encoding='utf-8')
w = csv.DictWriter(fout, fieldnames=FIELDNAMES)
for i, r in enumerate(segs):
    seg_id = r['seg_id']
    if seg_id in existing:
        n_skip += 1
        continue
    sid, code, sfx = int(r['subject_id']), r['strategy_code'], r['modality']
    t0, t1 = float(r['t_start']), float(r['t_end'])
    if t1 - t0 < 0.5:
        n_short += 1
        print(f'SHORT {seg_id} ({t1 - t0:.2f}s)', flush=True)
        continue
    wav = AUD / f'{sid:03d}' / f'{sid}-{code}-{sfx}.wav'
    if not wav.is_file():
        # expression has no separate audio track: fall back to the same trial's all-track audio over the same time window (same as v17a)
        wav = AUD / f'{sid:03d}' / f'{sid}-{code}-all.wav'
    if not wav.is_file():
        n_fail += 1
        fails.append((seg_id, 'no wav'))
        print(f'FAIL {seg_id}: no wav', flush=True)
        continue
    try:
        y, sr = sf.read(str(wav))
        if y.ndim > 1:
            y = y.mean(axis=1)
        clip = y[int(t0 * sr):int(t1 * sr)].astype(np.float32)
        if len(clip) < int(0.1 * sr):
            raise RuntimeError('empty clip')
        v = smile.process_signal(clip, sr).iloc[0].values.astype(np.float32)
        w.writerow({'seg_id': seg_id, 'subject_id': sid, 'strategy_code': code,
                    'modality': sfx, **dict(zip(FEATS, v))})
        fout.flush()
        n_ok += 1
    except Exception as e:
        n_fail += 1
        fails.append((seg_id, str(e)[:120]))
        print(f'FAIL {seg_id}: {e}', flush=True)
    if (i + 1) % 20 == 0:
        print(f'seg {i + 1}/{len(segs)} ok={n_ok}', flush=True)
fout.close()
print(f'fails: {fails}', flush=True)
print(f'OPENSMILE_116_DONE ok={n_ok} short={n_short} fail={n_fail} already={n_skip}', flush=True)
