#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v12: segment-level physio feature re-slicing (time-axis aligned)
the finger clip txt uses epoch-second timestamps; timestamp.txt maps video frame number -> epoch.
for each annotated segment window [t_start, t_end], slice HR/PPG/SpO2 subsequences and compute statistics,
also report the delta relative to that subject's JX rest mean.
output: features/physio_seg_features.csv
"""

import os
RAW_VIDEOS = os.environ.get("RAW_VIDEOS", "/mnt/disk3/compressed_videos_raw")
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv, math
import numpy as np
from pathlib import Path

WORK = Path(DECEPTION_WORK)
SRC = Path(RAW_VIDEOS + '/17-78')
OUT = WORK / 'features/physio_seg_features.csv'
FPS = 30.0

def load_series(path):
    ts, vs = [], []
    try:
        for line in open(path, encoding='utf-8', errors='ignore'):
            p = line.strip().split()
            if len(p) >= 2:
                try:
                    ts.append(float(p[0])); vs.append(float(p[1]))
                except ValueError:
                    continue
    except FileNotFoundError:
        return None, None
    return np.array(ts), np.array(vs)

def stats(vs):
    if len(vs) == 0:
        return {}
    diffs = np.diff(vs)
    return {'mean': float(np.mean(vs)), 'std': float(np.std(vs)),
            'min': float(np.min(vs)), 'max': float(np.max(vs)),
            'slope': float((vs[-1] - vs[0]) / max(len(vs) - 1, 1)),
            'mean_abs_diff': float(np.mean(np.abs(diffs))) if len(diffs) else 0.0,
            'n_points': len(vs)}

# rest HR (mean over all JX trials, reusing the trial-level feature protocol)
rest_hr = {}
for subj in sorted(p for p in SRC.iterdir() if p.is_dir() and p.name.isdigit()):
    sid = int(subj.name)
    vals = []
    for task in subj.iterdir():
        if f'{sid}-JX' in task.name:
            ts, vs = load_series(task / f'{task.name}-heart_rate.txt')
            if vs is not None and len(vs):
                vals.append(float(np.mean(vs)))
    if vals:
        rest_hr[sid] = sum(vals) / len(vals)

rows = []
segs = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))
n_ok = n_nodata = 0
for r in segs:
    sid, code, sfx = int(r['subject_id']), r['strategy_code'], r['modality']
    t0, t1 = float(r['t_start']), float(r['t_end'])
    task = SRC / str(sid) / f'{sid}-{code}-{sfx}'
    base = task / f'{sid}-{code}-{sfx}'
    ts_map, fr_map = load_series(str(base) + '-timestamp.txt')
    if ts_map is None or len(ts_map) < 2:
        n_nodata += 1
        continue
    f0, f1 = t0 * FPS, t1 * FPS
    # linear interpolation of frame number -> epoch to get the epoch range of the segment window
    e0 = float(np.interp(f0, fr_map, ts_map))
    e1 = float(np.interp(f1, fr_map, ts_map))
    rec = {'seg_id': r['seg_id'], 'subject_id': sid, 'strategy_code': code,
           'modality': sfx, 't_start': t0, 't_end': t1}
    any_data = False
    for sig, fname in (('heart_rate', 'heart_rate'), ('ppg', 'ppg'), ('spo2', 'spo2')):
        ts, vs = load_series(str(base) + f'-{fname}.txt')
        if ts is None or len(ts) == 0:
            continue
        m = (ts >= e0) & (ts <= e1)
        st = stats(vs[m])
        for k, v in st.items():
            rec[f'{sig}_{k}'] = v
        if st:
            any_data = True
    if any_data:
        hr0 = rest_hr.get(sid)
        if hr0 and rec.get('heart_rate_mean') is not None:
            rec['heart_rate_delta_rest'] = rec['heart_rate_mean'] - hr0
        rows.append(rec); n_ok += 1
    else:
        n_nodata += 1

keys = ['seg_id', 'subject_id', 'strategy_code', 'modality', 't_start', 't_end',
        'heart_rate_mean', 'heart_rate_std', 'heart_rate_min', 'heart_rate_max',
        'heart_rate_slope', 'heart_rate_mean_abs_diff', 'heart_rate_n_points',
        'heart_rate_delta_rest',
        'ppg_mean', 'ppg_std', 'ppg_min', 'ppg_max', 'ppg_slope',
        'ppg_mean_abs_diff', 'ppg_n_points',
        'spo2_mean', 'spo2_std', 'spo2_min', 'spo2_max', 'spo2_n_points']
with open(OUT, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=keys, extrasaction='ignore')
    w.writeheader(); w.writerows(rows)
print(f'PHYSIO_SEG_DONE ok={n_ok} nodata={n_nodata} -> {OUT}', flush=True)
