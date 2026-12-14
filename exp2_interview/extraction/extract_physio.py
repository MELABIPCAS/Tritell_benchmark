#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Physiological-signal feature extraction: parse heart_rate/ppg/spo2 txt files and compute statistical features per video segment.
output: ~/deception_work/features/physio_features.csv
"""

import os
RAW_VIDEOS = os.environ.get("RAW_VIDEOS", "/mnt/disk3/compressed_videos_raw")
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, re, csv, math
from pathlib import Path

SRC = Path(RAW_VIDEOS + '/17-78')
OUT = Path(DECEPTION_WORK + '/features/physio_features.csv')

def load_series(path):
    """Read 'timestamp value' format, return (times, values)"""
    ts, vs = [], []
    try:
        for line in open(path, encoding='utf-8', errors='ignore'):
            parts = line.strip().split()
            if len(parts) >= 2:
                try:
                    ts.append(float(parts[0])); vs.append(float(parts[1]))
                except ValueError:
                    continue
    except FileNotFoundError:
        return None, None
    return ts, vs

def stats(vs):
    if not vs: return {}
    n = len(vs)
    mean = sum(vs) / n
    var = sum((x - mean) ** 2 for x in vs) / n
    diffs = [vs[i+1] - vs[i] for i in range(n-1)]
    mean_abs_diff = sum(abs(d) for d in diffs) / len(diffs) if diffs else 0.0
    return {'mean': round(mean, 4), 'std': round(math.sqrt(var), 4),
            'min': round(min(vs), 4), 'max': round(max(vs), 4),
            'range': round(max(vs) - min(vs), 4),
            'slope': round((vs[-1] - vs[0]) / max(n - 1, 1), 6),
            'mean_abs_diff': round(mean_abs_diff, 4), 'n_points': n}

rows = []
for subj_dir in sorted(SRC.iterdir()):
    if not subj_dir.is_dir() or not subj_dir.name.isdigit(): continue
    sid = subj_dir.name
    for task_dir in sorted(subj_dir.iterdir()):
        if not task_dir.is_dir(): continue
        m = re.match(r'(\d+)-(CS|JQ|ZQ|JX)-(all|expression|voice)$', task_dir.name)
        if not m: continue
        code, suffix = m.group(2), m.group(3)
        base = task_dir / task_dir.name
        rec = {'subject_id': sid, 'strategy_code': code, 'modality': suffix}
        for sig in ['heart_rate', 'ppg', 'spo2']:
            ts, vs = load_series(f'{base}-{sig}.txt')
            for k, v in stats(vs or []).items():
                rec[f'{sig}_{k}'] = v
        rows.append(rec)

fields = ['subject_id', 'strategy_code', 'modality']
for sig in ['heart_rate', 'ppg', 'spo2']:
    for k in ['mean', 'std', 'min', 'max', 'range', 'slope', 'mean_abs_diff', 'n_points']:
        fields.append(f'{sig}_{k}')
with open(OUT, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
    w.writeheader(); w.writerows(rows)
print(f'PHYSIO_DONE rows={len(rows)} -> {OUT}')
