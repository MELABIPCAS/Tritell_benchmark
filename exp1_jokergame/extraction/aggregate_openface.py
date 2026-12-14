#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp1 stage 2: OpenFace per-frame csv -> sample-level AU feature vectors
per-sample outputs: mean/max of 17 AU intensities + mean gaze angle + valid-frame ratio + frame count.
corresponding to the 2023 paper's protocol (video max as the main metric, mean as supplementary).
only dynamic modalities (D/S) have OpenFace csv; static images have no csv -> excluded from the AU baseline.
output: /home/lijt/exp1/openface_au_features.csv  ends with EXP1_OPENFACE_DONE
"""

import os
EXP1_DATA = os.environ.get("EXP1_DATA", "/mnt/disk3/experiment_40subjects_faces")
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import os, re, csv
import numpy as np
import pandas as pd

ROOT = EXP1_DATA
OUT = EXP1_OUT
BATCH2CODE = {'honest truth-telling': 'CS', 'lie_deception': 'JQ', 'truth_deception': 'ZQ'}
BATCH2COND = {'honest truth-telling': 'C', 'lie_deception': 'J', 'truth_deception': 'Z'}
AUS = [1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 45]

rows_out = []
n_fail = 0
for batch, code in BATCH2CODE.items():
    cond = BATCH2COND[batch]
    od = os.path.join(ROOT, batch, 'openface')
    if not os.path.isdir(od):
        continue
    for f in sorted(os.listdir(od)):
        if not f.endswith('.csv'):
            continue
        m = re.match(rf'{cond}([DS])(\d+)_', f)
        if not m:
            continue
        mod = 'dyn_silent' if m.group(1) == 'D' else 'dyn_speech'
        sid = int(m.group(2))
        name = f'{sid}-{code}-{mod}__seg0'
        try:
            df = pd.read_csv(os.path.join(od, f), skipinitialspace=True)
            feat = {'name': name, 'n_frames': len(df)}
            if 'success' in df.columns:
                df = df[df['success'] == 1]
            feat['valid_ratio'] = len(df) / max(feat['n_frames'], 1)
            for au in AUS:
                col = f'AU{au:02d}_r'
                if col in df.columns:
                    v = df[col].values.astype(float)
                    feat[f'AU{au}_mean'] = float(np.mean(v))
                    feat[f'AU{au}_max'] = float(np.max(v))
            for g in ['gaze_angle_x', 'gaze_angle_y']:
                if g in df.columns:
                    feat[f'{g}_mean'] = float(np.mean(df[g].values.astype(float)))
            rows_out.append(feat)
        except Exception as e:
            n_fail += 1
            print(f'FAIL {f}: {e}', flush=True)

out_df = pd.DataFrame(rows_out)
out_df.to_csv(f'{OUT}/openface_au_features.csv', index=False, encoding='utf-8-sig')
print(f'rows: {len(out_df)} | fail: {n_fail}')
print(out_df.groupby(out_df['name'].str.extract(r'-(CS|JQ|ZQ)-')[0]).size().to_string())
print('EXP1_OPENFACE_DONE', flush=True)
