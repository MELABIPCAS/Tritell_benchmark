#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp1 event-level OpenFace window aggregation (277 dynamic events)
window [t_start, t_end] seconds -> filter frames by the OpenFace timestamp column -> 17 AU mean/max + gaze-angle mean + valid-frame ratio.
static events have no csv -> excluded (consistent with the main table's openface dynamic-only protocol).
output: /home/lijt/exp1/openface_au_event_features.csv  ends with EXP1_EVENTS_OPENFACE_DONE
"""

import os
EXP1_DATA = os.environ.get("EXP1_DATA", "/mnt/disk3/experiment_40subjects_faces")
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import os, re
import numpy as np
import pandas as pd

ROOT = EXP1_DATA
E1 = EXP1_OUT
BATCH = {'CS': 'honest truth-telling', 'JQ': 'lie_deception', 'ZQ': 'truth_deception'}
COND = {'CS': 'C', 'JQ': 'J', 'ZQ': 'Z'}
MODSUF = {'dyn_silent': 'D', 'dyn_speech': 'S'}
AUS = [1, 2, 4, 5, 6, 7, 9, 10, 12, 14, 15, 17, 20, 23, 25, 26, 45]

em = pd.read_csv(f'{E1}/exp1_event_meta.csv', encoding='utf-8-sig')
em = em[(em.modality != 'static') & em.t_start.notna()]

rows_out, n_fail = [], 0
for _, r in em.iterrows():
    c, s = COND[r.strategy_code], MODSUF[r.modality]
    od = os.path.join(ROOT, BATCH[r.strategy_code], 'openface')
    cand = [f for f in os.listdir(od) if re.match(rf'{c}{s}{int(r.subject_id)}_', f) and f.endswith('.csv')]
    if not cand:
        n_fail += 1
        print(f'FAIL no csv for {r.event_id}', flush=True)
        continue
    try:
        df = pd.read_csv(os.path.join(od, cand[0]), skipinitialspace=True)
        df.columns = [c0.strip() for c0 in df.columns]
        if 'timestamp' in df.columns:
            w = df[(df['timestamp'] >= float(r.t_start)) & (df['timestamp'] <= float(r.t_end))]
        else:
            fps = 30.0
            w = df[(df['frame'] >= int(np.floor(float(r.t_start) * fps)) + 1) &
                   (df['frame'] <= int(np.ceil(float(r.t_end) * fps)) + 1)]
        feat = {'name': r.event_id, 'n_frames': len(w)}
        if 'success' in w.columns:
            w = w[w['success'] == 1]
        feat['valid_ratio'] = len(w) / max(feat['n_frames'], 1)
        for au in AUS:
            col = f'AU{au:02d}_r'
            if col in w.columns and len(w):
                v = w[col].values.astype(float)
                feat[f'AU{au}_mean'] = float(np.mean(v))
                feat[f'AU{au}_max'] = float(np.max(v))
            else:
                feat[f'AU{au}_mean'] = np.nan
                feat[f'AU{au}_max'] = np.nan
        for g in ['gaze_angle_x', 'gaze_angle_y']:
            feat[f'{g}_mean'] = float(np.mean(w[g].values.astype(float))) if g in w.columns and len(w) else np.nan
        rows_out.append(feat)
    except Exception as e:
        n_fail += 1
        print(f'FAIL {r.event_id}: {e}', flush=True)

pd.DataFrame(rows_out).to_csv(f'{E1}/openface_au_event_features.csv', index=False, encoding='utf-8-sig')
print(f'rows: {len(rows_out)} | fail: {n_fail}')
print('EXP1_EVENTS_OPENFACE_DONE', flush=True)
