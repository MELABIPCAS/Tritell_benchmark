#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""实验一 阶段二：OpenFace 逐帧 csv → 样本级 AU 特征向量
每样本输出：17 个 AU 强度的 mean/max + 注视角 mean + 有效帧比例 + 帧数。
对应 2023 文口径（video 取 max 为主指标，mean 作补充）。
仅动态模态（D/S）有 OpenFace csv；静态图无 csv → 不参与 AU 基线。
输出: /home/lijt/exp1/openface_au_features.csv 结尾 EXP1_OPENFACE_DONE
"""

import os
EXP1_DATA = os.environ.get("EXP1_DATA", "/mnt/disk3/experiment_40subjects_faces")
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import os, re, csv
import numpy as np
import pandas as pd

ROOT = EXP1_DATA
OUT = EXP1_OUT
BATCH2CODE = {'honest': 'CS', 'lie_deception': 'JQ', 'truth_deception': 'ZQ'}
BATCH2COND = {'honest': 'C', 'lie_deception': 'J', 'truth_deception': 'Z'}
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
