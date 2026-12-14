#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_116_opensmile_v62.py：1-16 批次片段级 openSMILE eGeMAPSv02 (88d)
输入: splits/seg_master_1_16_exp2.csv
音轨: audio16k/video_tracks/1-16/{sid:03d}/{trial}.wav（已预抽的 AVI 音轨，
      与 17-78 流程同构；expression 音轨缺失时回退同试次 all 音轨同一时间窗，
      照抄 v17a 逻辑；<0.5s 片段跳过并计数）
输出: 追加到 features/opensmile_seg.csv（列结构完全一致；启动前校验表头，
      按 seg_id 断点续跑，不重复写）
用法: python extract_116_opensmile_v62.py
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

# 表头一致性校验（防列错位）
with open(OUT_S, encoding='utf-8-sig') as f:
    header = f.readline().strip().split(',')
if header != FIELDNAMES:
    print('HEADER_MISMATCH, abort', flush=True)
    print('existing:', header[:6], flush=True)
    sys.exit(1)

# 已有 seg_id（断点续跑）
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
        # expression 无独立音轨：回退同试次 all 音轨同一时间窗（同 v17a）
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
