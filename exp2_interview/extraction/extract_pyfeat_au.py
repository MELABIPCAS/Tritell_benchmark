#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v15c (fixed): rerun py-feat feature extraction per [segment] on the 224x224 aligned face crops
fix the v15b naming collision: v15b named outputs by the outer trial, so multiple segs skipped each other and only the first seg of each trial survived.
this version names outputs as {trial}__{seg}:
  features/face_crops_224/{trial}/{seg}/ → features/face_v15_seg/{trial}__{seg}.npy（94d）
    + features/face_v15_seg_frames/{trial}__{seg}.npz (per-frame AU+expression sequences)
usage: python extract_face_v15c.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
HF_CACHE = os.environ.get("HF_CACHE", "/home/lijt/hf_cache")

import os, sys
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = HF_CACHE
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '4'
import numpy as np
from pathlib import Path
from feat import Detectorv2

WORK = Path(DECEPTION_WORK)
CROPS = WORK / 'features/face_crops_224'
OUT = WORK / 'features/face_v15_seg'
OUTF = WORK / 'features/face_v15_seg_frames'
for d in (OUT, OUTF):
    d.mkdir(parents=True, exist_ok=True)

det = Detectorv2()

def stats94(res):
    aus = np.nan_to_num(res.aus.values)
    emos = np.nan_to_num(res.emotions.values)
    slope = (aus[-1] - aus[0]) / max(len(aus) - 1, 1)
    return np.concatenate([aus.mean(0), aus.max(0), aus.std(0), slope,
                           emos.mean(0), emos.std(0)]).astype(np.float32)

units = [(t.name, s.name, s)
         for t in sorted(p for p in CROPS.iterdir() if p.is_dir())
         for s in sorted(p for p in t.iterdir() if p.is_dir())]
print(f'total units={len(units)}', flush=True)

done = fail = 0
for i, (trial, seg, d) in enumerate(units):
    name = f'{trial}__{seg}'
    out_f = OUT / f'{name}.npy'
    if out_f.exists():
        done += 1
        continue
    frames = sorted(d.glob('*.jpg'))
    if len(frames) < 4:
        fail += 1
        continue
    try:
        res = det.detect([str(f) for f in frames])
        if np.isnan(res.aus.values).all():
            print(f'NOFACE {name}', flush=True)
            fail += 1
            continue
        np.save(out_f, stats94(res))
        np.savez(OUTF / f'{name}.npz',
                 aus=np.nan_to_num(res.aus.values).astype(np.float32),
                 emos=np.nan_to_num(res.emotions.values).astype(np.float32))
        done += 1
    except Exception as e:
        print(f'FAIL {name}: {e}', flush=True)
        fail += 1
    if (i + 1) % 50 == 0:
        print(f'face_v15_seg: {i+1}/{len(units)} done={done} fail={fail}', flush=True)

print(f'face_v15_seg FINISHED done={done} fail={fail}', flush=True)
print('FACE_V15C_DONE', flush=True)
