#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_116_face_v15_v62.py: batch 1-16 segment-level py-feat per-frame AU/expression
input: features/face_crops_224_116_seg/{trial}/seg{N}/f*.jpg (12 frames 224x224)
output: features/face_v15_seg_frames/{trial}__seg{N}.npz (aus (12,20), emos (12,7),
      keys/shapes consistent with 17-78; np.savez uncompressed, same as v15c)
usage: /home/lijt/deception_work/venv_face/bin/python extract_116_face_v15_v62.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
HF_CACHE = os.environ.get("HF_CACHE", "/home/lijt/hf_cache")

import os, sys, csv
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = HF_CACHE
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '3'
from pathlib import Path
import numpy as np
try:
    from feat import Detectorv2 as _Det  # exactly the same as 17-78 v15c
except ImportError:
    from feat import Detector as _Det

WORK = Path(DECEPTION_WORK)
CROPS = WORK / 'features/face_crops_224_116_seg'
OUTF = WORK / 'features/face_v15_seg_frames'
OUTF.mkdir(parents=True, exist_ok=True)

det = _Det()

segs = list(csv.DictReader(open(WORK / 'splits/seg_master_1_16_exp2.csv', encoding='utf-8-sig')))
print(f'segments: {len(segs)}', flush=True)

done = fail = 0
fails = []
for i, r in enumerate(segs):
    trial, seg = r['seg_id'].split('/')
    name = f'{trial}__{seg}'
    out_f = OUTF / f'{name}.npz'
    if out_f.exists():
        done += 1
        continue
    d = CROPS / trial / seg
    frames = sorted(d.glob('*.jpg')) if d.is_dir() else []
    if len(frames) < 4:
        fail += 1
        fails.append((r['seg_id'], 'no crops'))
        print(f'NOCROPS {name}', flush=True)
        continue
    try:
        res = det.detect([str(f) for f in frames])
        if np.isnan(res.aus.values).all():
            fail += 1
            fails.append((r['seg_id'], 'noface'))
            print(f'NOFACE {name}', flush=True)
            continue
        np.savez(out_f,
                 aus=np.nan_to_num(res.aus.values).astype(np.float32),
                 emos=np.nan_to_num(res.emotions.values).astype(np.float32))
        done += 1
    except Exception as e:
        fail += 1
        fails.append((r['seg_id'], str(e)[:120]))
        print(f'FAIL {name}: {e}', flush=True)
    if (i + 1) % 20 == 0:
        print(f'face_v15_116: {i + 1}/{len(segs)} done={done} fail={fail}', flush=True)

print(f'fails: {fails}', flush=True)
print(f'FACE_V15_116_DONE done={done} fail={fail}', flush=True)
