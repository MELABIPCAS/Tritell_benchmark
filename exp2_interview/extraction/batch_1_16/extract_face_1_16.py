#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v11a: face feature extraction for subjects 1-16 (trial-level, expression videos)
uniformly sample 24 frames from each {sid}-{CS,ZQ,JQ}-expression.avi, py-feat Detectorv2
outputs the same 94-dim statistics as v7 (20 AU x mean/max/std/slope + 7 expressions x mean/std)
output: features/face_1_16/{sid}-{code}-expression.npy
"""

import os
RAW_VIDEOS = os.environ.get("RAW_VIDEOS", "/mnt/disk3/compressed_videos_raw")
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
HF_CACHE = os.environ.get("HF_CACHE", "/home/lijt/hf_cache")

import os, sys, re
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = HF_CACHE
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '4'
import cv2
import numpy as np
from pathlib import Path
from feat import Detectorv2

SRC = Path(RAW_VIDEOS + '/1-16')
OUT = Path(DECEPTION_WORK + '/features/face_1_16')
OUT.mkdir(parents=True, exist_ok=True)
N_FRAMES = 24

det = Detectorv2()
done = fail = 0
for subj in sorted(p for p in SRC.iterdir() if p.is_dir()):
    for avi in sorted(subj.glob('*-expression.avi')):
        m = re.match(r'(\d+)-(CS|JQ|ZQ)-expression\.avi', avi.name)
        if not m:
            continue
        tag = f'{m.group(1)}-{m.group(2)}-expression'
        out_f = OUT / f'{tag}.npy'
        if out_f.exists():
            done += 1
            continue
        try:
            cap = cv2.VideoCapture(str(avi))
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            idx = np.linspace(0, max(n - 1, 0), min(N_FRAMES, n)).astype(int)
            frames = []
            tmp_dir = Path('/tmp/face116_frames'); tmp_dir.mkdir(exist_ok=True)
            for j, i in enumerate(idx):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
                ok, fr = cap.read()
                if ok:
                    fp = tmp_dir / f'{tag}_{j:03d}.jpg'
                    cv2.imwrite(str(fp), fr)
                    frames.append(str(fp))
            cap.release()
            if len(frames) < 4:
                print(f'NOFRAMES {tag}', flush=True); fail += 1; continue
            res = det.detect(frames)
            aus = res.aus.values          # (T, 20)
            emos = res.emotions.values    # (T, 7)
            if np.isnan(aus).all():
                print(f'NOFACE {tag}', flush=True); fail += 1; continue
            aus = np.nan_to_num(aus)
            emos = np.nan_to_num(emos)
            slope = (aus[-1] - aus[0]) / max(len(aus) - 1, 1)
            feat_vec = np.concatenate([aus.mean(0), aus.max(0), aus.std(0), slope,
                                       emos.mean(0), emos.std(0)]).astype(np.float32)
            np.save(out_f, feat_vec)
            done += 1
            print(f'ok {tag} ({done})', flush=True)
        except Exception as e:
            print(f'FAIL {tag}: {e}', flush=True); fail += 1
print(f'FACE_1_16_DONE done={done} fail={fail}', flush=True)
