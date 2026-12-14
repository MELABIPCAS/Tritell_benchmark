#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp1 stage 2: VideoMAE CLS feature extraction (360 samples: 240 videos + 120 static images)
- dynamic videos: uniformly sample 16 frames into a tube
- static images: duplicate the single frame to fill 16 frames into a pseudo tube (image-as-video)
output: /home/lijt/exp1/feats_videomae/{sid}-{code}-{mod}__seg0.npy (2048,) isomorphic to Exp2 videomae_seg
     /home/lijt/exp1/videomae_large_extract_meta.csv
the log includes the embedding-norm distribution (quality check of static pseudo tubes). Ends with EXP1_VIDEOMAE_LARGE_DONE
usage: CUDA_VISIBLE_DEVICES=6 python extract_exp1_videomae_large.py
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import os, csv, sys, time
import numpy as np
import cv2
import torch
from transformers import VideoMAEImageProcessor, VideoMAEModel

os.environ['HF_HOME'] = DECEPTION_WORK + '/models'
os.environ.setdefault('HF_HUB_OFFLINE', '1')
CKPT = 'MCG-NJU/videomae-large'
OUT = EXP1_OUT + '/feats_videomae_large'
os.makedirs(OUT, exist_ok=True)
META = EXP1_OUT + '/exp1_seg_meta.csv'
N_FRAMES = 16
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

processor = VideoMAEImageProcessor.from_pretrained(CKPT)
model = VideoMAEModel.from_pretrained(CKPT).to(DEV).eval()

def frames_from_video(path, n):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    idxs = np.linspace(0, max(total - 1, 0), n).astype(int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    while len(frames) < n:
        frames.append(frames[-1] if frames else np.zeros((224, 224, 3), dtype=np.uint8))
    return frames[:n], total / fps

def frames_from_image(path, n):
    img = cv2.imread(path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return [img] * n, 0.0

rows = list(csv.DictReader(open(META, encoding='utf-8-sig')))
done_rows, norms = [], []
t0 = time.time()
n_done = n_skip = n_fail = 0
for k, r in enumerate(rows):
    name = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}__seg0"
    out_f = f'{OUT}/{name}.npy'
    if os.path.exists(out_f):
        n_skip += 1
        continue
    try:
        if r['modality'] == 'static':
            frames, dur = frames_from_image(r['file_path'], N_FRAMES)
        else:
            frames, dur = frames_from_video(r['file_path'], N_FRAMES)
        inp = processor(frames, return_tensors='pt').to(DEV)
        with torch.no_grad():
            h = model(**inp).last_hidden_state
        feat = torch.cat([h.mean(1), h.std(1)], dim=-1).squeeze(0).cpu().numpy()  # (2048,) mean+std pooling, same as Exp2
        np.save(out_f, feat.astype(np.float32))
        norms.append(float(np.linalg.norm(feat)))
        n_done += 1
        done_rows.append(dict(seg_id=r['seg_id'], name=name, dur=dur,
                              norm=f'{np.linalg.norm(feat):.3f}'))
    except Exception as e:
        n_fail += 1
        print(f'FAIL {name}: {e}', flush=True)
    if (k + 1) % 40 == 0:
        print(f'progress {k+1}/{len(rows)} done={n_done} skip={n_skip} fail={n_fail} '
              f'elapsed={time.time()-t0:.0f}s', flush=True)

with open(EXP1_OUT + '/videomae_large_extract_meta.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=['seg_id', 'name', 'dur', 'norm'])
    w.writeheader(); w.writerows(done_rows)
if norms:
    print(f'norm stats: mean={np.mean(norms):.2f} p5={np.percentile(norms,5):.2f} '
          f'p95={np.percentile(norms,95):.2f}', flush=True)
print(f'EXP1_VIDEOMAE_LARGE_DONE done={n_done} skip={n_skip} fail={n_fail}', flush=True)
