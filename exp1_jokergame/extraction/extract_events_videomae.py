#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp1 event-level window VideoMAE features (v1 annotations, 401 events)
- dynamic events: uniformly sample 16 frames within the annotated window [t_start, t_end] (seconds) into a tube
- static events: directly copy the whole pseudo-tube feature of that file (already in feats_videomae{,_large})
usage: CUDA_VISIBLE_DEVICES=0 python extract_exp1_events_videomae.py base
      CUDA_VISIBLE_DEVICES=1 python extract_exp1_events_videomae.py large
output: /home/lijt/exp1/feats_events_videomae{,_large}/{event_id}.npy
ends with EXP1_EVENTS_VIDEOMAE_DONE
"""

import os
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import os, sys, time
import numpy as np
import cv2
import pandas as pd
import torch
from transformers import VideoMAEImageProcessor, VideoMAEModel

os.environ.setdefault('HF_HUB_OFFLINE', '1')
which = sys.argv[1] if len(sys.argv) > 1 else 'base'
assert which in ('base', 'large')
CKPT = 'MCG-NJU/videomae-base-finetuned-kinetics' if which == 'base' else 'MCG-NJU/videomae-large'
OUT = f'/home/lijt/exp1/feats_events_videomae{"" if which == "base" else "_large"}'
SEGFEAT = f'/home/lijt/exp1/feats_videomae{"" if which == "base" else "_large"}'
os.makedirs(OUT, exist_ok=True)
N_FRAMES = 16
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

em = pd.read_csv(EXP1_OUT + '/exp1_event_meta.csv', encoding='utf-8-sig')

processor = VideoMAEImageProcessor.from_pretrained(CKPT)
model = VideoMAEModel.from_pretrained(CKPT).to(DEV).eval()

def frames_from_window(path, t0, t1, n):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    f0 = max(0, int(np.floor(t0 * fps)))
    f1 = min(total - 1, max(f0, int(np.ceil(t1 * fps))))
    idxs = np.linspace(f0, f1, n).astype(int)
    frames = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            frames.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
    cap.release()
    while len(frames) < n:
        frames.append(frames[-1] if frames else np.zeros((224, 224, 3), dtype=np.uint8))
    return frames[:n]

t_start = time.time()
n_done = n_skip = n_copy = n_fail = 0
for k, r in em.iterrows():
    out_f = f"{OUT}/{r.event_id}.npy"
    if os.path.exists(out_f):
        n_skip += 1
        continue
    try:
        if r.modality == 'static' or pd.isna(r.t_start) or pd.isna(r.t_end):
            seg_name = f"{int(r.subject_id)}-{r.strategy_code}-{r.modality}__seg0"
            feat = np.load(f'{SEGFEAT}/{seg_name}.npy')
            np.save(out_f, feat)
            n_copy += 1
            continue
        frames = frames_from_window(os.path.join(os.environ.get("EXP1_MEDIA_ROOT", "."), r.file_path), float(r.t_start), float(r.t_end), N_FRAMES)
        inp = processor(frames, return_tensors='pt').to(DEV)
        with torch.no_grad():
            h = model(**inp).last_hidden_state
        if which == 'large':
            feat = torch.cat([h.mean(1), h.std(1)], dim=-1).squeeze(0).cpu().numpy()  # 2048 mean+std, same as whole-segment/Exp2
        else:
            feat = h[:, 0].cpu().numpy().squeeze(0)  # base: CLS 768, same as the whole-segment version
        np.save(out_f, feat.astype(np.float32))
        n_done += 1
    except Exception as e:
        n_fail += 1
        print(f'FAIL {r.event_id}: {e}', flush=True)
    if (k + 1) % 50 == 0:
        print(f'progress {k+1}/{len(em)} done={n_done} copy={n_copy} skip={n_skip} fail={n_fail} '
              f'elapsed={time.time()-t_start:.0f}s', flush=True)
print(f'EXP1_EVENTS_VIDEOMAE_DONE[{which}] done={n_done} copy={n_copy} skip={n_skip} fail={n_fail} '
      f'elapsed={time.time()-t_start:.0f}s', flush=True)
