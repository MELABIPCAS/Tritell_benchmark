#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Within-segment clip-sequence features: cut each annotated segment into at most 4 consecutive clips, 16 frames each through VideoMAE,
output (4, 1024) sequence features (mean pooling, no std) for temporal models.
usage: python extract_videomae_clips.py <gpu_id>
output: features/videomae_clips/<sid>/<name>/seg<i>.npy  shape=(4,1024), zero-padded + mask rows
      features/videomae_clips_mask/...seg<i>.npy  shape=(4,) 0/1
"""

import os
RAW_VIDEOS = os.environ.get("RAW_VIDEOS", "/mnt/disk3/compressed_videos_raw")
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = DECEPTION_WORK + '/models'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '2'
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from transformers import VideoMAEImageProcessor, VideoMAEModel

SRC = Path(RAW_VIDEOS)
WORK = Path(DECEPTION_WORK)
OUT_ROOT = WORK / 'features/videomae_clips'
MASK_ROOT = WORK / 'features/videomae_clips_mask'
FPS = 30.0
N_FRAMES = 16
N_CLIPS = 4

device = 'cuda'
proc = VideoMAEImageProcessor.from_pretrained('MCG-NJU/videomae-large')
model = VideoMAEModel.from_pretrained('MCG-NJU/videomae-large').to(device).eval()

segs = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))
print(f'segments: {len(segs)}', flush=True)

done = fail = 0
for i, r in enumerate(segs):
    sid, code, sfx = r['subject_id'], r['strategy_code'], r['modality']
    segname = r['seg_id'].split('/')[-1]
    out = OUT_ROOT / sid / f'{sid}-{code}-{sfx}' / f'{segname}.npy'
    mout = MASK_ROOT / sid / f'{sid}-{code}-{sfx}' / f'{segname}.npy'
    if out.exists() and mout.exists():
        done += 1
        continue
    png_dir = SRC / '17-78' / sid / f'{sid}-{code}-{sfx}' / f'{sid}-{code}-{sfx}-PNG'
    try:
        f0, f1 = int(float(r['t_start']) * FPS), int(float(r['t_end']) * FPS)
        cand = sorted((int(fp.stem), fp) for fp in png_dir.iterdir()
                      if fp.suffix.lower() == '.png' and fp.stem.isdigit()
                      and f0 <= int(fp.stem) <= f1)
        if not cand:
            fail += 1; continue
        # split evenly into N_CLIPS parts, sampling 16 frames each
        chunks = np.array_split(np.arange(len(cand)), N_CLIPS)
        feats, mask = [], []
        for ch in chunks:
            if len(ch) == 0:
                feats.append(np.zeros(1024, dtype=np.float32)); mask.append(0); continue
            idx = np.linspace(0, len(ch) - 1, min(N_FRAMES, len(ch))).astype(int)
            imgs = [Image.open(cand[int(ch[j])][1]).convert('RGB').resize((224, 224)) for j in idx]
            while len(imgs) < N_FRAMES:
                imgs.append(imgs[-1])
            inputs = proc(imgs, return_tensors='pt').to(device)
            with torch.no_grad():
                h = model(**inputs).last_hidden_state
            feats.append(h.mean(1).squeeze(0).cpu().numpy().astype(np.float32))
            mask.append(1)
        out.parent.mkdir(parents=True, exist_ok=True); mout.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, np.stack(feats)); np.save(mout, np.array(mask, dtype=np.int64))
        done += 1
    except Exception as e:
        fail += 1
        print(f'FAIL {r["seg_id"]}: {e}', flush=True)
    if (i + 1) % 50 == 0:
        print(f'progress {i+1}/{len(segs)} done={done} fail={fail}', flush=True)
print(f'CLIPS_DONE done={done} fail={fail}', flush=True)
