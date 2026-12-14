#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v19a: MARLIN (CVPR 2023 facial video masked autoencoder) feature extraction
sliding-window extraction of face-specific representations on the 224x224 aligned face crops (face_crops_224) produced by v15b:
  A) features/face_crops_224/{trial}/{seg}/ → features/marlin_seg/{trial}__{seg}.npy（768d）
  B) features/face_crops_224_116/{tag}/    → features/marlin_1_16/{tag}.npy（768d）
input: RGB/255, (B,3,16,224,224); 16-frame windows, stride 8; multi-window mean pooling; pad short clips by duplicating the last frame
usage: python extract_marlin_v19.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
HF_CACHE = os.environ.get("HF_CACHE", "/home/lijt/hf_cache")

import os, sys
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = HF_CACHE
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '5'
import numpy as np
import torch
from pathlib import Path
from PIL import Image

WORK = Path(DECEPTION_WORK)
OUT_A = WORK / 'features/marlin_seg'
OUT_B = WORK / 'features/marlin_1_16'
for d in (OUT_A, OUT_B):
    d.mkdir(parents=True, exist_ok=True)

DEV = 'cuda'
from marlin_pytorch import Marlin
model = Marlin.from_online('marlin_vit_base_ytf').to(DEV).eval()
print('MARLIN loaded', flush=True)

WIN, STRIDE, BATCH = 16, 8, 8

def load_frames(d):
    files = sorted(Path(d).glob('*.jpg'))
    if len(files) < 4:
        return None
    imgs = [np.asarray(Image.open(f).convert('RGB'), dtype=np.float32) / 255.0 for f in files]
    arr = torch.from_numpy(np.stack(imgs))          # (T,H,W,C)
    return arr.permute(3, 0, 1, 2).contiguous()      # (C,T,H,W)

def windows(cthw):
    c, t, h, w = cthw.shape
    if t < WIN:  # pad by duplicating the last frame
        pad = cthw[:, -1:].expand(c, WIN - t, h, w)
        cthw = torch.cat([cthw, pad], dim=1)
        t = WIN
    starts = list(range(0, t - WIN + 1, STRIDE)) or [0]
    return [cthw[:, s:s+WIN] for s in starts]        # list of (C,16,H,W)

@torch.no_grad()
def embed(d):
    cthw = load_frames(d)
    if cthw is None:
        return None
    ws = windows(cthw)
    feats = []
    for i in range(0, len(ws), BATCH):
        x = torch.stack(ws[i:i+BATCH]).to(DEV)       # (B,C,16,H,W)
        out = model.extract_features(x, keep_seq=False)  # (B,768)
        feats.append(out.cpu().numpy())
    return np.concatenate(feats).mean(axis=0).astype(np.float32)  # window mean pooling

def run_group(crops_root, out_dir, nested):
    if nested:
        units = [(f'{t.name}__{s.name}', s)
                 for t in sorted(p for p in Path(crops_root).iterdir() if p.is_dir())
                 for s in sorted(p for p in t.iterdir() if p.is_dir())]
    else:
        units = [(d.name, d) for d in sorted(p for p in Path(crops_root).iterdir() if p.is_dir())]
    done = fail = 0
    for i, (name, d) in enumerate(units):
        out_f = Path(out_dir) / f'{name}.npy'
        if out_f.exists():
            done += 1; continue
        try:
            v = embed(d)
            if v is None:
                fail += 1; continue
            np.save(out_f, v)
            done += 1
        except Exception as e:
            print(f'FAIL {name}: {e}', flush=True); fail += 1
        if (i + 1) % 50 == 0:
            print(f'{Path(crops_root).name}: {i+1}/{len(units)} done={done} fail={fail}', flush=True)
    print(f'{Path(crops_root).name} FINISHED done={done} fail={fail}', flush=True)

run_group(WORK / 'features/face_crops_224', OUT_A, nested=True)
run_group(WORK / 'features/face_crops_224_116', OUT_B, nested=False)
print('MARLIN_DONE', flush=True)
