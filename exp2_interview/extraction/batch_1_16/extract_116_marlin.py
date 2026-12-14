#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_116_marlin_v62.py: batch 1-16 segment-level MARLIN features (768d)
input: features/face_crops_224_116_seg/{trial}/seg{N}/f*.jpg (12 frames 224x224)
preprocessing copied from v19: RGB/255, (B,3,16,224,224); 16-frame windows stride 8; pad short clips by duplicating the last frame; multi-window mean pooling
output: features/marlin_seg/{trial}__seg{N}.npy (flat naming, isomorphic to the existing 549 files of 17-78)
usage: /home/lijt/deception_work/venv/bin/python extract_116_marlin_v62.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
HF_CACHE = os.environ.get("HF_CACHE", "/home/lijt/hf_cache")

import os, sys, csv
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = HF_CACHE
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '4'
from pathlib import Path
import numpy as np
import torch
from PIL import Image

WORK = Path(DECEPTION_WORK)
CROPS = WORK / 'features/face_crops_224_116_seg'
OUT = WORK / 'features/marlin_seg'
OUT.mkdir(parents=True, exist_ok=True)
WIN, STRIDE = 16, 8

from marlin_pytorch import Marlin
model = Marlin.from_online('marlin_vit_base_ytf').to('cuda').eval()
print('MARLIN loaded', flush=True)


def load_frames(d):
    files = sorted(Path(d).glob('*.jpg'))
    if len(files) < 4:
        return None
    imgs = [np.asarray(Image.open(f).convert('RGB'), dtype=np.float32) / 255.0 for f in files]
    arr = torch.from_numpy(np.stack(imgs))           # (T,H,W,C)
    return arr.permute(3, 0, 1, 2).contiguous()       # (C,T,H,W)


def windows(cthw):
    c, t, h, w = cthw.shape
    if t < WIN:
        pad = cthw[:, -1:].expand(c, WIN - t, h, w)
        cthw = torch.cat([cthw, pad], dim=1)
        t = WIN
    starts = list(range(0, t - WIN + 1, STRIDE)) or [0]
    return [cthw[:, s:s + WIN] for s in starts]


@torch.no_grad()
def embed(d):
    cthw = load_frames(d)
    if cthw is None:
        return None
    ws = windows(cthw)
    feats = []
    for i in range(0, len(ws), 8):
        x = torch.stack(ws[i:i + 8]).to('cuda')
        out = model.extract_features(x, keep_seq=False)
        feats.append(out.cpu().numpy())
    return np.concatenate(feats).mean(axis=0).astype(np.float32)


segs = list(csv.DictReader(open(WORK / 'splits/seg_master_1_16_exp2.csv', encoding='utf-8-sig')))
print(f'segments: {len(segs)}', flush=True)

done = fail = 0
fails = []
for i, r in enumerate(segs):
    trial, seg = r['seg_id'].split('/')
    name = f'{trial}__{seg}'
    out_f = OUT / f'{name}.npy'
    if out_f.exists():
        done += 1
        continue
    d = CROPS / trial / seg
    try:
        v = embed(d)
        if v is None:
            fail += 1
            fails.append((r['seg_id'], 'no crops'))
            print(f'NOCROPS {name}', flush=True)
            continue
        np.save(out_f, v)
        done += 1
    except Exception as e:
        fail += 1
        fails.append((r['seg_id'], str(e)[:120]))
        print(f'FAIL {name}: {e}', flush=True)
    if (i + 1) % 20 == 0:
        print(f'marlin_116: {i + 1}/{len(segs)} done={done} fail={fail}', flush=True)

print(f'fails: {fails}', flush=True)
print(f'MARLIN_116_DONE done={done} fail={fail}', flush=True)
