#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_116_maedfer_v62.py: batch 1-16 segment-level MAE-DFER (VoxCeleb2 self-supervised) features (extraction only)
model/preprocessing copied from v23: vit_base_dim512_no_depth_patch16_160, depth=16, local_global,
region token mean 512d; 12 frames resampled to 16 frames, resize 160, ImageNet normalization, half precision
input: features/face_crops_224_116_seg/{trial}/seg{N}/f*.jpg
output: features/maedfer_seg/{trial}__seg{N}.npz (emb (512,), isomorphic to 17-78)
usage: /home/lijt/deception_work/venv/bin/python extract_116_maedfer_v62.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv, types
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '4'
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

import timm.layers as _tl
_m = types.ModuleType('timm.models.layers')
for _a in ('drop_path', 'to_2tuple', 'trunc_normal_', 'DropPath'):
    if hasattr(_tl, _a):
        setattr(_m, _a, getattr(_tl, _a))
sys.modules['timm.models.layers'] = _m

REPO = '/home/lijt/repos/MAE-DFER-master'
sys.path.insert(0, REPO)
from modeling_finetune import vit_base_dim512_no_depth_patch16_160

WORK = Path(DECEPTION_WORK)
CROP = WORK / 'features/face_crops_224_116_seg'
OUT = WORK / 'features/maedfer_seg'
OUT.mkdir(exist_ok=True)
CKPT = (REPO + '/saved/model/pretraining/voxceleb2/'
        'videomae_pretrain_base_dim512_local_global_attn_depth16_region_size2510_patch16_160'
        '_frame_16x4_tube_mask_ratio_0.9_e100_with_diff_target_server170/checkpoint-49.pth')
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

segs = list(csv.DictReader(open(WORK / 'splits/seg_master_1_16_exp2.csv', encoding='utf-8-sig')))
samples = []
for r in segs:
    trial, seg = r['seg_id'].split('/')
    d = CROP / trial / seg
    if d.is_dir() and len(list(d.glob('f*.jpg'))) >= 4:
        samples.append((r['seg_id'], trial, seg, d))
print(f'usable: {len(samples)}/{len(segs)}', flush=True)

model = vit_base_dim512_no_depth_patch16_160(
    num_classes=7, depth=16, all_frames=16, tubelet_size=2,
    attn_type='local_global', lg_region_size=(2, 5, 10),
    lg_classify_token_type='region', use_mean_pooling=True)
ckpt = torch.load(CKPT, map_location='cpu', weights_only=False)
sd = {k[8:]: v for k, v in ckpt['model'].items() if k.startswith('encoder.')}
missing, unexpected = model.load_state_dict(sd, strict=False)
print('missing:', len(missing), '| unexpected:', len(unexpected), flush=True)
model = model.eval().cuda().half()


def load_clip(d):
    fs = sorted(d.glob('f*.jpg'))
    idx = np.linspace(0, len(fs) - 1, 16).round().astype(int)
    frames = []
    for j in idx:
        im = Image.open(fs[j]).convert('RGB').resize((160, 160), Image.BILINEAR)
        a = torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255.0
        frames.append(a)
    v = torch.stack(frames)
    v = (v - MEAN) / STD
    return v.permute(1, 0, 2, 3)


todo = [s for s in samples if not (OUT / f'{s[1]}__{s[2]}.npz').exists()]
print(f'to extract: {len(todo)} (already {len(samples) - len(todo)})', flush=True)
B = 8
fail = 0
fails = []
with torch.no_grad():
    for i in range(0, len(todo), B):
        batch = todo[i:i + B]
        try:
            x = torch.stack([load_clip(s[3]) for s in batch]).half().cuda()
            feat = model.forward_features(x).float().cpu().numpy()
            for s, f in zip(batch, feat):
                np.savez_compressed(OUT / f'{s[1]}__{s[2]}.npz', emb=f)
        except Exception as e:
            for s in batch:
                fail += 1
                fails.append((s[0], str(e)[:120]))
            print(f'FAIL batch@{i}: {e}', flush=True)
        if (i // B + 1) % 5 == 0:
            print(f'extract {min(i + B, len(todo))}/{len(todo)}', flush=True)
print(f'fails: {fails}', flush=True)
print(f'MAEDFER_116_DONE done={len(todo) - fail + len(samples) - len(todo)} fail={fail}', flush=True)
