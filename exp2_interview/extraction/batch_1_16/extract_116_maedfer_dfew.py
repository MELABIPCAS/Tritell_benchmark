#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_116_maedfer_dfew_v62.py: batch 1-16 segment-level MAE-DFER (DFEW-supervised) features (extraction only)
copied from v24: each of the 5 fold models extracts emb(512) and 7-class probabilities; npz accumulates emb (5,512) / prob (5,7)
input: features/face_crops_224_116_seg/{trial}/seg{N}/f*.jpg
output: features/maedfer_dfew_seg/{trial}__seg{N}.npz (isomorphic to 17-78)
usage: /home/lijt/deception_work/venv/bin/python extract_116_maedfer_dfew_v62.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv, types
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '5'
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
OUT = WORK / 'features/maedfer_dfew_seg'
OUT.mkdir(exist_ok=True)
CKPTS = [f'{REPO}/saved/model/finetuning/dfew_supervised/dfew_fd{i}.pth' for i in range(1, 6)]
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


def load_model(ckpt_path):
    model = vit_base_dim512_no_depth_patch16_160(
        num_classes=7, depth=16, all_frames=16, tubelet_size=2,
        attn_type='local_global', lg_region_size=(2, 5, 10),
        lg_classify_token_type='region', use_mean_pooling=True)
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = ckpt['model'] if 'model' in ckpt else ckpt
    missing, unexpected = model.load_state_dict(sd, strict=False)
    return model.eval().cuda().half(), missing, unexpected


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


todo = [s for s in samples]
fail = 0
fails = []
B = 8
for mi, cp in enumerate(CKPTS):
    model, missing, unexpected = load_model(cp)
    print(f'model fd{mi + 1}: missing={len(missing)} unexpected={len(unexpected)}', flush=True)
    with torch.no_grad():
        for i in range(0, len(todo), B):
            batch = todo[i:i + B]
            try:
                x = torch.stack([load_clip(s[3]) for s in batch]).half().cuda()
                feat_t = model.forward_features(x)
                logits = model.head(feat_t)
                prob = torch.softmax(logits.float(), 1).cpu().numpy()
                feat = feat_t.float().cpu().numpy()
                for s, f, p in zip(batch, feat, prob):
                    pth = OUT / f'{s[1]}__{s[2]}.npz'
                    if pth.exists():
                        d0 = np.load(pth)
                        if d0['emb'].shape[0] != mi:  # resume: skip samples that already contain this fold
                            continue
                        emb = np.concatenate([d0['emb'], f[None]], 0)
                        prb = np.concatenate([d0['prob'], p[None]], 0)
                    else:
                        emb, prb = f[None], p[None]
                    np.savez_compressed(pth, emb=emb, prob=prb)
            except Exception as e:
                for s in batch:
                    fails.append((s[0], f'fd{mi + 1}: {str(e)[:100]}'))
                fail += len(batch)
                print(f'FAIL fd{mi + 1} batch@{i}: {e}', flush=True)
            if (i // B + 1) % 5 == 0:
                print(f'fd{mi + 1} extract {min(i + B, len(todo))}/{len(todo)}', flush=True)
    del model
    torch.cuda.empty_cache()
print(f'fails: {fails}', flush=True)
print(f'MAEDFER_DFEW_116_DONE n={len(todo)} fail={fail}', flush=True)
