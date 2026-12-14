#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_116_hsemotion_v62.py: batch 1-16 segment-level HSEmotion features (extraction only, no probe)
model/preprocessing copied from v22: enet_b0_8_best_vgaf, half precision, ImageNet normalization
input: features/face_crops_224_116_seg/{trial}/seg{N}/f*.jpg (12 frames 224x224)
output: features/hsemotion_seg/{trial}__seg{N}.npz (emb (12,1280), prob (12,8), isomorphic to 17-78)
usage: /home/lijt/deception_work/venv/bin/python extract_116_hsemotion_v62.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '2'
from pathlib import Path
import numpy as np
import torch
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

# torch 2.15 weights_only + old timm serialization compatibility patch (copied from v22)
_orig_load = torch.load
def _patched_load(*a, **k):
    k.setdefault('weights_only', False)
    m = _orig_load(*a, **k)
    try:
        for mod in m.modules():
            if type(mod).__name__ in ('DepthwiseSeparableConv', 'InvertedResidual'):
                if 'conv_s2d' not in mod._modules and 'conv_s2d' not in mod.__dict__:
                    object.__setattr__(mod, 'conv_s2d', None)
                if 'aa' not in mod._modules and 'aa' not in mod.__dict__:
                    object.__setattr__(mod, 'aa', torch.nn.Identity())
    except Exception:
        pass
    return m
torch.load = _patched_load
from hsemotion.facial_emotions import HSEmotionRecognizer
import torchvision.transforms as T

WORK = Path(DECEPTION_WORK)
CROP = WORK / 'features/face_crops_224_116_seg'
OUT = WORK / 'features/hsemotion_seg'
OUT.mkdir(exist_ok=True)

segs = list(csv.DictReader(open(WORK / 'splits/seg_master_1_16_exp2.csv', encoding='utf-8-sig')))
samples = []
for r in segs:
    trial, seg = r['seg_id'].split('/')
    d = CROP / trial / seg
    if d.is_dir() and len(list(d.glob('f*.jpg'))) >= 4:
        samples.append((r['seg_id'], trial, seg, d))
print(f'usable: {len(samples)}/{len(segs)}', flush=True)

rec = HSEmotionRecognizer(model_name='enet_b0_8_best_vgaf', device='cuda')
rec.model = rec.model.half()
tf = T.Compose([T.Resize((224, 224)), T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])])

done = fail = 0
fails = []
with torch.no_grad():
    for i, (seg_id, trial, seg, d) in enumerate(samples):
        name = f'{trial}__{seg}'
        if (OUT / f'{name}.npz').exists():
            done += 1
            continue
        try:
            fs = sorted(d.glob('f*.jpg'))
            imgs = torch.stack([tf(Image.open(f).convert('RGB')) for f in fs]).half().cuda()
            emb = rec.model(imgs).float().cpu().numpy()
            logits = emb @ rec.classifier_weights.T + rec.classifier_bias
            prob = torch.softmax(torch.from_numpy(logits), 1).numpy()
            np.savez_compressed(OUT / f'{name}.npz', emb=emb, prob=prob)
            done += 1
        except Exception as e:
            fail += 1
            fails.append((seg_id, str(e)[:120]))
            print(f'FAIL {name}: {e}', flush=True)
        if (i + 1) % 20 == 0:
            print(f'hsemotion_116: {i + 1}/{len(samples)} done={done} fail={fail}', flush=True)
print(f'fails: {fails}', flush=True)
print(f'HSEMOTION_116_DONE done={done} fail={fail}', flush=True)
