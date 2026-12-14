#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v51a: AFFAKT source-domain feature extraction -- FERV39k (38,935 clips) through MAE-DFER (DFEW-supervised weights)
official AFFAKT requirement: HDF5 {features (N,512), labels (N,), probs (N,1,7)}.
disclosure: the official FERV39k fine-tuned weights are released on Google Drive, unreachable from both the local machine and the server,
instead use the same-source DFEW 5-fold supervised weights (the same extractor as the project's S0 baseline); average features/probabilities over the 5 folds.
parallelism: shard by the 22 scene directories, one process per GPU.
usage: venv/bin/python extract_ferv39k_source_v51a.py <gpu> <worker_idx> <n_workers>
"""
import os, sys, types
GPU = sys.argv[1] if len(sys.argv) > 1 else '2'
W_IDX = int(sys.argv[2]) if len(sys.argv) > 2 else 0
N_WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 1
os.environ['CUDA_VISIBLE_DEVICES'] = GPU
import numpy as np
import subprocess
import torch
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')
torch.set_num_threads(4)

import timm.layers as _tl
_m = types.ModuleType('timm.models.layers')
for _a in ('drop_path', 'to_2tuple', 'trunc_normal_', 'DropPath'):
    if hasattr(_tl, _a):
        setattr(_m, _a, getattr(_tl, _a))
sys.modules['timm.models.layers'] = _m

REPO = '/home/lijt/repos/MAE-DFER-master'
sys.path.insert(0, REPO)
from modeling_finetune import vit_base_dim512_no_depth_patch16_160

SRC = Path('/data/FERV39k/0_7_LabelClips')
OUT = Path('/home/lijt/ferv39k_feats_official')
OUT.mkdir(exist_ok=True)
CKPTS = [f'{REPO}/saved/model/finetuning/ferv39k_supervised/ferv39k.pth']  # official FERV39k supervised weights
EMOS = sorted(['Angry', 'Disgust', 'Fear', 'Happy', 'Neutral', 'Sad', 'Surprise'])
E2I = {e: i for i, e in enumerate(EMOS)}
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

scenes = sorted([d.name for d in SRC.iterdir() if d.is_dir()])
my_scenes = [s for i, s in enumerate(scenes) if i % N_WORKERS == W_IDX]

items = []
for sc in my_scenes:
    for emo_dir in (SRC / sc).iterdir():
        if not emo_dir.is_dir() or emo_dir.name not in E2I:
            continue
        for v in sorted(emo_dir.glob('*.mp4')):
            items.append((sc, emo_dir.name, v))
print(f'worker{W_IDX} gpu{GPU}: scenes={my_scenes} clips={len(items)}', flush=True)

def load_clip(path):
    """Decode via ffmpeg CLI subprocess (cv2/ffmpeg handles deadlock from thread leaks under repeated open/close in multiprocessing).
    scale=160:160 without preserving aspect ratio (consistent with the original cv2.resize behavior)."""
    try:
        out = subprocess.run(['ffmpeg', '-v', 'error', '-i', str(path),
                              '-vf', 'scale=160:160', '-f', 'rawvideo',
                              '-pix_fmt', 'rgb24', '-'],
                             capture_output=True, timeout=60).stdout
    except Exception:
        return None
    arr = np.frombuffer(out, np.uint8)
    if arr.size == 0 or arr.size % (160 * 160 * 3):
        return None
    frames = arr.reshape(-1, 160, 160, 3)
    n = frames.shape[0]
    idx = np.linspace(0, n - 1, 16).round().astype(int)
    sel = [torch.from_numpy(np.ascontiguousarray(frames[j])).permute(2, 0, 1).float() / 255.0
           for j in idx]
    v = torch.stack(sel)
    v = (v - MEAN) / STD
    return v.permute(1, 0, 2, 3)          # (3,16,160,160)

def load_model(cp):
    model = vit_base_dim512_no_depth_patch16_160(
        num_classes=7, depth=16, all_frames=16, tubelet_size=2,
        attn_type='local_global', lg_region_size=(2, 5, 10),
        lg_classify_token_type='region', use_mean_pooling=True)
    sd = torch.load(cp, map_location='cpu', weights_only=False)
    sd = sd['model'] if 'model' in sd else sd
    model.load_state_dict(sd, strict=False)
    return model.eval().cuda().half()

# resume: save per fold, load old shards and continue from the next fold
keys, embs, probs, labels = [], [], [], []
pos = {}
fold0 = 0
part_f = OUT / f'part_w{W_IDX}.npz'
if part_f.exists():
    d0 = np.load(part_f, allow_pickle=True)
    keys = d0['keys'].tolist()
    labels = d0['labels'].tolist()
    embs = [e for e in d0['emb']]
    probs = [p for p in d0['prob']]
    pos = {k: i for i, k in enumerate(keys)}
    fold0 = int(d0['folds_done'])
    print(f'worker{W_IDX}: resume keys={len(keys)} folds_done={fold0}', flush=True)

todo = items if fold0 == 0 else \
    [(sc, emo, v) for sc, emo, v in items if f'{sc}/{emo}/{v.stem}' in pos]
print(f'worker{W_IDX}: clips={len(todo)} from_fold={fold0}', flush=True)

def save_part(folds_done):
    np.savez_compressed(part_f, keys=np.array(keys), labels=np.array(labels),
                        emb=np.stack(embs).astype(np.float32),
                        prob=np.stack(probs).astype(np.float32),
                        folds_done=folds_done)

B = 16
for mi in range(fold0, len(CKPTS)):
    cp = CKPTS[mi]
    model = load_model(cp)
    with torch.no_grad():
        for i in range(0, len(todo), B):
            batch = todo[i:i + B]
            xs, keep = [], []
            for it in batch:
                x = load_clip(it[2])
                if x is not None:
                    xs.append(x)
                    keep.append(it)
            if not xs:
                continue
            xb = torch.stack(xs).half().cuda()
            feat = model.forward_features(xb)
            pr = torch.softmax(model.head(feat).float(), 1).cpu().numpy()
            ft = feat.float().cpu().numpy()
            for j, (sc, emo, v) in enumerate(keep):
                key = f'{sc}/{emo}/{v.stem}'
                if key not in pos:
                    pos[key] = len(keys)
                    keys.append(key)
                    labels.append(E2I[emo])
                    embs.append(ft[j] / len(CKPTS))
                    probs.append(pr[j] / len(CKPTS))
                else:
                    k = pos[key]
                    embs[k] += ft[j] / len(CKPTS)
                    probs[k] += pr[j] / len(CKPTS)
            if (i // B + 1) % 50 == 0:
                print(f'worker{W_IDX} fd{mi+1}: {min(i+B, len(todo))}/{len(todo)}', flush=True)
    del model
    torch.cuda.empty_cache()
    save_part(mi + 1)
    print(f'worker{W_IDX} fd{mi+1} saved', flush=True)

print(f'FERV39K_PART_DONE worker={W_IDX} n={len(keys)}', flush=True)
