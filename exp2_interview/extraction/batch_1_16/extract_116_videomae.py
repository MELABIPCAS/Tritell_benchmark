#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_116_videomae_v62.py: batch 1-16 segment-level VideoMAE-large features
input: splits/seg_master_1_16_exp2.csv (t_start/t_end seconds, 30fps)
decoding: for subject 16 expression prefer the -PNG per-frame files in the same directory; otherwise decode the AVI sequentially with cv2
uniformly sample 16 frames within the window (pad by duplicating the last frame if short), mean||std concat to 2048d
output: features/videomae_seg/{sid}/{sid}-{code}-{sfx}/segN.npy (isomorphic to 17-78)
note: do not write videomae_seg_meta.csv
usage: python extract_116_videomae_v62.py <gpu>
"""

import os
RAW_VIDEOS = os.environ.get("RAW_VIDEOS", "/mnt/disk3/compressed_videos_raw")
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = DECEPTION_WORK + '/models'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '2'
from collections import defaultdict
from pathlib import Path
import numpy as np
import cv2
import torch
from PIL import Image
from transformers import VideoMAEImageProcessor, VideoMAEModel

SRC = Path(RAW_VIDEOS)
WORK = Path(DECEPTION_WORK)
OUT_ROOT = WORK / 'features/videomae_seg'
FPS = 30.0
N_FRAMES = 16

segs = list(csv.DictReader(open(WORK / 'splits/seg_master_1_16_exp2.csv', encoding='utf-8-sig')))
print(f'segments: {len(segs)}', flush=True)

proc = VideoMAEImageProcessor.from_pretrained('MCG-NJU/videomae-large')
model = VideoMAEModel.from_pretrained('MCG-NJU/videomae-large').to('cuda').eval()
print('VideoMAE loaded', flush=True)


def png_index(vp):
    d = vp.parent / (vp.stem + '-PNG')
    if not d.is_dir():
        return None
    fidx = {}
    for p in d.iterdir():
        if p.suffix.lower() == '.png' and p.stem.isdigit():
            fidx[int(p.stem)] = p
    return fidx or None


def pick_indices(f0, f1, avail):
    sel = avail[(avail >= f0) & (avail <= f1)]
    if len(sel) == 0:
        return []
    idx = np.linspace(0, len(sel) - 1, min(N_FRAMES, len(sel))).astype(int)
    return [int(sel[j]) for j in idx]


# group by video_path: one decode serves all segments of the same trial
groups = defaultdict(list)
for r in segs:
    groups[r['video_path']].append(r)
print(f'trials: {len(groups)}', flush=True)

done = fail = 0
fails = []
for vp_rel, rows in groups.items():
    vp = SRC / vp_rel
    todo = []
    for r in rows:
        trial, seg = r['seg_id'].split('/')
        out = OUT_ROOT / r['subject_id'] / trial / f'{seg}.npy'
        if out.exists():
            done += 1
        else:
            todo.append((r, trial, seg, out))
    if not todo:
        continue
    fidx = png_index(vp)
    try:
        if fidx is not None:
            avail = np.array(sorted(fidx.keys()))
            cache = {}
            for r, trial, seg, out in todo:
                f0, f1 = int(float(r['t_start']) * FPS), int(float(r['t_end']) * FPS)
                picks = pick_indices(f0, f1, avail)
                if not picks:
                    raise RuntimeError('no frames in window')
                imgs = []
                for i in picks:
                    if i not in cache:
                        cache[i] = Image.open(fidx[i]).convert('RGB').resize((224, 224))
                    imgs.append(cache[i])
                while len(imgs) < N_FRAMES:
                    imgs.append(imgs[-1])
                inputs = proc(imgs, return_tensors='pt').to('cuda')
                with torch.no_grad():
                    h = model(**inputs).last_hidden_state
                feat = torch.cat([h.mean(1), h.std(1)], dim=-1).squeeze(0).cpu().numpy()
                out.parent.mkdir(parents=True, exist_ok=True)
                np.save(out, feat.astype(np.float32))
                done += 1
        else:
            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                raise RuntimeError(f'cannot open {vp}')
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            avail = np.arange(max(n, 0))
            need = set()
            plan = []
            for r, trial, seg, out in todo:
                f0, f1 = int(float(r['t_start']) * FPS), int(float(r['t_end']) * FPS)
                picks = pick_indices(f0, f1, avail)
                if not picks:
                    raise RuntimeError(f'no frames in window for {r["seg_id"]} (n={n})')
                plan.append((r, trial, seg, out, picks))
                need.update(picks)
            frames = {}
            i = 0
            last = max(need)
            while i <= last:
                ok, fr = cap.read()
                if not ok:
                    break
                if i in need:
                    frames[i] = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).resize((224, 224))
                i += 1
            cap.release()
            for r, trial, seg, out, picks in plan:
                try:
                    imgs = [frames[i] for i in picks if i in frames]
                    if not imgs:
                        raise RuntimeError('no decoded frames')
                    while len(imgs) < N_FRAMES:
                        imgs.append(imgs[-1])
                    inputs = proc(imgs[:N_FRAMES], return_tensors='pt').to('cuda')
                    with torch.no_grad():
                        h = model(**inputs).last_hidden_state
                    feat = torch.cat([h.mean(1), h.std(1)], dim=-1).squeeze(0).cpu().numpy()
                    out.parent.mkdir(parents=True, exist_ok=True)
                    np.save(out, feat.astype(np.float32))
                    done += 1
                except Exception as e:
                    fail += 1
                    fails.append(r['seg_id'])
                    print(f'FAIL {r["seg_id"]}: {e}', flush=True)
    except Exception as e:
        for r, trial, seg, out in todo:
            fail += 1
            fails.append(r['seg_id'])
        print(f'FAIL trial {vp_rel}: {e}', flush=True)
    print(f'progress done={done} fail={fail} ({vp_rel})', flush=True)

print(f'fails: {fails}', flush=True)
print(f'VIDEOMAE_116_DONE done={done} fail={fail}', flush=True)
