#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Segment-level VideoMAE features: use annotated start/end times (seconds x 30fps = frame index) and keep only within-segment frames.
usage: python3 extract_videomae_segments.py <gpu_id>
output: /mnt/disk3/deception_work/features/videomae_seg/<sid>/<video name>/seg<i>.npy
      /mnt/disk3/deception_work/features/videomae_seg_meta.csv
"""

import os
RAW_VIDEOS = os.environ.get("RAW_VIDEOS", "/mnt/disk3/compressed_videos_raw")
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv, re
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = DECEPTION_WORK + '/models'
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '0'
import numpy as np
import torch
from pathlib import Path
from PIL import Image
from transformers import VideoMAEImageProcessor, VideoMAEModel

SRC = Path(RAW_VIDEOS)
WORK = Path(DECEPTION_WORK)
OUT_ROOT = WORK / 'features/videomae_seg'
FPS = 30.0
N_FRAMES = 16

device = 'cuda'
proc = VideoMAEImageProcessor.from_pretrained('MCG-NJU/videomae-large')
model = VideoMAEModel.from_pretrained('MCG-NJU/videomae-large').to(device).eval()

# annotation metadata: (sid, code, suffix) -> [annotation rows]
MOD_MAP = {'dynamic silent': 'expression', 'dynamic speaking': 'all'}
STRAT = {'honest truth-telling': 'CS', 'falsehood-based deception': 'JQ', 'deceptive truth-telling': 'ZQ'}
ann = defaultdict_ann = {}
from collections import defaultdict
ann = defaultdict(list)
for r in csv.DictReader(open(WORK / 'splits/annotations_unified.csv', encoding='utf-8-sig')):
    code = STRAT.get(r['strategy']); sfx = MOD_MAP.get(r['modality'])
    if not code or not sfx: continue
    if not r['t_start'] or not r['t_end'] or r['t_start'] in ('None',) or r['t_end'] in ('None',): continue
    ann[(int(r['subject_id']), code, sfx)].append(r)

meta_rows = []
tasks = []
for (sid, code, sfx), rows in ann.items():
    png_dir = SRC / '17-78' / str(sid) / f'{sid}-{code}-{sfx}' / f'{sid}-{code}-{sfx}-PNG'
    if not png_dir.exists(): continue
    frames = sorted(png_dir.glob('*.PNG')) + sorted(png_dir.glob('*.png'))
    if not frames: continue
    # frame-number mapping
    fidx = {}
    for fp in frames:
        try: fidx[int(fp.stem)] = fp
        except ValueError: pass
    if not fidx: continue
    avail = np.array(sorted(fidx.keys()))
    for i, r in enumerate(rows):
        t0, t1 = float(r['t_start']), float(r['t_end'])
        f0, f1 = int(t0 * FPS), int(t1 * FPS)
        sel = avail[(avail >= f0) & (avail <= f1)]
        tasks.append({'sid': sid, 'code': code, 'sfx': sfx, 'seg': i,
                      'png_dir': png_dir, 'fidx': fidx, 'sel': sel,
                      'row': r, 'n_frames_total': len(frames)})

print(f'segment tasks: {len(tasks)}', flush=True)
done = fail = 0
for t in tasks:
    out = OUT_ROOT / str(t['sid']) / f"{t['sid']}-{t['code']}-{t['sfx']}" / f"seg{t['seg']}.npy"
    rel_id = f"{t['sid']}-{t['code']}-{t['sfx']}/seg{t['seg']}"
    if out.exists():
        done += 1
    else:
        try:
            sel = t['sel']
            if len(sel) == 0:
                fail += 1; continue
            idx = np.linspace(0, len(sel) - 1, min(N_FRAMES, len(sel))).astype(int)
            imgs = [Image.open(t['fidx'][int(sel[j])]).convert('RGB').resize((224, 224)) for j in idx]
            while len(imgs) < N_FRAMES:  # pad short segments by duplication
                imgs.append(imgs[-1])
            inputs = proc(imgs, return_tensors='pt').to(device)
            with torch.no_grad():
                h = model(**inputs).last_hidden_state
            feat = torch.cat([h.mean(1), h.std(1)], dim=-1).squeeze(0).cpu().numpy()
            out.parent.mkdir(parents=True, exist_ok=True)
            np.save(out, feat.astype(np.float32))
            done += 1
        except Exception as e:
            fail += 1
            print(f'FAIL {rel_id}: {e}', flush=True)
            continue
    r = t['row']
    meta_rows.append({'seg_id': rel_id, 'subject_id': t['sid'], 'strategy_code': t['code'],
                      'modality': t['sfx'], 't_start': r['t_start'], 't_end': r['t_end'],
                      'au_list': r['au_list'], 'emotion': r['emotion'], 'valence': r['valence'],
                      'expr_intensity': r['expr_intensity'], 'experiment': r['source_file']})
    if done % 100 == 0:
        print(f'progress done={done} fail={fail}', flush=True)

with open(WORK / 'features/videomae_seg_meta.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=list(meta_rows[0].keys()))
    w.writeheader(); w.writerows(meta_rows)
print(f'SEG_DONE done={done} fail={fail} meta={len(meta_rows)}', flush=True)
