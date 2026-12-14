#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v36: feature extraction for acquisition-shortcut controls (IJCV checklist items 8/10)
Phase 1 (checklist 10 fixed windows): for each annotated segment, sample an [equal-length, random-position] control window within the same video,
    same 12-frame subsample + mediapipe detection crop 224x224 -> features/face_crops_224_fixedwin/{seg_id}/
Phase 2a (checklist 8 shuffled frames): shuffle frame order of face_crops_224, then MARLIN extraction -> features/marlin_seg_shuffled/
Phase 2b: MARLIN extraction on fixed-window crops -> features/marlin_seg_fixedwin/
the window should overlap the annotated window as little as possible (resample at most 10 times; accept overlap and count it if unavoidable).
ends with V36_DONE. Usage: venv/bin/python extract_marlin_v36.py <gpu>
"""

import os
RAW_VIDEOS = os.environ.get("RAW_VIDEOS", "/mnt/disk3/compressed_videos_raw")
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
DECEPTION_HOME = os.environ.get("DECEPTION_HOME", "/home/lijt/deception_work")
HF_CACHE = os.environ.get("HF_CACHE", "/home/lijt/hf_cache")

import os, sys, csv
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = HF_CACHE
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '0'
import cv2
import numpy as np
from pathlib import Path
from PIL import Image

WORK = Path(DECEPTION_WORK)
SRC = Path(RAW_VIDEOS)
FE = WORK / 'features'
CROPS = FE / 'face_crops_224'
CROPS_FW = FE / 'face_crops_224_fixedwin'
MAR_SHUF = FE / 'marlin_seg_shuffled'
MAR_FW = FE / 'marlin_seg_fixedwin'
for d in (CROPS_FW, MAR_SHUF, MAR_FW):
    d.mkdir(parents=True, exist_ok=True)
SIZE, MARGIN, FPS = 224, 0.30, 30.0

# ---------------- Phase 1: fixed-window cropping (CPU) ----------------
import mediapipe as mp
from mediapipe.tasks.python import vision
opts = vision.FaceDetectorOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=DECEPTION_HOME + '/mp_models/blaze_face_short_range.tflite'),
    min_detection_confidence=0.5)
detector = vision.FaceDetector.create_from_options(opts)

def detect_box(img):
    h, w = img.shape[:2]
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    res = detector.detect(mp_img)
    if not res.detections:
        return None
    bb = max(res.detections, key=lambda d: d.bounding_box.width * d.bounding_box.height).bounding_box
    cx, cy = bb.origin_x + bb.width / 2, bb.origin_y + bb.height / 2
    side = max(bb.width, bb.height) * (1 + MARGIN)
    x0 = int(max(cx - side / 2, 0)); y0 = int(max(cy - side / 2, 0))
    x1 = int(min(cx + side / 2, w)); y1 = int(min(cy + side / 2, h))
    return x0, y0, x1, y1

def crop224(img, box):
    h, w = img.shape[:2]
    if box is None:
        side = min(h, w)
        box = ((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)
    x0, y0, x1, y1 = box
    return cv2.resize(img[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)

segs = list(csv.DictReader(open(FE / 'videomae_seg_meta.csv', encoding='utf-8-sig')))
rng = np.random.default_rng(20261122)
n_fw = overlap_cnt = 0
for i, r in enumerate(segs):
    sid, code, sfx = int(r['subject_id']), r['strategy_code'], r['modality']
    seg_id = r['seg_id']
    out_dir = CROPS_FW / seg_id
    if out_dir.exists() and len(list(out_dir.glob('*.jpg'))) >= 8:
        n_fw += 1
        continue
    png_dir = SRC / '17-78' / str(sid) / f'{sid}-{code}-{sfx}' / f'{sid}-{code}-{sfx}-PNG'
    if not png_dir.exists():
        continue
    all_frames = sorted((int(p.stem), p) for p in png_dir.iterdir() if p.stem.isdigit())
    if not all_frames:
        continue
    T = all_frames[-1][0]
    f0, f1 = int(float(r['t_start']) * FPS), int(float(r['t_end']) * FPS)
    L = max(f1 - f0, 30)
    if T <= L + 30:
        continue  # video too short to fit a control window
    start = None
    for _ in range(10):
        c = int(rng.integers(0, T - L))
        if c + L < f0 or c > f1:  # no overlap
            start = c
            break
    if start is None:
        start = int(rng.integers(0, T - L))
        overlap_cnt += 1
    lo, hi = start, start + L
    cand = [(fn, p) for fn, p in all_frames if lo <= fn <= hi]
    if len(cand) < 4:
        continue
    out_dir.mkdir(parents=True, exist_ok=True)
    idx = np.linspace(0, len(cand) - 1, min(12, len(cand))).astype(int)
    for j, k in enumerate(idx):
        img = cv2.imread(str(cand[k][1]))
        if img is None:
            continue
        cv2.imwrite(str(out_dir / f'f{j:02d}.jpg'), crop224(img, detect_box(img)),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    n_fw += 1
    if (i + 1) % 50 == 0:
        print(f'[FW] {i+1}/{len(segs)} done={n_fw} overlap={overlap_cnt}', flush=True)
print(f'[FW] fixed-window crops done={n_fw} overlap_fallback={overlap_cnt}', flush=True)

# ---------------- Phase 2: MARLIN extraction (GPU) ----------------
import torch
from marlin_pytorch import Marlin
model = Marlin.from_online('marlin_vit_base_ytf').to('cuda').eval()
print('MARLIN loaded', flush=True)
WIN, STRIDE, BATCH = 16, 8, 8

def load_frames(d, shuffle=False):
    files = sorted(Path(d).glob('*.jpg'))
    if len(files) < 4:
        return None
    if shuffle:
        r = np.random.default_rng(12345)  # fixed seed: same permutation logic for all segments
        files = [files[k] for k in r.permutation(len(files))]
    imgs = [np.asarray(Image.open(f).convert('RGB'), dtype=np.float32) / 255.0 for f in files]
    arr = torch.from_numpy(np.stack(imgs))
    return arr.permute(3, 0, 1, 2).contiguous()

def windows(cthw):
    c, t, h, w = cthw.shape
    if t < WIN:
        pad = cthw[:, -1:].expand(c, WIN - t, h, w)
        cthw = torch.cat([cthw, pad], dim=1)
        t = WIN
    starts = list(range(0, t - WIN + 1, STRIDE)) or [0]
    return [cthw[:, s:s + WIN] for s in starts]

@torch.no_grad()
def embed(d, shuffle=False):
    cthw = load_frames(d, shuffle)
    if cthw is None:
        return None
    ws = windows(cthw)
    feats = []
    for i in range(0, len(ws), BATCH):
        x = torch.stack(ws[i:i + BATCH]).to('cuda')
        feats.append(model.extract_features(x, keep_seq=False).cpu().numpy())
    return np.concatenate(feats).mean(axis=0).astype(np.float32)

def run_marlin(crops_root, out_dir, shuffle):
    units = [(f'{t.name}__{s.name}', s)
             for t in sorted(p for p in Path(crops_root).iterdir() if p.is_dir())
             for s in sorted(p for p in t.iterdir() if p.is_dir())]
    done = fail = 0
    for i, (name, d) in enumerate(units):
        out_f = Path(out_dir) / f'{name}.npy'
        if out_f.exists():
            done += 1
            continue
        try:
            v = embed(d, shuffle)
            if v is None:
                fail += 1
                continue
            np.save(out_f, v)
            done += 1
        except Exception as e:
            print(f'FAIL {name}: {e}', flush=True)
            fail += 1
        if (i + 1) % 100 == 0:
            print(f'{Path(out_dir).name}: {i+1}/{len(units)} done={done} fail={fail}', flush=True)
    print(f'{Path(out_dir).name} FINISHED done={done} fail={fail}', flush=True)

run_marlin(CROPS, MAR_SHUF, shuffle=True)
run_marlin(CROPS_FW, MAR_FW, shuffle=False)
print('V36_DONE', flush=True)
