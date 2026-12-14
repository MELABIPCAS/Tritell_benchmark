#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v15a: mediapipe face detection + aligned 224x224 crops (redo of all face-related work)
Two groups of outputs:
  A) 17-78 annotated segments: 553 segments x 12 frames -> features/face_crops_224/{seg_id}/f{j}.jpg
  B) 1-16 expression videos: 42 trials x 24 frames -> features/face_crops_224_116/{tag}/f{j}.jpg
detector: mediapipe Tasks FaceDetector (blaze_face_short_range),
crop box expanded 30%, squared, resized to 224x224. NOFACE falls back to a center crop and is recorded.
the log ends by printing CROPS_DONE
"""

import os
RAW_VIDEOS = os.environ.get("RAW_VIDEOS", "/mnt/disk3/compressed_videos_raw")
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
DECEPTION_HOME = os.environ.get("DECEPTION_HOME", "/home/lijt/deception_work")

import os, sys, csv, re
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import cv2
import numpy as np
from pathlib import Path
import mediapipe as mp
from mediapipe.tasks.python import vision

WORK = Path(DECEPTION_WORK)
SRC = Path(RAW_VIDEOS)
OUT_A = WORK / 'features/face_crops_224'
OUT_B = WORK / 'features/face_crops_224_116'
OUT_A.mkdir(parents=True, exist_ok=True)
OUT_B.mkdir(parents=True, exist_ok=True)
SIZE, MARGIN = 224, 0.30
FPS = 30.0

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
    if box is None:  # fallback: center square crop
        side = min(h, w)
        box = ((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)
    x0, y0, x1, y1 = box
    return cv2.resize(img[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)

# ---------- A: 17-78 annotated segments ----------
segs = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))
n_a = noface_a = 0
for i, r in enumerate(segs):
    sid, code, sfx = int(r['subject_id']), r['strategy_code'], r['modality']
    seg_id = r['seg_id']
    out_dir = OUT_A / seg_id
    if out_dir.exists() and len(list(out_dir.glob('*.jpg'))) >= 8:
        n_a += 1
        continue
    out_dir.mkdir(parents=True, exist_ok=True)
    png_dir = SRC / '17-78' / str(sid) / f'{sid}-{code}-{sfx}' / f'{sid}-{code}-{sfx}-PNG'
    if not png_dir.exists():
        continue
    t0, t1 = float(r['t_start']), float(r['t_end'])
    f0, f1 = int(t0 * FPS), int(t1 * FPS)
    cand = sorted((int(p.stem), p) for p in png_dir.iterdir()
                  if p.stem.isdigit() and f0 <= int(p.stem) <= f1)
    if not cand:
        continue
    idx = np.linspace(0, len(cand) - 1, min(12, len(cand))).astype(int)
    nf = 0
    for j, k in enumerate(idx):
        img = cv2.imread(str(cand[k][1]))
        if img is None:
            continue
        box = detect_box(img)
        if box is None:
            nf += 1
        cv2.imwrite(str(out_dir / f'f{j:02d}.jpg'), crop224(img, box),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
    noface_a += nf
    n_a += 1
    if (i + 1) % 50 == 0:
        print(f'[A] {i+1}/{len(segs)} noface={noface_a}', flush=True)
print(f'[A] segments={n_a} noface_frames={noface_a}', flush=True)

# ---------- B: 1-16 expression videos ----------
n_b = noface_b = 0
for subj in sorted(p for p in (SRC / '1-16').iterdir() if p.is_dir()):
    for avi in sorted(subj.glob('*-expression.avi')):
        m = re.match(r'(\d+)-(CS|JQ|ZQ)-expression\.avi', avi.name)
        if not m:
            continue
        tag = f'{m.group(1)}-{m.group(2)}-expression'
        out_dir = OUT_B / tag
        if out_dir.exists() and len(list(out_dir.glob('*.jpg'))) >= 16:
            n_b += 1
            continue
        out_dir.mkdir(parents=True, exist_ok=True)
        cap = cv2.VideoCapture(str(avi))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = np.linspace(0, max(n - 1, 0), min(24, n)).astype(int)
        nf = 0
        for j, fi in enumerate(idx):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
            ok, img = cap.read()
            if not ok:
                continue
            box = detect_box(img)
            if box is None:
                nf += 1
            cv2.imwrite(str(out_dir / f'f{j:02d}.jpg'), crop224(img, box),
                        [cv2.IMWRITE_JPEG_QUALITY, 92])
        cap.release()
        noface_b += nf
        n_b += 1
        print(f'[B] {tag} noface_cum={noface_b}', flush=True)
print(f'[B] trials={n_b} noface_frames={noface_b}', flush=True)
print('CROPS_DONE', flush=True)
