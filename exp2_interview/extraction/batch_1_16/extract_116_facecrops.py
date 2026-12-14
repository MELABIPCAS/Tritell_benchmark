#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""extract_116_facecrops_v62.py: batch 1-16 segment-level mediapipe-aligned face crops (shared intermediate artifact)
method copied from v15a: mediapipe Tasks FaceDetector (blaze_face_short_range),
crop box expanded 30%, squared, resized to 224x224; NOFACE falls back to a center crop and is counted.
uniformly sample 12 frames within the window; for subject 16 expression, prefer -PNG per-frame files, otherwise decode the AVI with cv2.
output: features/face_crops_224_116_seg/{trial}/seg{N}/f{jj}.jpg (shared by face_v15/marlin/maedfer/hsemotion)
usage: python extract_116_facecrops_v62.py   (pure CPU)
"""

import os
RAW_VIDEOS = os.environ.get("RAW_VIDEOS", "/mnt/disk3/compressed_videos_raw")
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
DECEPTION_HOME = os.environ.get("DECEPTION_HOME", "/home/lijt/deception_work")

import os, sys, csv
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from collections import defaultdict
from pathlib import Path
import numpy as np
import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision

SRC = Path(RAW_VIDEOS)
WORK = Path(DECEPTION_WORK)
OUT = WORK / 'features/face_crops_224_116_seg'
OUT.mkdir(parents=True, exist_ok=True)
SIZE, MARGIN, FPS, N_FRAMES = 224, 0.30, 30.0, 12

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
    if box is None:  # fall back to a center square crop
        side = min(h, w)
        box = ((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2)
    x0, y0, x1, y1 = box
    return cv2.resize(img[y0:y1, x0:x1], (SIZE, SIZE), interpolation=cv2.INTER_LINEAR)


def png_index(vp):
    d = vp.parent / (vp.stem + '-PNG')
    if not d.is_dir():
        return None
    fidx = {}
    for p in d.iterdir():
        if p.suffix.lower() == '.png' and p.stem.isdigit():
            fidx[int(p.stem)] = p
    return fidx or None


def pick(f0, f1, avail):
    sel = avail[(avail >= f0) & (avail <= f1)]
    if len(sel) == 0:
        return []
    idx = np.linspace(0, len(sel) - 1, min(N_FRAMES, len(sel))).astype(int)
    return [int(sel[j]) for j in idx]


segs = list(csv.DictReader(open(WORK / 'splits/seg_master_1_16_exp2.csv', encoding='utf-8-sig')))
groups = defaultdict(list)
for r in segs:
    groups[r['video_path']].append(r)
print(f'segments={len(segs)} trials={len(groups)}', flush=True)

done = fail = noface_tot = 0
fails = []
for vp_rel, rows in groups.items():
    vp = SRC / vp_rel
    todo = []
    for r in rows:
        trial, seg = r['seg_id'].split('/')
        out_dir = OUT / trial / seg
        if out_dir.exists() and len(list(out_dir.glob('*.jpg'))) >= 8:
            done += 1
        else:
            todo.append((r, trial, seg, out_dir))
    if not todo:
        continue
    fidx = png_index(vp)
    try:
        if fidx is not None:
            avail = np.array(sorted(fidx.keys()))
            for r, trial, seg, out_dir in todo:
                f0, f1 = int(float(r['t_start']) * FPS), int(float(r['t_end']) * FPS)
                picks = pick(f0, f1, avail)
                if not picks:
                    raise RuntimeError(f'no png frames for {r["seg_id"]}')
                out_dir.mkdir(parents=True, exist_ok=True)
                nf = 0
                for j, fi in enumerate(picks):
                    img = cv2.imread(str(fidx[fi]))
                    if img is None:
                        continue
                    box = detect_box(img)
                    if box is None:
                        nf += 1
                    cv2.imwrite(str(out_dir / f'f{j:02d}.jpg'), crop224(img, box),
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
                noface_tot += nf
                done += 1
        else:
            cap = cv2.VideoCapture(str(vp))
            if not cap.isOpened():
                raise RuntimeError(f'cannot open {vp}')
            n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            avail = np.arange(max(n, 0))
            need = set()
            plan = []
            for r, trial, seg, out_dir in todo:
                f0, f1 = int(float(r['t_start']) * FPS), int(float(r['t_end']) * FPS)
                picks = pick(f0, f1, avail)
                if not picks:
                    raise RuntimeError(f'no frames for {r["seg_id"]} (n={n})')
                plan.append((r, trial, seg, out_dir, picks))
                need.update(picks)
            frames = {}
            i = 0
            last = max(need)
            while i <= last:
                ok, fr = cap.read()
                if not ok:
                    break
                if i in need:
                    frames[i] = fr
                i += 1
            cap.release()
            for r, trial, seg, out_dir, picks in plan:
                try:
                    imgs = [frames[fi] for fi in picks if fi in frames]
                    if len(imgs) < 4:
                        raise RuntimeError(f'too few frames ({len(imgs)})')
                    out_dir.mkdir(parents=True, exist_ok=True)
                    nf = 0
                    for j, img in enumerate(imgs):
                        box = detect_box(img)
                        if box is None:
                            nf += 1
                        cv2.imwrite(str(out_dir / f'f{j:02d}.jpg'), crop224(img, box),
                                    [cv2.IMWRITE_JPEG_QUALITY, 92])
                    noface_tot += nf
                    done += 1
                except Exception as e:
                    fail += 1
                    fails.append(r['seg_id'])
                    print(f'FAIL {r["seg_id"]}: {e}', flush=True)
    except Exception as e:
        for r, trial, seg, out_dir in todo:
            fail += 1
            fails.append(r['seg_id'])
        print(f'FAIL trial {vp_rel}: {e}', flush=True)
    print(f'progress done={done} fail={fail} noface={noface_tot} ({vp_rel})', flush=True)

print(f'fails: {fails}', flush=True)
print(f'FACECROPS_116_DONE done={done} fail={fail} noface_frames={noface_tot}', flush=True)
