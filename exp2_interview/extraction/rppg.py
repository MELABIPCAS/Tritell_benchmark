#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v10b: improved rPPG -- mediapipe FaceLandmarker-aligned ROIs (forehead + both cheeks) + POS
stream-process PNG frames of all 17-78 expression trials (no cropped images stored):
re-localize with the landmarker every 15 frames and reuse the box in between; ROI = upper forehead + left/right cheeks.
outputs features/rppg/rppg_hr_v2.csv, rppg_validation_v2.txt/png
"""

import os
RAW_VIDEOS = os.environ.get("RAW_VIDEOS", "/mnt/disk3/compressed_videos_raw")
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
DECEPTION_HOME = os.environ.get("DECEPTION_HOME", "/home/lijt/deception_work")

import os, sys, csv
os.environ['CUDA_VISIBLE_DEVICES'] = ''
import cv2
import numpy as np
from pathlib import Path
from scipy import signal
import mediapipe as mp
from mediapipe.tasks.python import vision

WORK = Path(DECEPTION_WORK)
SRC = Path(RAW_VIDEOS + '/17-78')
OUT = WORK / 'features/rppg'
OUT.mkdir(parents=True, exist_ok=True)
FPS, MAX_FRAMES = 30.0, 2700

opts = vision.FaceLandmarkerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=DECEPTION_HOME + '/mp_models/face_landmarker.task'),
    running_mode=vision.RunningMode.IMAGE, num_faces=1,
    min_face_detection_confidence=0.5)
lmk = vision.FaceLandmarker.create_from_options(opts)

# ROI indices in the mediapipe 478-point mesh: forehead (10, 67, 103, 109), cheeks (50, 205, 280, 425, 430)
FOREHEAD = [10, 151, 67, 103, 109]
CHEEK_L = [205, 50, 101, 118]
CHEEK_R = [425, 430, 280, 330]

def roi_from_landmarks(img, lm):
    h, w = img.shape[:2]
    pts = np.array([[p.x * w, p.y * h] for p in lm])
    def region(idx):
        p = pts[idx]
        x0, y0 = p.min(axis=0).astype(int); x1, y1 = p.max(axis=0).astype(int)
        pad = int(0.15 * max(x1 - x0, y1 - y0)) + 2
        x0, y0 = max(x0 - pad, 0), max(y0 - pad, 0)
        x1, y1 = min(x1 + pad, w), min(y1 + pad, h)
        return img[y0:y1, x0:x1]
    rois = [region(FOREHEAD), region(CHEEK_L), region(CHEEK_R)]
    rois = [r for r in rois if r.size > 0]
    if not rois:
        return None
    return np.mean([r.reshape(-1, 3).mean(axis=0) for r in rois], axis=0)  # BGR

def roi_means(png_paths):
    sigs, cached = [], None
    for i, fp in enumerate(png_paths):
        img = cv2.imread(str(fp))
        if img is None:
            continue
        if i % 15 == 0 or cached is None:
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            res = lmk.detect(mp_img)
            if res.face_landmarks:
                cached = res.face_landmarks[0]
        if cached is None:
            continue
        rgb = roi_from_landmarks(img, cached)
        if rgb is not None:
            sigs.append(rgb[::-1])  # BGR→RGB
    return np.array(sigs)

def pos_hr(rgb, fps=FPS):
    if len(rgb) < int(fps * 4):
        return None, 0.0
    X = rgb.astype(np.float64)
    win = int(fps * 1.6)
    S = np.zeros(len(X))
    for i in range(0, len(X) - win + 1):
        C = X[i:i + win]
        Cn = C / C.mean(axis=0)
        S1 = Cn[:, 1] - Cn[:, 2]
        S2 = Cn[:, 1] + Cn[:, 2] - 2 * Cn[:, 0]
        alpha = S1.std() / (S2.std() + 1e-8)
        if i == 0:
            S[i:i + win] = S1 + alpha * S2
        else:
            S[i + win - 1] = (S1 + alpha * S2)[-1]
    S = signal.detrend(S)
    S = S / (S.std() + 1e-8)
    b, a = signal.butter(4, [0.75 / (fps / 2), 3.5 / (fps / 2)], btype='band')
    Sf = signal.filtfilt(b, a, S)
    f, P = signal.welch(Sf, fs=fps, nperseg=min(len(Sf), int(fps * 30)))
    band = (f >= 0.75) & (f <= 3.5)
    if not band.any():
        return None, 0.0
    pk = int(np.argmax(P[band]))
    return float(f[band][pk] * 60.0), float(P[band][pk] / (P[band].sum() + 1e-12))

rows = []
trials = sorted(p for p in SRC.glob('*/*-expression') if p.is_dir())
for i, task in enumerate(trials):
    tag = task.name
    png_dir = task / f'{tag}-PNG'
    if not png_dir.exists():
        continue
    pngs = sorted(png_dir.iterdir(), key=lambda p: int(p.stem) if p.stem.isdigit() else 0)[:MAX_FRAMES]
    if len(pngs) < 120:
        continue
    try:
        rgb = roi_means(pngs)
        hr, snr = pos_hr(rgb)
        sid, code, sfx = tag.split('-')
        rows.append({'trial': tag, 'subject_id': sid, 'strategy_code': code, 'modality': sfx,
                     'n_frames': len(rgb), 'rppg_hr': hr, 'snr': snr})
    except Exception as e:
        print(f'FAIL {tag}: {e}', flush=True)
    if (i + 1) % 20 == 0:
        print(f'progress {i+1}/{len(trials)} rows={len(rows)}', flush=True)

with open(OUT / 'rppg_hr_v2.csv', 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.DictWriter(f, fieldnames=['trial', 'subject_id', 'strategy_code', 'modality',
                                      'n_frames', 'rppg_hr', 'snr'])
    w.writeheader(); w.writerows(rows)
print(f'rppg v2 trials={len(rows)}', flush=True)

physio = {}
for r in csv.DictReader(open(WORK / 'features/physio_features.csv', encoding='utf-8-sig')):
    if r.get('heart_rate_mean'):
        physio[(int(r['subject_id']), r['strategy_code'], r['modality'])] = float(r['heart_rate_mean'])
est, gt = [], []
for r in rows:
    if r['rppg_hr'] in (None, ''):
        continue
    k = (int(r['subject_id']), r['strategy_code'], r['modality'])
    if k in physio:
        est.append(float(r['rppg_hr'])); gt.append(physio[k])
est, gt = np.array(est), np.array(gt)
rep = []
if len(est) >= 10:
    mae = float(np.mean(np.abs(est - gt))); rmse = float(np.sqrt(np.mean((est - gt) ** 2)))
    pr = float(np.corrcoef(est, gt)[0, 1])
    bias = float(np.mean(est - gt)); loa = 1.96 * float(np.std(est - gt))
    rep = [f'n={len(est)}', f'MAE={mae:.2f} bpm', f'RMSE={rmse:.2f} bpm',
           f'Pearson r={pr:.3f}', f'Bland-Altman bias={bias:+.2f}, LoA=±{loa:.2f}']
    print('\n'.join(rep), flush=True)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    axes[0].scatter(gt, est, s=14, alpha=0.6)
    lim = [min(gt.min(), est.min()) - 3, max(gt.max(), est.max()) + 3]
    axes[0].plot(lim, lim, 'r--', lw=1)
    axes[0].set_xlabel('Finger clip HR (bpm)'); axes[0].set_ylabel('rPPG HR (bpm)')
    axes[0].set_title(f'rPPG v2 vs finger clip (r={pr:.2f}, MAE={mae:.1f})')
    mean = (gt + est) / 2; diff = est - gt
    axes[1].scatter(mean, diff, s=14, alpha=0.6)
    axes[1].axhline(bias, color='r', ls='--', lw=1)
    axes[1].axhline(bias + loa, color='gray', ls=':', lw=1)
    axes[1].axhline(bias - loa, color='gray', ls=':', lw=1)
    axes[1].set_xlabel('Mean HR (bpm)'); axes[1].set_ylabel('rPPG - finger clip (bpm)')
    axes[1].set_title('Bland-Altman (v2)')
    fig.tight_layout()
    fig.savefig(OUT / 'rppg_validation_v2.png', dpi=200)
with open(OUT / 'rppg_validation_v2.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(rep))
print('RPPG_V2_DONE', flush=True)
