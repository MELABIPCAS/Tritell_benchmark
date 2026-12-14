#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v20d-prep: FGRL patch cache construction (mediapipe instead of dlib)
flow replicates the official FGRL dataset.__getitem__:
  onset/apex frames (224 aligned faces) -> unit_preprocessing(256) -> MagNet(amp=2.0, evaluate)
  -> on the magnified output (grayscale 128), detect with mediapipe FaceLandmarker and map to the dlib 68-point
    eyebrows(10) + mouth(20) = 30 nodes -> take 30 7x7 patches on shape_representation(128)
output: features/fgrl_patches/{trial}__{seg}.npy  (30,7,7) float32
note: the official training augments by randomly sampling amp_factor; the cache fixes amp=2.0 (the official test value),
     at the cost of losing that augmentation; noted in the report.
ends with FGRL_PREP_DONE
usage: venv/bin/python build_fgrl_patches_v20d.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
DECEPTION_HOME = os.environ.get("DECEPTION_HOME", "/home/lijt/deception_work")

import os, sys, csv
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '8'
sys.path.insert(0, '/home/lijt/repos/soat/FGRL')
os.chdir('/home/lijt/repos/soat/FGRL')  # magnet weights are loaded via a relative path
import numpy as np
import cv2
import torch
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from pathlib import Path
from dataloader.magnet import MagNet
from dataloader.dataset import unit_preprocessing, magnify_postprocessing, unit_postprocessing
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
CROPS = WORK / 'features/face_crops_224'
FRAMES = WORK / 'features/face_v15_seg_frames'
OUT = WORK / 'features/fgrl_patches'
OUT.mkdir(exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'

# mediapipe 468 points -> the 30 FGRL nodes among dlib 68 points (eyebrows 17-26 + mouth 48-67)
MP_NODES = [70, 63, 105, 66, 107,            # right eyebrow (dlib 17-21)
            336, 296, 334, 293, 300,         # left eyebrow (dlib 22-26)
            61, 185, 40, 39, 37, 0,          # upper outer lip (dlib 48-53)
            267, 269, 270, 409, 291, 375,    # lower outer lip (dlib 54-59)
            78, 95, 88, 178,                 # upper inner lip (dlib 60-63)
            14, 317, 402, 318]               # lower inner lip (dlib 64-67)

landmarker = mp_vision.FaceLandmarker.create_from_options(mp_vision.FaceLandmarkerOptions(
    base_options=mp_python.BaseOptions(model_asset_path=DECEPTION_HOME + '/mp_models/face_landmarker.task'),
    running_mode=mp_vision.RunningMode.IMAGE, num_faces=1))

def apex_index(name, n):
    npz = FRAMES / f'{name}.npz'
    if npz.exists():
        try:
            aus = np.load(npz)['aus']
            if len(aus) == n and n > 1:
                return int(np.argmax(np.abs(aus - aus[0]).sum(1)))
        except Exception:
            pass
    return n // 2

def get_patches(point):
    return point[0] - 3, point[0] + 4, point[1] - 3, point[1] + 4

magnet = MagNet().to(DEV)
magnet.load_state_dict(torch.load('dataloader/weight/magnet.pth', map_location=DEV))
magnet.eval()

meta = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))
done = skip = 0
for i, r in enumerate(meta):
    trial = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}"
    seg = r['seg_id'].split('/')[-1]
    name = f'{trial}__{seg}'
    outp = OUT / f'{name}.npy'
    if outp.exists():
        done += 1
        continue
    files = sorted((CROPS / trial / seg).glob('*.jpg'))
    if len(files) < 4:
        skip += 1
        continue
    ai = apex_index(name, len(files))
    onset = cv2.imread(str(files[0]))
    apex = cv2.imread(str(files[ai]))
    if onset is None or apex is None:
        skip += 1
        continue
    onset_t = unit_preprocessing(onset).to(DEV)
    apex_t = unit_preprocessing(apex).to(DEV)
    with torch.no_grad():
        shape_rep, magnify = magnet(batch_A=onset_t, batch_B=apex_t, batch_C=None,
                                    batch_M=None, amp_factor=2.0, mode='evaluate')
    magnify = magnify_postprocessing(magnify.to('cpu'))       # 128x128 uint8 grayscale
    shape_rep = unit_postprocessing(shape_rep.to('cpu'))      # 128×128 float
    rgb = cv2.cvtColor(magnify, cv2.COLOR_GRAY2RGB)
    res = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    if not res.face_landmarks:
        skip += 1
        continue
    lms = res.face_landmarks[0]
    H = W = 128
    points = [(int(lm.x * (W - 1)), int(lm.y * (H - 1))) for lm in (lms[j] for j in MP_NODES)]
    patches = []
    for (px, py) in points:
        # Consistent with official get_patches/dataset slicing: point[0] is used as the first-dim index
        sx, ex = max(0, min(px - 3, 126)), max(1, min(px + 4, 127))
        sy, ey = max(0, min(py - 3, 126)), max(1, min(py + 4, 127))
        if ex <= sx:
            ex = sx + 1
        if ey <= sy:
            ey = sy + 1
        patch = shape_rep[sx:ex, sy:ey]
        patch = cv2.resize(patch, (7, 7), interpolation=cv2.INTER_LINEAR)
        patches.append(patch)
    np.save(outp, np.stack(patches).astype(np.float32))       # (30,7,7)
    done += 1
    if done % 50 == 0:
        print(f'fgrl {done}', flush=True)

print(f'FGRL_PREP_DONE done={done} skip={skip}', flush=True)
