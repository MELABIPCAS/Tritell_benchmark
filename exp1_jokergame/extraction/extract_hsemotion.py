#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Exp1 HSEmotion (EmotiEffNet-B0) feature extraction (360 samples)
- dynamic videos: uniform 12 frames (following the Exp2 face_v15 convention); static images: single frame
- face: mediapipe blaze detects the largest face (1.3x margin); falls back to a center crop on failure
- output: /home/lijt/exp1/feats_hsemotion/{name}.npz
  keys: prob_mean(8), prob_meanmax(16), emb_mean(1280), emb_meanmax(2560)
usage: CUDA_VISIBLE_DEVICES=0 python extract_exp1_hsemotion.py
ends with EXP1_HSEMOTION_DONE
"""

import os
DECEPTION_HOME = os.environ.get("DECEPTION_HOME", "/home/lijt/deception_work")
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")

import os, csv, time
import numpy as np
import cv2
import torch, torch.nn as nn
import inspect

# --- torch 2.15 compatibility patch (handoff note: weights_only=False + conv_s2d/aa patch) ---
_orig = torch.load
torch.load = lambda *a, **k: _orig(*a, **{**k, 'weights_only': False})
from hsemotion.facial_emotions import HSEmotionRecognizer
import mediapipe as mp
from torchvision import transforms

E1 = EXP1_OUT
OUT = f'{E1}/feats_hsemotion'
os.makedirs(OUT, exist_ok=True)
DEV = 'cuda' if torch.cuda.is_available() else 'cpu'
N_FRAMES = 12

fer = HSEmotionRecognizer(model_name='enet_b0_8_best_vgaf', device=DEV)
for m in fer.model.modules():
    try:
        src = inspect.getsource(type(m).forward)
    except Exception:
        continue
    if 'self.conv_s2d' in src and not hasattr(m, 'conv_s2d'):
        m.conv_s2d = None
    if 'self.aa' in src and not hasattr(m, 'aa'):
        m.aa = nn.Identity()

tfm = transforms.Compose([
    transforms.ToPILImage(),
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])

detector = None
if hasattr(mp, 'tasks'):
    _opts = mp.tasks.vision.FaceDetectorOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=DECEPTION_HOME + '/mp_models/blaze_face_short_range.tflite'),
        min_detection_confidence=0.3)
    detector = mp.tasks.vision.FaceDetector.create_from_options(_opts)

def face_crop(img):
    """img BGR np -> BGR face crop (with 1.3x margin); falls back to a center 80% crop on failure"""
    h, w = img.shape[:2]
    if detector is not None:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        res = detector.detect(mp_img)
        if res.detections:
            d = max(res.detections, key=lambda x: x.bounding_box.width * x.bounding_box.height)
            bb = d.bounding_box
            mx, my = int(bb.width * 0.15), int(bb.height * 0.15)
            x0, y0 = max(0, bb.origin_x - mx), max(0, bb.origin_y - my)
            x1, y1 = min(w, bb.origin_x + bb.width + mx), min(h, bb.origin_y + bb.height + my)
            if x1 > x0 and y1 > y0:
                return img[y0:y1, x0:x1]
    ch, cw = int(h * 0.8), int(w * 0.8)
    y0, x0 = (h - ch) // 2, (w - cw) // 2
    return img[y0:y0 + ch, x0:x0 + cw]

def frames_of(path, static, n=N_FRAMES):
    if static:
        img = cv2.imread(path)
        return [img] if img is not None else []
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(total - 1, 0), n).astype(int)
    out = []
    for i in idxs:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            out.append(fr)
    cap.release()
    return out

def emb_of(crop_bgr):
    x = tfm(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)).unsqueeze(0).to(DEV)
    with torch.no_grad():
        f = fer.model.forward_features(x)
        f = torch.mean(f, dim=(2, 3))
    return f.squeeze(0).cpu().numpy()

rows = list(csv.DictReader(open(f'{E1}/exp1_seg_meta.csv', encoding='utf-8-sig')))
t0 = time.time()
n_done = n_skip = n_fail = 0
for k, r in enumerate(rows):
    name = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}__seg0"
    out_f = f'{OUT}/{name}.npz'
    if os.path.exists(out_f):
        n_skip += 1
        continue
    try:
        frames = frames_of(r['file_path'], r['modality'] == 'static')
        if not frames:
            raise RuntimeError('no frames')
        probs, embs = [], []
        for fr in frames:
            crop = face_crop(fr)
            emo, logits = fer.predict_emotions(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB), logits=True)
            p = torch.softmax(torch.tensor(np.asarray(logits, dtype=np.float32)), dim=0).numpy()
            probs.append(p)
            embs.append(emb_of(crop))
        P, E = np.stack(probs), np.stack(embs)
        np.savez_compressed(out_f,
                            prob_mean=P.mean(0).astype(np.float32),
                            prob_meanmax=np.concatenate([P.mean(0), P.max(0)]).astype(np.float32),
                            emb_mean=E.mean(0).astype(np.float32),
                            emb_meanmax=np.concatenate([E.mean(0), E.max(0)]).astype(np.float32))
        n_done += 1
    except Exception as e:
        n_fail += 1
        print(f'FAIL {name}: {e}', flush=True)
    if (k + 1) % 40 == 0:
        print(f'progress {k+1}/{len(rows)} done={n_done} skip={n_skip} fail={n_fail} elapsed={time.time()-t0:.0f}s', flush=True)
print(f'EXP1_HSEMOTION_DONE done={n_done} skip={n_skip} fail={n_fail} elapsed={time.time()-t0:.0f}s', flush=True)
