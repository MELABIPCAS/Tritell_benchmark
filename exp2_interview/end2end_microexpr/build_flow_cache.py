#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v20：共享全脸光流缓存（供 STSTNet/BCDNN/MMNet 等微表情 SOTA 方法复用）
对每个标注片段：onset=首帧、apex=AU 幅度最大帧（无 npz 回退中帧），
在 224×224 对齐人脸上计算 Farneback 稠密光流（0-255 尺度输入），
保存 u / v / optical strain(os) / HSV 可视化(vis)。
输出: features/flow_full/{trial}__{seg}.npz  (u,v,os float16 224×224; vis uint8 224×224×3)
结尾打印 FLOW_V20_DONE
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv
import numpy as np
import cv2
from pathlib import Path

WORK = Path(DECEPTION_WORK)
CROPS = WORK / 'features/face_crops_224'
OUT = WORK / 'features/flow_full'
FRAMES = WORK / 'features/face_v15_seg_frames'
OUT.mkdir(exist_ok=True)

meta = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))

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

done = skip = 0
for i, r in enumerate(meta):
    trial = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}"
    seg = r['seg_id'].split('/')[-1]
    name = f'{trial}__{seg}'
    outp = OUT / f'{name}.npz'
    if outp.exists():
        done += 1
        continue
    files = sorted((CROPS / trial / seg).glob('*.jpg'))
    if len(files) < 4:
        skip += 1
        continue
    ai = apex_index(name, len(files))
    onset = cv2.imread(str(files[0]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    apex = cv2.imread(str(files[ai]), cv2.IMREAD_GRAYSCALE).astype(np.float32)
    flow = cv2.calcOpticalFlowFarneback(onset, apex, None, 0.5, 3, 15, 3, 5, 1.2, 0)
    u, v = flow[..., 0], flow[..., 1]
    ux, uy = np.gradient(u)
    vx, vy = np.gradient(v)
    os_ = np.sqrt(ux ** 2 + vy ** 2 + 0.25 * (uy + vx) ** 2)
    mag, ang = cv2.cartToPolar(u, v)
    hsv = np.zeros((*u.shape, 3), np.uint8)
    hsv[..., 0] = (ang * 180 / np.pi / 2).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = cv2.normalize(mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    vis = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    np.savez_compressed(outp, u=u.astype(np.float16), v=v.astype(np.float16),
                        os=os_.astype(np.float16), vis=vis)
    done += 1
    if done % 50 == 0:
        print(f'flow_full {done}', flush=True)

print(f'FLOW_V20_DONE done={done} skip={skip}', flush=True)
