#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""WavLM-large speech feature extraction (GPU). Extract mean-pooled features for all wav files under audio16k.
usage: python3 extract_wavlm.py <gpu_id>
output: ~/deception_work/features/wavlm/<relative path>.npy
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = DECEPTION_WORK + '/models'
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '0'
import numpy as np
import torch, soundfile as sf
from pathlib import Path
from transformers import Wav2Vec2FeatureExtractor, AutoModel

WORK = Path(DECEPTION_WORK)
AUDIO_ROOT = WORK / 'audio16k'
OUT_ROOT = WORK / 'features/wavlm'
OUT_ROOT.mkdir(parents=True, exist_ok=True)

device = 'cuda' if torch.cuda.is_available() else 'cpu'
print('loading WavLM-large on', device, flush=True)
proc = Wav2Vec2FeatureExtractor.from_pretrained('microsoft/wavlm-large')
model = AutoModel.from_pretrained('microsoft/wavlm-large').to(device).eval()

wavs = sorted(AUDIO_ROOT.rglob('*.wav'))
print(f'total wavs: {len(wavs)}', flush=True)
done = fail = 0
for i, wav in enumerate(wavs):
    rel = wav.relative_to(AUDIO_ROOT)
    out = OUT_ROOT / rel.with_suffix('.npy')
    if out.exists(): done += 1; continue
    try:
        audio, sr = sf.read(wav)
        if audio.ndim > 1: audio = audio.mean(axis=1)
        if len(audio) < 400:  # too short, skip
            fail += 1; continue
        # truncate beyond 60s (VRAM protection)
        audio = audio[:60 * 16000]
        inputs = proc(audio, sampling_rate=16000, return_tensors='pt').to(device)
        with torch.no_grad():
            h = model(**inputs).last_hidden_state  # [1, T, 1024]
        feat = torch.cat([h.mean(1), h.std(1)], dim=-1).squeeze(0).cpu().numpy()
        out.parent.mkdir(parents=True, exist_ok=True)
        np.save(out, feat.astype(np.float32))
        done += 1
    except Exception as e:
        fail += 1
        print(f'FAIL {rel}: {e}', flush=True)
    if (i + 1) % 50 == 0:
        print(f'progress {i+1}/{len(wavs)} done={done} fail={fail}', flush=True)
print(f'WAVLM_DONE done={done} fail={fail}', flush=True)
