#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v42a: cut out statement-only audio windows (onset_latency -> onset+speech_dur)
input: features/transcripts_v39.csv + audio16k/{video_tracks,standalone}/17-78/**/{sid}-{code}-{mod}.wav
output: audio16k/statement_windows/{mod}/{sid}-{code}-{mod}-stmt.wav (16k mono)
skipped: 3 contaminated trials; abnormal trials with windows <0.3s are registered.
ends with V42A_DONE
usage: venv/bin/python cut_statement_v42a.py (pure CPU, disk writes need sudo)
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv, re
import numpy as np
import soundfile as sf
from pathlib import Path

WORK = Path(DECEPTION_WORK)
FE = WORK / 'features'
OUT = WORK / 'audio16k/statement_windows'
CONTAM = {('58', 'ZQ', 'voice'), ('61', 'JQ', 'voice'), ('75', 'ZQ', 'voice')}
PAD = 0.05  # 50ms margin on each side of the window to avoid cutting leading/trailing phonemes

wav_dirs = {'all': WORK / 'audio16k/video_tracks/17-78',
            'voice': WORK / 'audio16k/standalone/17-78'}
wav_map = {}
for mod, d in wav_dirs.items():
    for wav in d.rglob(f'*-{mod}.wav'):
        m = re.match(r'(\d+)-(CS|JQ|ZQ)-' + mod + r'$', wav.stem)
        if m:
            wav_map[(int(m.group(1)), m.group(2), mod)] = wav

n_ok, n_skip, skipped = 0, 0, []
with open(FE / 'transcripts_v39.csv', encoding='utf-8-sig') as f:
    for r in csv.DictReader(f):
        key3 = (r['sid'], r['code'], r['mod'])
        if key3 in CONTAM:
            continue
        try:
            onset, dur = float(r['onset_latency']), float(r['speech_dur'])
        except (TypeError, ValueError):
            continue
        if dur > 10 or dur < 0.3:
            n_skip += 1; skipped.append((r['trial'], dur)); continue
        wav = wav_map.get((int(r['sid']), r['code'], r['mod']))
        if wav is None:
            n_skip += 1; skipped.append((r['trial'], 'no-wav')); continue
        audio, sr = sf.read(str(wav), dtype='float32')
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        i0 = max(0, int((onset - PAD) * sr)); i1 = min(len(audio), int((onset + dur + PAD) * sr))
        if i1 - i0 < int(0.2 * sr):
            n_skip += 1; skipped.append((r['trial'], 'too-short')); continue
        od = OUT / r['mod']; od.mkdir(parents=True, exist_ok=True)
        sf.write(str(od / f"{r['sid']}-{r['code']}-{r['mod']}-stmt.wav"), audio[i0:i1], sr)
        n_ok += 1

print(f'cut ok: {n_ok}, skipped: {n_skip}')
for t, why in skipped:
    print('  skip:', t, why)
print('V42A_DONE', flush=True)
