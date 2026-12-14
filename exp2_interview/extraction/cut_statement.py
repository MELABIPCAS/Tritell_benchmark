#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v42a：切出纯陈述窗口音频（onset_latency → onset+speech_dur）
输入：features/transcripts_v39.csv + audio16k/{video_tracks,standalone}/17-78/**/{sid}-{code}-{mod}.wav
输出：audio16k/statement_windows/{mod}/{sid}-{code}-{mod}-stmt.wav（16k mono）
跳过：3 个污染试次；窗口 <0.3s 的异常试次登记。
结尾 V42A_DONE
用法: venv/bin/python cut_statement_v42a.py（纯CPU，写盘需 sudo）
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
PAD = 0.05  # 窗口两侧各留 50ms 余量，避免切掉首尾音素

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
