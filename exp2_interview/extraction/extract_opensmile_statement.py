#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v42b: openSMILE features of statement-only windows (eGeMAPSv02 functionals, 88d)
input: audio16k/statement_windows/{all,voice}/{sid}-{code}-{mod}-stmt.wav
output: features/opensmile_stmt.csv (trial, sid, code, mod, dur, 88-dim features)
ends with V42B_DONE
usage: echo melab123 | sudo -S venv/bin/python extract_opensmile_stmt_v42b.py (CPU)
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import re
import numpy as np
import pandas as pd
import soundfile as sf
import opensmile
from pathlib import Path

WORK = Path(DECEPTION_WORK)
ROOT = WORK / 'audio16k/statement_windows'
OUT = WORK / 'features/opensmile_stmt.csv'

smile = opensmile.Smile(feature_set=opensmile.FeatureSet.eGeMAPSv02,
                        feature_level=opensmile.FeatureLevel.Functionals)
FEATS = list(smile.feature_names)
print(f'features={len(FEATS)}', flush=True)

rows = []
wavs = sorted(ROOT.rglob('*-stmt.wav'))
print('stmt wavs:', len(wavs), flush=True)
fail = 0
for i, wav in enumerate(wavs):
    m = re.match(r'(\d+)-(CS|JQ|ZQ)-(all|voice)-stmt$', wav.stem)
    if not m:
        continue
    sid, code, mod = int(m.group(1)), m.group(2), m.group(3)
    try:
        audio, sr = sf.read(str(wav))
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        v = smile.process_signal(audio, sr).iloc[0].values.astype(float)
        rows.append([f'{sid}-{code}-{mod}-stmt', sid, code, mod, len(audio) / sr] + list(v))
    except Exception as e:
        fail += 1
        print('fail:', wav.name, type(e).__name__, flush=True)
    if (i + 1) % 60 == 0:
        print(f'{i + 1}/{len(wavs)}', flush=True)

df = pd.DataFrame(rows, columns=['trial', 'sid', 'code', 'mod', 'dur'] + FEATS)
df.to_csv(OUT, index=False, encoding='utf-8-sig')
print('saved', OUT, df.shape, 'fail =', fail, flush=True)
print('V42B_DONE', flush=True)
