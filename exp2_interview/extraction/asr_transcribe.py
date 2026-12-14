#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v39: full ASR transcription of the main batch + content-level acoustic statistics
scope: main batch 17-78 CS/ZQ/JQ x all(video_tracks)/voice(standalone)
Outputs:
  features/transcripts/{sid}-{code}-{mod}.txt        <- text input for the Qwen pipeline
  features/transcripts_v39.jsonl                     <- per-word timestamps (for pause analysis)
  features/transcripts_v39.csv                       <- trial-level content metrics
statistics: strategy x condition KW + FDR; within-subject Wilcoxon pairing (same protocol as v33)
ends with V39_DONE. Usage: venv/bin/python asr_full_v39.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
HF_CACHE = os.environ.get("HF_CACHE", "/home/lijt/hf_cache")

import os, sys, json, csv
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = HF_CACHE
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '0'
from pathlib import Path
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel

WORK = Path(DECEPTION_WORK)
FE = WORK / 'features'
TDIR = FE / 'transcripts'
TDIR.mkdir(parents=True, exist_ok=True)

# enumerate trials
trials = []
for wav in sorted((WORK / 'audio16k/video_tracks/17-78').rglob('*-all.wav')):
    tag = wav.stem  # {sid}-{code}-all
    sid, code, mod = tag.split('-')
    if code in ('CS', 'ZQ', 'JQ'):
        trials.append((int(sid), code, 'all', wav))
for wav in sorted((WORK / 'audio16k/standalone/17-78').rglob('*-voice.wav')):
    tag = wav.stem
    sid, code, mod = tag.split('-')
    if code in ('CS', 'ZQ', 'JQ'):
        trials.append((int(sid), code, 'voice', wav))
print(f'trials={len(trials)}', flush=True)

model = WhisperModel('large-v3', device='cuda', compute_type='float16')
print('model loaded', flush=True)

PAUSE_TH = 0.30  # pause threshold 300ms
jsonl = open(FE / 'transcripts_v39.jsonl', 'w', encoding='utf-8')
rows = []
for i, (sid, code, mod, wav) in enumerate(trials):
    tag = f'{sid}-{code}-{mod}'
    try:
        audio, sr = sf.read(str(wav), dtype='float32')
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        segs, info = model.transcribe(audio, language='zh', vad_filter=True,
                                      vad_parameters=dict(min_silence_duration_ms=300),
                                      word_timestamps=True)
        words, seg_list = [], []
        for s in segs:
            seg_list.append(dict(start=round(s.start, 3), end=round(s.end, 3), text=s.text.strip()))
            for w in (s.words or []):
                words.append(dict(start=round(w.start, 3), end=round(w.end, 3), word=w.word))
        text = ''.join(s['text'] for s in seg_list)
        (TDIR / f'{tag}.txt').write_text(text, encoding='utf-8')
        # content-level metrics
        dur = info.duration
        if words:
            speech_dur = sum(w['end'] - w['start'] for w in words)
            onset = words[0]['start']
            # pauses: adjacent-word gaps > threshold
            gaps = [words[k+1]['start'] - words[k]['end'] for k in range(len(words)-1)]
            gaps = [g for g in gaps if g > PAUSE_TH]
            n_char = len(text.replace('，','').replace('。','').replace(' ',''))
            speech_rate = n_char / speech_dur if speech_dur > 0 else 0
            m = dict(trial=tag, sid=sid, code=code, mod=mod, duration=round(dur, 2),
                     n_words=len(words), n_char=n_char,
                     speech_dur=round(speech_dur, 3), onset_latency=round(onset, 3),
                     n_pauses=len(gaps), pause_dur=round(sum(gaps), 3),
                     max_pause=round(max(gaps), 3) if gaps else 0.0,
                     speech_rate=round(speech_rate, 3), text=text)
        else:
            m = dict(trial=tag, sid=sid, code=code, mod=mod, duration=round(dur, 2),
                     n_words=0, n_char=0, speech_dur=0, onset_latency=np.nan,
                     n_pauses=0, pause_dur=0, max_pause=0, speech_rate=0, text='')
        rows.append(m)
        jsonl.write(json.dumps(dict(trial=tag, sid=sid, code=code, mod=mod,
                                    segments=seg_list, words=words), ensure_ascii=False) + '\n')
    except Exception as e:
        print(f'FAIL {tag}: {e}', flush=True)
    if (i + 1) % 50 == 0:
        print(f'{i+1}/{len(trials)}', flush=True)
jsonl.close()

cols = ['trial', 'sid', 'code', 'mod', 'duration', 'n_words', 'n_char', 'speech_dur',
        'onset_latency', 'n_pauses', 'pause_dur', 'max_pause', 'speech_rate', 'text']
with open(FE / 'transcripts_v39.csv', 'w', encoding='utf-8-sig', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols)
    w.writeheader()
    for r in rows:
        w.writerow(r)
print(f'transcribed={len(rows)}', flush=True)

# ---------- Statistics ----------
import pandas as pd
from scipy.stats import kruskal, wilcoxon

df = pd.DataFrame(rows)
df = df[df.speech_dur > 0]
metrics = ['speech_dur', 'onset_latency', 'n_pauses', 'pause_dur', 'max_pause', 'speech_rate']
print('\n== strategy x condition medians ==', flush=True)
print(df.groupby(['mod', 'code'])[metrics].median().round(3).to_string(), flush=True)

def fdr_bh(p):
    p = np.asarray(p); n = len(p); o = np.argsort(p)
    q = np.empty(n); cummin = 1.0
    for i in range(n - 1, -1, -1):
        cummin = min(cummin, p[o[i]] * n / (i + 1)); q[o[i]] = cummin
    return q

print('\n== KW tests (stratified by condition) ==', flush=True)
stat_rows = []
for mod in ['all', 'voice']:
    d = df[df.mod == mod]
    for met in metrics:
        groups = [d[d.code == c][met].values for c in ['CS', 'ZQ', 'JQ']]
        if all(len(g) > 3 for g in groups):
            H, p = kruskal(*groups)
            stat_rows.append(dict(mod=mod, metric=met, H=round(H, 3), p=p))
            print(f'  [{mod}] {met}: H={H:.2f} p={p:.4f}', flush=True)
if stat_rows:
    q = fdr_bh([r['p'] for r in stat_rows])
    for r, qv in zip(stat_rows, q):
        r['q'] = round(float(qv), 4)
    pd.DataFrame(stat_rows).to_csv(FE / 'transcripts_v39_kw.csv', index=False)

print('\n== within-subject Wilcoxon pairing ==', flush=True)
pair_rows = []
for mod in ['all', 'voice']:
    d = df[df.mod == mod]
    for met in metrics:
        pt = d.pivot_table(index='sid', columns='code', values=met, aggfunc='median')
        for a, b in [('CS', 'ZQ'), ('CS', 'JQ'), ('ZQ', 'JQ')]:
            dd = pt[[a, b]].dropna()
            diff = dd[b] - dd[a]
            nz = diff[diff != 0]
            if len(nz) >= 8:
                w = wilcoxon(dd[b], dd[a])
                ranks = pd.Series(np.abs(nz)).rank().values
                r = float((ranks[(nz > 0).values].sum() - ranks[(nz < 0).values].sum()) / ranks.sum())
                pair_rows.append(dict(mod=mod, metric=met, pair=f'{a}→{b}', n=len(dd),
                                      med_a=round(dd[a].median(), 3), med_b=round(dd[b].median(), 3),
                                      p=round(w.pvalue, 4), r=round(r, 3)))
                print(f'  [{mod}] {met} {a}→{b}: n={len(dd)} {dd[a].median():.2f}→{dd[b].median():.2f} p={w.pvalue:.4f} r={r:.2f}', flush=True)
pd.DataFrame(pair_rows).to_csv(FE / 'transcripts_v39_paired.csv', index=False)
print('V39_DONE', flush=True)
