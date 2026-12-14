#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v18b：语音相位特征 v2（基于 v18 诊断改进）
诊断结论：录音是被试近讲麦克风，提问者语音不可见（能量包络只有一个语音突发=被试回答）。
因此：
  A) 应答潜伏期改用代理指标 onset_delay = 试次开始 → 首个语音突发起点
     （录制在提问前后开始，该延迟反映"听到问题→开口作答"的反应时）
  B) 回答内部停顿结构：对 standalone voice 音轨用细粒度 VAD（min_silence=150ms）
     提取 n_pauses / pause_mean / pause_max / pause_total / speech_ratio /
     articulation_ratio / burst_dur
输出：
  features/speech_onset_v18b.csv   onset_delay（all 音轨 + voice 音轨）
  features/voice_pause_v18b.csv   回答内停顿结构（voice 音轨，17-78 + 1-16）
日志输出 KW + FDR 组间检验，结尾 V18B_DONE
用法: venv/bin/python extract_speech_v18b.py
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import csv, re, warnings
import numpy as np
import soundfile as sf
from pathlib import Path
from scipy import stats as sstats
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
FEAT = WORK / 'features'
SR = 16000

def fdrcorrection(ps):
    ps = np.asarray(ps, dtype=float)
    n = len(ps)
    order = np.argsort(ps)
    ranked = ps[order] * n / (np.arange(n) + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    q = np.minimum(q, 1.0)
    q_full = np.empty(n); q_full[order] = q
    return q_full <= 0.05, q_full

# ---------------- VAD（silero，细粒度） ----------------
import torch
torch.set_num_threads(4)
silero, utils = torch.hub.load(repo_or_dir='snakers4/silero-vad', model='silero_vad',
                               force_reload=False, onnx=False, trust_repo=True)
(get_speech_timestamps, _, _, _, _) = utils

def vad_fine(y, sr):
    ts = get_speech_timestamps(torch.tensor(y, dtype=torch.float32), silero,
                               sampling_rate=sr, min_speech_duration_ms=120,
                               min_silence_duration_ms=150, speech_pad_ms=30)
    return [(t['start']/sr, t['end']/sr) for t in ts]

def load_wav(wav):
    y, sr = sf.read(str(wav))
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SR:
        import librosa
        y = librosa.resample(y.astype(np.float32), orig_sr=sr, target_sr=SR); sr = SR
    return y.astype(np.float32), sr

# ---------------- A) onset_delay：all 音轨 + voice 音轨 ----------------
onset_rows = []
sources = []
for wav in sorted((WORK / 'audio16k/video_tracks/17-78').rglob('*-all.wav')):
    m = re.match(r'(\d+)-(CS|JQ|ZQ)-all', wav.stem)
    if m:
        sources.append((wav, int(m.group(1)), m.group(2), 'all'))
for root in ('17-78', '1-16'):
    for wav in sorted((WORK / f'audio16k/standalone/{root}').rglob('*-voice.wav')):
        m = re.match(r'(\d+)-(CS|JQ|ZQ)-voice', wav.stem)
        if m:
            sources.append((wav, int(m.group(1)), m.group(2), f'voice-{root}'))
print(f'sources={len(sources)}', flush=True)

pause_rows = []
for i, (wav, sid, code, src) in enumerate(sources):
    try:
        y, sr = load_wav(wav)
        dur = len(y) / sr
        segs = vad_fine(y, sr)
        if not segs:
            continue
        onset = segs[0][0]
        onset_rows.append({'trial': wav.stem, 'subject_id': sid, 'strategy_code': code,
                           'source': src, 'trial_dur': round(dur, 3),
                           'onset_delay': round(onset, 3),
                           'onset_ratio': round(onset/dur, 4),
                           'n_speech_segs': len(segs),
                           'speech_total': round(sum(e-s for s, e in segs), 3)})
        # 回答主体 = 覆盖最大能量的连续区（用最长 seg 起止外扩为 burst）
        # 停顿结构：整个音轨内 seg 间隔（回答内停顿）
        pauses = [segs[j+1][0]-segs[j][1] for j in range(len(segs)-1)]
        speech_t = sum(e-s for s, e in segs)
        burst_start, burst_end = segs[0][0], segs[-1][1]
        pause_rows.append({'trial': wav.stem, 'subject_id': sid, 'strategy_code': code,
                           'source': src, 'burst_dur': round(burst_end-burst_start, 3),
                           'n_pauses': len(pauses),
                           'pause_mean': round(float(np.mean(pauses)), 3) if pauses else 0.0,
                           'pause_max': round(float(np.max(pauses)), 3) if pauses else 0.0,
                           'pause_total': round(float(np.sum(pauses)), 3) if pauses else 0.0,
                           'speech_ratio': round(speech_t/(burst_end-burst_start), 4) if burst_end > burst_start else '',
                           'speech_total': round(speech_t, 3),
                           'trial_dur': round(dur, 3)})
    except Exception as e:
        print(f'FAIL {wav.stem}: {e}', flush=True)
    if (i+1) % 60 == 0:
        print(f'{i+1}/{len(sources)}', flush=True)

for name, rows in (('speech_onset_v18b.csv', onset_rows), ('voice_pause_v18b.csv', pause_rows)):
    if rows:
        with open(FEAT / name, 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)
        print(f'{name}: n={len(rows)}', flush=True)

# ---------------- KW + FDR ----------------
def kw_report(rows, feats, tag):
    print(f'\n--- KW {tag} ---', flush=True)
    ps, names, meds = [], [], {}
    for f in feats:
        groups = {c: [float(r[f]) for r in rows
                      if r['strategy_code'] == c and r[f] not in ('', None)]
                  for c in ('CS', 'ZQ', 'JQ')}
        if all(len(v) >= 5 for v in groups.values()):
            h, p = sstats.kruskal(*groups.values())
            ps.append(p); names.append(f)
            meds[f] = {c: round(float(np.median(v)), 3) for c, v in groups.items()}
    if names:
        rej, q = fdrcorrection(ps)
        for j in np.argsort(q):
            sig = ' *显著*' if rej[j] else ''
            print(f'{names[j]}: p={ps[j]:.4f} q={q[j]:.4f}{sig} medians={meds[names[j]]}', flush=True)

kw_report(onset_rows, ['onset_delay', 'onset_ratio'], '应答潜伏期代理（onset_delay）')
kw_report([r for r in pause_rows if r['source'].startswith('voice')],
          ['burst_dur', 'n_pauses', 'pause_mean', 'pause_max', 'pause_total',
           'speech_ratio', 'speech_total'], '回答内停顿结构（voice 音轨）')

print('\nV18B_DONE', flush=True)
