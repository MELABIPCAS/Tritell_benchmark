#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v13: MLLM cross-modal guidance/gain experiment (zero-shot, test subjects only)
The three conditions:
  AVP-CoT    : real physio prompt + step-by-step reasoning instructions (expression->speech->physio->final judgment)
  AV-CoT     : no physio prompt + step-by-step reasoning (expression->speech->final judgment)
  AVP-shuffle: physio prompt replaced with data from a random other subject with the same strategy (causal intervention)
output: features/qwen_guide/results.csv (with full reasoning text)
prints GUIDE_DONE when done
"""

import os
RAW_VIDEOS = os.environ.get("RAW_VIDEOS", "/mnt/disk3/compressed_videos_raw")
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
HF_CACHE = os.environ.get("HF_CACHE", "/home/lijt/hf_cache")

import os, sys, csv, re, time, random
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = HF_CACHE
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '0,1'

import numpy as np
import torch
import soundfile as sf
from pathlib import Path
from collections import defaultdict
from transformers import AutoProcessor
try:
    from transformers import Qwen3OmniMoeThinkerForConditionalGeneration as Thinker
except ImportError:
    from transformers import Qwen3OmniMoeForConditionalGeneration as Thinker
from qwen_omni_utils import process_mm_info

WORK = Path(DECEPTION_WORK)
SRC = Path(RAW_VIDEOS)
OUT_DIR = WORK / 'features/qwen_guide'
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS = OUT_DIR / 'results.csv'
TMP = Path('/tmp/qwen_guide_audio'); TMP.mkdir(exist_ok=True)
MODEL_ID = 'Qwen/Qwen3-Omni-30B-A3B-Instruct'
FPS, N_FRAMES, MAX_NEW = 30.0, 16, 300
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
random.seed(0)

segs_all = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))
split = {int(r['subject_id']): r['split']
         for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
segs = [r for r in segs_all if split.get(int(r['subject_id'])) == 'test']
print(f'test segs={len(segs)}', flush=True)

physio = {}
with open(WORK / 'features/physio_features.csv', encoding='utf-8-sig') as f:
    rd = csv.DictReader(f)
    pkeys = [k for k in rd.fieldnames if k not in ('subject_id', 'strategy_code', 'modality')]
    for r in rd:
        physio[(int(r['subject_id']), r['strategy_code'], r['modality'])] = {
            k: (float(r[k]) if r[k] not in ('', None) else None) for k in pkeys}
_rest = defaultdict(list)
for (sid, code, mod), v in physio.items():
    if code == 'JX' and v.get('heart_rate_mean') is not None:
        _rest[sid].append(v['heart_rate_mean'])
rest_hr = {sid: sum(v) / len(v) for sid, v in _rest.items()}

def physio_text(sid, code, sfx):
    v = physio.get((sid, code, sfx))
    if not v or v.get('heart_rate_mean') is None:
        return None
    hr, hrs, ppg, spo2 = v['heart_rate_mean'], v.get('heart_rate_std'), v.get('ppg_std'), v.get('spo2_mean')
    hr0 = rest_hr.get(sid)
    rest_part = f', their personal rest mean HR {hr0:.0f} bpm (task-vs-rest change {hr - hr0:+.0f} bpm)' if hr0 else ''
    parts = [f'mean heart rate {hr:.0f} bpm{rest_part}']
    if hrs is not None: parts.append(f'heart-rate variability (std) {hrs:.2f}')
    if ppg is not None: parts.append(f'PPG pulse-wave fluctuation amplitude {ppg:.1f}')
    if spo2 is not None: parts.append(f'mean SpO2 {spo2:.1f}%')
    return '[Synchronized wrist-worn physiological data (trial-level statistics)]' + '; '.join(parts) + '.'

# shuffle pool: physio from a different subject with the same strategy
shuffle_pool = defaultdict(list)
for (sid, code, mod), v in physio.items():
    if code != 'JX' and v.get('heart_rate_mean') is not None:
        shuffle_pool[(code, mod)].append(sid)

def physio_text_shuffled(sid, code, sfx):
    cands = [s for s in shuffle_pool.get((code, sfx), []) if s != sid]
    if not cands:
        return None
    return physio_text(random.choice(cands), code, sfx)

def get_frames(sid, code, sfx, t0, t1, n=N_FRAMES):
    png_dir = SRC / '17-78' / str(sid) / f'{sid}-{code}-{sfx}' / f'{sid}-{code}-{sfx}-PNG'
    if not png_dir.exists():
        return []
    f0, f1 = int(t0 * FPS), int(t1 * FPS)
    cand = sorted((int(p.stem), p) for p in png_dir.iterdir() if p.stem.isdigit() and f0 <= int(p.stem) <= f1)
    if not cand:
        return []
    idx = np.linspace(0, len(cand) - 1, min(n, len(cand))).astype(int)
    return [str(cand[i][1]) for i in idx]

def get_audio(sid, code, sfx, t0, t1, tag):
    if sfx == 'voice':
        base = WORK / 'audio16k/standalone/17-78' / str(sid) / f'{sid}-{code}-voice' / f'{sid}-{code}-voice.wav'
    else:
        base = WORK / 'audio16k/video_tracks/17-78' / str(sid) / f'{sid}-{code}-{sfx}' / f'{sid}-{code}-{sfx}.wav'
    if not base.exists():
        return None
    try:
        y, sr = sf.read(str(base))
        if y.ndim > 1: y = y.mean(axis=1)
        clip = y[int(t0 * sr):int(t1 * sr)]
        if len(clip) < sr // 4: return None
        out = TMP / f'{tag}.wav'
        sf.write(str(out), clip, sr)
        return str(out)
    except Exception:
        return None

COT_HEAD = ('This is an experimental recording {mod} of a subject answering questions. The experiment has three situations:'
            '[Honest truth-telling (HTT)] The subject answers truthfully with no intent to deceive;'
            '[Deceptive truth-telling (DTT)] The subject tells the truth but with the intent to mislead/deceive the other person;'
            '[Falsehood-based deception (FBD)] The subject deceives the other person with fabricated lies.\n'
            'Please reason step by step like a behavior-analysis expert:\n'
            '{steps}'
            'The last line must contain only: final judgment: honest truth-telling (HTT) / deceptive truth-telling (DTT) / falsehood-based deception (FBD) (choose one of three)')
STEPS_PHYSIO = ('Step 1: analyze the person's facial expressions and body-movement cues in the scene (one sentence).\n'
                'Step 2: analyze the speech content and tone-of-voice cues (one sentence).\n'
                'Step 3: analyze the arousal level reflected by the physiological data (one sentence).\n')
STEPS_NOPHYSIO = ('Step 1: analyze the person's facial expressions and body-movement cues in the scene (one sentence).\n'
                  'Step 2: analyze the speech content and tone-of-voice cues (one sentence).\n')

def parse_pred(text):
    m = re.search(r'final judgment[::]\s*(.+)', text)
    t = (m.group(1) if m else text).strip().lower()
    # order matters: the full label names contain the generic keywords
    if 'falsehood' in t or 'fbd' in t: return 'JQ'
    if 'deceptive truth' in t or 'dtt' in t: return 'ZQ'
    if 'honest' in t or 'htt' in t: return 'CS'
    if 'decept' in t or 'lying' in t: return 'JQ'
    if 'truth' in t: return 'ZQ'
    return 'PARSE_FAIL'

print('loading model...', flush=True)
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = Thinker.from_pretrained(MODEL_ID, dtype='auto', device_map='auto', attn_implementation='sdpa')
model.eval()
print('model loaded', flush=True)

def run_one(cond, frames, audio_path, ptxt):
    content = []
    if frames: content.append({'type': 'video', 'video': frames})
    if audio_path: content.append({'type': 'audio', 'audio': audio_path})
    if not content: return None
    mod = ' video frames, the corresponding speech, and synchronized wrist-worn physiological data' if 'AVP' in cond else ' video frames and the corresponding speech'
    steps = STEPS_PHYSIO if 'AVP' in cond else STEPS_NOPHYSIO
    prompt = COT_HEAD.format(mod=mod, steps=steps)
    if 'AVP' in cond and ptxt:
        prompt = ptxt + '\n' + prompt
    content.append({'type': 'text', 'text': prompt})
    messages = [{'role': 'user', 'content': content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
    inputs = processor(text=text, audio=audios, images=images, videos=videos, return_tensors='pt', padding=True)
    inputs = {k: (v.to(model.device) if hasattr(v, 'to') else v) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=MAX_NEW, do_sample=False)
    gen = out[0, inputs['input_ids'].shape[1]:]
    return processor.tokenizer.decode(gen, skip_special_tokens=True).strip()

done_keys = set()
if RESULTS.exists():
    for r in csv.DictReader(open(RESULTS, encoding='utf-8-sig')):
        done_keys.add((r['seg_id'], r['condition']))
first_write = not RESULTS.exists()
fout = open(RESULTS, 'a', newline='', encoding='utf-8-sig')
writer = csv.DictWriter(fout, fieldnames=['seg_id', 'subject_id', 'strategy_code', 'modality',
                                          'condition', 'raw_output', 'pred3'])
if first_write: writer.writeheader(); fout.flush()

CONDS = ('AVP-CoT', 'AV-CoT', 'AVP-shuffle')
n_run = n_skip = n_fail = 0
t0 = time.time()
for i, r in enumerate(segs):
    sid, code, sfx = int(r['subject_id']), r['strategy_code'], r['modality']
    t_s, t_e = float(r['t_start']), float(r['t_end'])
    for cond in CONDS:
        if (r['seg_id'], cond) in done_keys:
            n_skip += 1; continue
        try:
            frames = get_frames(sid, code, sfx, t_s, t_e)
            audio = get_audio(sid, code, sfx, t_s, t_e, f'{i}_{cond}')
            ptxt = (physio_text_shuffled(sid, code, sfx) if cond == 'AVP-shuffle'
                    else physio_text(sid, code, sfx))
            if 'AVP' in cond and ptxt is None:
                n_fail += 1; continue
            raw = run_one(cond, frames, audio, ptxt)
            if raw is None:
                n_fail += 1; continue
            writer.writerow({'seg_id': r['seg_id'], 'subject_id': sid, 'strategy_code': code,
                             'modality': sfx, 'condition': cond, 'raw_output': raw,
                             'pred3': parse_pred(raw)})
            fout.flush()
            n_run += 1
        except Exception as e:
            print(f'FAIL {r["seg_id"]}/{cond}: {e}', flush=True)
            n_fail += 1
    if (i + 1) % 10 == 0:
        el = time.time() - t0
        print(f'progress {i+1}/{len(segs)} run={n_run} skip={n_skip} fail={n_fail} '
              f'elapsed={el/60:.1f}min eta={el/max(i+1,1)*(len(segs)-i-1)/60:.1f}min', flush=True)

# aggregate
from sklearn.metrics import accuracy_score, f1_score
rows = list(csv.DictReader(open(RESULTS, encoding='utf-8-sig')))
for cond in CONDS:
    rr = [x for x in rows if x['condition'] == cond and x['pred3'] in LABEL3]
    if not rr: continue
    y3 = [LABEL3[x['strategy_code']] for x in rr]; p3 = [LABEL3[x['pred3']] for x in rr]
    y2 = [LABEL2[x['strategy_code']] for x in rr]; p2 = [0 if v == 0 else 1 for v in p3]
    print(f'[{cond}] n={len(rr)} acc3={accuracy_score(y3,p3):.3f} f1_3={f1_score(y3,p3,average="macro"):.3f} '
          f'acc2={accuracy_score(y2,p2):.3f} f1_2={f1_score(y2,p2,average="macro"):.3f}', flush=True)
print('GUIDE_DONE', flush=True)
