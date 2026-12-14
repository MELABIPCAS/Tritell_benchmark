#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-Omni zero-shot deception-detection baseline (W2 main task)
usage: python qwen_zeroshot.py <gpu_ids, e.g. 0,1>
input: features/videomae_seg_meta.csv (553 annotated segments)
conditions: V=video frames only / A=audio only / AV=frames+audio
output: features/qwen_zeroshot/results.csv (appended per item, resumable)
     prints acc/F1 per condition x full-set/test-set at the end (3-class + binary)
"""

import os
RAW_VIDEOS = os.environ.get("RAW_VIDEOS", "/mnt/disk3/compressed_videos_raw")
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
HF_CACHE = os.environ.get("HF_CACHE", "/home/lijt/hf_cache")

import os, sys, csv, re, time
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = HF_CACHE  # the data disk is vfat with a 4GB per-file limit; large models must live on the ext4 main disk
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '0,1'

import numpy as np
import torch
import soundfile as sf
from pathlib import Path
from transformers import AutoProcessor
try:
    from transformers import Qwen3OmniMoeThinkerForConditionalGeneration as Thinker
    print('using Qwen3OmniMoeThinkerForConditionalGeneration', flush=True)
except ImportError:
    from transformers import Qwen3OmniMoeForConditionalGeneration as Thinker
    print('fallback to Qwen3OmniMoeForConditionalGeneration', flush=True)
from qwen_omni_utils import process_mm_info

WORK = Path(DECEPTION_WORK)
SRC = Path(RAW_VIDEOS)
OUT_DIR = WORK / 'features/qwen_zeroshot'
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS = OUT_DIR / 'results.csv'
TMP_AUDIO = Path('/tmp/qwen_seg_audio'); TMP_AUDIO.mkdir(exist_ok=True)
MODEL_ID = 'Qwen/Qwen3-Omni-30B-A3B-Instruct'
FPS = 30.0
N_FRAMES = 16
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}

# ---------------- Data ----------------
segs = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))
split = {int(r['subject_id']): r['split']
         for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}

# ---------------- Physio data (for AVP physio-anchored prompts) ----------------
physio = {}
pkeys = None
with open(WORK / 'features/physio_features.csv', encoding='utf-8-sig') as f:
    rd = csv.DictReader(f)
    pkeys = [k for k in rd.fieldnames if k not in ('subject_id', 'strategy_code', 'modality')]
    for r in rd:
        physio[(int(r['subject_id']), r['strategy_code'], r['modality'])] = {
            k: (float(r[k]) if r[k] not in ('', None) else None) for k in pkeys}
from collections import defaultdict
_rest = defaultdict(list)
for (sid, code, mod), v in physio.items():
    if code == 'JX' and v.get('heart_rate_mean') is not None:
        _rest[sid].append(v['heart_rate_mean'])
rest_hr = {sid: sum(v) / len(v) for sid, v in _rest.items()}

def build_physio_text(sid, code, sfx):
    v = physio.get((sid, code, sfx))
    if not v or v.get('heart_rate_mean') is None:
        return None
    hr, hrs = v['heart_rate_mean'], v.get('heart_rate_std')
    ppg, spo2 = v.get('ppg_std'), v.get('spo2_mean')
    hr0 = rest_hr.get(sid)
    rest_part = f', their personal rest mean HR {hr0:.0f} bpm (task-vs-rest change {hr - hr0:+.0f} bpm)' if hr0 else ''
    parts = [f'mean heart rate {hr:.0f} bpm{rest_part}']
    if hrs is not None:
        parts.append(f'heart-rate variability (std) {hrs:.2f}')
    if ppg is not None:
        parts.append(f'PPG pulse-wave fluctuation amplitude {ppg:.1f}')
    if spo2 is not None:
        parts.append(f'mean SpO2 {spo2:.1f}%')
    return '[Synchronized wrist-worn physiological data (trial-level statistics)]' + '; '.join(parts) + '.'

done_keys = set()
if RESULTS.exists():
    for r in csv.DictReader(open(RESULTS, encoding='utf-8-sig')):
        done_keys.add((r['seg_id'], r['condition']))

def get_frames(sid, code, sfx, t0, t1, n=N_FRAMES):
    png_dir = SRC / '17-78' / str(sid) / f'{sid}-{code}-{sfx}' / f'{sid}-{code}-{sfx}-PNG'
    if not png_dir.exists():
        png_dir = SRC / '1-16' / f'{sid:03d}' / f'{sid}-{code}-{sfx}' / f'{sid}-{code}-{sfx}-PNG'
    if png_dir.exists():
        f0, f1 = int(t0 * FPS), int(t1 * FPS)
        cand = []
        for fp in png_dir.iterdir():
            try:
                k = int(fp.stem)
            except ValueError:
                continue
            if f0 <= k <= f1:
                cand.append((k, fp))
        cand.sort()
        if not cand:
            return []
        idx = np.linspace(0, len(cand) - 1, min(n, len(cand))).astype(int)
        return [str(cand[i][1]) for i in idx]
    # v62: decode 1-16 flat AVIs with cv2
    avi = SRC / '1-16' / f'{sid:03d}' / f'{sid}-{code}-{sfx}.avi'
    if not avi.exists():
        return []
    import cv2
    f0, f1 = int(t0 * FPS), int(t1 * FPS)
    cap = cv2.VideoCapture(str(avi))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    cand = [k for k in range(max(f0, 0), min(f1, total - 1) + 1)]
    if not cand:
        cap.release()
        return []
    idx = np.linspace(0, len(cand) - 1, min(n, len(cand))).astype(int)
    sel = [cand[i] for i in idx]
    TMP_IMG = WORK / 'features/qwen_zeroshot/tmp_img'
    TMP_IMG.mkdir(parents=True, exist_ok=True)
    out = []
    for k in sel:
        cap.set(cv2.CAP_PROP_POS_FRAMES, k)
        ok, frame = cap.read()
        if ok:
            p = str(TMP_IMG / f'{sid}-{code}-{sfx}-{k}.jpg')
            cv2.imwrite(p, frame)
            out.append(p)
    cap.release()
    return out

def get_audio(sid, code, sfx, t0, t1, tag):
    if sfx == 'voice':
        base = WORK / 'audio16k/standalone/17-78' / str(sid) / f'{sid}-{code}-voice' / f'{sid}-{code}-voice.wav'
        if not base.exists():
            base = WORK / 'audio16k/standalone/1-16' / f'{sid:03d}' / f'{sid}-{code}-voice.wav'
    else:
        base = WORK / 'audio16k/video_tracks/17-78' / str(sid) / f'{sid}-{code}-{sfx}' / f'{sid}-{code}-{sfx}.wav'
        if not base.exists():
            base = WORK / 'audio16k/video_tracks/1-16' / f'{sid:03d}' / f'{sid}-{code}-{sfx}.wav'
    if not base.exists():
        return None
    try:
        y, sr = sf.read(str(base))
        if y.ndim > 1:
            y = y.mean(axis=1)
        clip = y[int(t0 * sr):int(t1 * sr)]
        if len(clip) < sr // 4:      # shorter than 0.25s is invalid
            return None
        out = TMP_AUDIO / f'{tag}.wav'
        sf.write(str(out), clip, sr)
        return str(out)
    except Exception as e:
        print(f'AUDIO_FAIL {tag}: {e}', flush=True)
        return None

PROMPT_TMPL = (
    'This is an experimental recording {mod} of a subject answering questions. The experiment has three situations:'
    '[Honest truth-telling (HTT)] The subject answers truthfully with no intent to deceive;'
    '[Deceptive truth-telling (DTT)] The subject tells the truth but with the intent to mislead/deceive the other person;'
    '[Falsehood-based deception (FBD)] The subject deceives the other person with fabricated lies.'
    'Based on the {cue}, judge: which of the three situations does this subject most likely belong to?\n'
    'Output only one of the following three labels, nothing else: honest truth-telling (HTT) / deceptive truth-telling (DTT) / falsehood-based deception (FBD)'
)

def parse_pred(text):
    t = text.strip().lower()
    # order matters: the full label names contain the generic keywords
    if 'falsehood' in t or 'fbd' in t:
        return 'JQ'
    if 'deceptive truth' in t or 'dtt' in t:
        return 'ZQ'
    if 'honest' in t or 'htt' in t:
        return 'CS'
    if 'decept' in t or 'lying' in t:
        return 'JQ'
    if 'truth' in t:
        return 'ZQ'
    return 'PARSE_FAIL'

# ---------------- Model ----------------
print('loading model...', flush=True)
t_load = time.time()
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = Thinker.from_pretrained(MODEL_ID, dtype='auto', device_map='auto',
                                attn_implementation='sdpa')
model.eval()
print(f'model loaded in {time.time()-t_load:.0f}s', flush=True)

def run_one(cond, frames, audio_path, physio_txt=None):
    content = []
    if cond in ('V', 'AV', 'AVP') and frames:
        content.append({'type': 'video', 'video': frames})
    if cond in ('A', 'AV', 'AVP') and audio_path:
        content.append({'type': 'audio', 'audio': audio_path})
    if not content:
        return None
    mod = {'V': ' consecutive frames', 'A': ' speech', 'AV': ' video frames and the corresponding speech',
           'AVP': ' video frames, the corresponding speech, and synchronized wrist-worn physiological data'}[cond]
    cue = {'V': "the person's facial expressions, body movements and the scene", 'A': 'speech content, tone of voice and pauses',
           'AV': 'facial expressions, body movements, speech content and tone of voice',
           'AVP': 'facial expressions, body movements, speech content, tone of voice, and physiological responses such as heart rate/PPG (e.g., arousal changes relative to rest)'}[cond]
    prompt = PROMPT_TMPL.format(mod=mod, cue=cue)
    if cond == 'AVP' and physio_txt:
        prompt = physio_txt + '\n' + prompt
    content.append({'type': 'text', 'text': prompt})
    messages = [{'role': 'user', 'content': content}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
    inputs = processor(text=text, audio=audios, images=images, videos=videos,
                       return_tensors='pt', padding=True)
    inputs = {k: (v.to(model.device) if hasattr(v, 'to') else v) for k, v in inputs.items()}
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
    gen = out[0, inputs['input_ids'].shape[1]:]
    return processor.tokenizer.decode(gen, skip_special_tokens=True).strip()

# ---------------- Main loop ----------------
n_run = n_skip = n_fail = 0
t_start_all = time.time()
first_write = not RESULTS.exists()
fout = open(RESULTS, 'a', newline='', encoding='utf-8-sig')
writer = csv.DictWriter(fout, fieldnames=['seg_id', 'subject_id', 'strategy_code', 'modality',
                                          'condition', 'raw_output', 'pred3', 'split',
                                          't_start', 't_end'])
if first_write:
    writer.writeheader(); fout.flush()

for i, r in enumerate(segs):
    sid, code, sfx = int(r['subject_id']), r['strategy_code'], r['modality']
    t0, t1 = float(r['t_start']), float(r['t_end'])
    frames = audio_path = physio_txt = None
    for cond in ('V', 'A', 'AV', 'AVP'):
        key = (r['seg_id'], cond)
        if key in done_keys:
            n_skip += 1
            continue
        if cond in ('V', 'AV', 'AVP') and frames is None:
            frames = get_frames(sid, code, sfx, t0, t1)
        if cond in ('A', 'AV', 'AVP') and audio_path is None:
            audio_path = get_audio(sid, code, sfx, t0, t1, tag=f"{sid}-{code}-{sfx}-{r['seg_id'].split('/')[-1]}")
        if cond == 'AVP' and physio_txt is None:
            physio_txt = build_physio_text(sid, code, sfx)
            if physio_txt is None:
                n_fail += 1
                continue
        try:
            raw = run_one(cond, frames, audio_path, physio_txt)
            if raw is None:
                n_fail += 1
                continue
            writer.writerow({'seg_id': r['seg_id'], 'subject_id': sid, 'strategy_code': code,
                             'modality': sfx, 'condition': cond, 'raw_output': raw,
                             'pred3': parse_pred(raw), 'split': split.get(sid, '?'),
                             't_start': r['t_start'], 't_end': r['t_end']})
            fout.flush()
            n_run += 1
        except Exception as e:
            n_fail += 1
            print(f'FAIL {key}: {e}', flush=True)
    if (i + 1) % 20 == 0:
        el = time.time() - t_start_all
        print(f'progress seg {i+1}/{len(segs)} run={n_run} skip={n_skip} fail={n_fail} '
              f'elapsed={el/60:.1f}min eta={el/max(i+1,1)*(len(segs)-i-1)/60:.1f}min', flush=True)
fout.close()
print(f'GEN_DONE run={n_run} skip={n_skip} fail={n_fail}', flush=True)

# ---------------- Evaluation ----------------
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
rows = list(csv.DictReader(open(RESULTS, encoding='utf-8-sig')))
print(f'\n==== evaluation ({len(rows)} generations in total) ====')
for cond in ('V', 'A', 'AV', 'AVP'):
    for scope_name, scope_fn in [('full set', lambda r: True), ('test set', lambda r: r['split'] == 'test')]:
        sub = [r for r in rows if r['condition'] == cond and r['pred3'] != 'PARSE_FAIL' and scope_fn(r)]
        if not sub:
            continue
        gold3 = [LABEL3[r['strategy_code']] for r in sub]
        pred3 = [LABEL3[r['pred3']] for r in sub]
        gold2 = [LABEL2[r['strategy_code']] for r in sub]
        pred2 = [LABEL2[r['pred3']] for r in sub]
        nfail = len([r for r in rows if r['condition'] == cond and r['pred3'] == 'PARSE_FAIL' and scope_fn(r)])
        print(f'[{cond}/{scope_name}] n={len(sub)} parse_fail={nfail} '
              f'3-class acc={accuracy_score(gold3, pred3):.3f} F1={f1_score(gold3, pred3, average="macro"):.3f} | '
              f'2-class acc={accuracy_score(gold2, pred2):.3f} F1={f1_score(gold2, pred2, average="macro"):.3f}')
        if scope_name == 'test set':
            print('  3-class confusion matrix (CS/ZQ/JQ):', confusion_matrix(gold3, pred3).tolist())
print('\nZEROSHOT_DONE')
