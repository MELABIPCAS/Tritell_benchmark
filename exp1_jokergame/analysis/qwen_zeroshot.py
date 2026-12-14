#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-Omni zero-shot deception detection - Exp1 (360 files, V condition, videos have no audio track)
usage: python qwen_exp1_zeroshot.py <gpu_ids, e.g. 2,3>
input: /home/lijt/exp1/exp1_seg_meta.csv (direct file_path)
output: /home/lijt/exp1/qwen_zeroshot/results.csv (appended per item, resumable)
prints acc/macroF1 of the fixed test set and the full set at the end (3-class + binary), EXP1_QWEN_DONE
"""

import os
EXP1_OUT = os.environ.get("EXP1_OUT", "/home/lijt/exp1")
HF_CACHE = os.environ.get("HF_CACHE", "/home/lijt/hf_cache")

import os, sys, csv, time
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = HF_CACHE
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '2,3'

import numpy as np
import cv2
import torch
from pathlib import Path
from transformers import AutoProcessor
try:
    from transformers import Qwen3OmniMoeThinkerForConditionalGeneration as Thinker
    print('using Qwen3OmniMoeThinkerForConditionalGeneration', flush=True)
except ImportError:
    from transformers import Qwen3OmniMoeForConditionalGeneration as Thinker
    print('fallback to Qwen3OmniMoeForConditionalGeneration', flush=True)
from qwen_omni_utils import process_mm_info

E1 = Path(EXP1_OUT)
OUT_DIR = E1 / 'qwen_zeroshot'
OUT_DIR.mkdir(parents=True, exist_ok=True)
RESULTS = OUT_DIR / 'results.csv'
TMPF = Path('/tmp/qwen_exp1_frames'); TMPF.mkdir(exist_ok=True)
MODEL_ID = 'Qwen/Qwen3-Omni-30B-A3B-Instruct'
N_FRAMES = 16
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}

segs = list(csv.DictReader(open(E1 / 'exp1_seg_meta.csv', encoding='utf-8-sig')))
split = {int(r['subject_id']): r['split']
         for r in csv.DictReader(open(E1 / 'split_exp1_fixed.csv', encoding='utf-8-sig'))}

PROMPT = (
    'These are consecutive frames (silent) from an experimental recording of a subject playing a card game. The experiment has three situations:'
    '[Honest truth-telling (HTT)] The subject answers truthfully with no intent to deceive;'
    '[Deceptive truth-telling (DTT)] The subject tells the truth but with the intent to mislead/deceive the other person;'
    '[Falsehood-based deception (FBD)] The subject deceives the other person with fabricated lies.'
    'Based on the person\'s facial expressions, body movements and the scene, judge: which of the three situations does this subject most likely belong to?\n'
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

def get_frames(path, static, n=N_FRAMES):
    d = TMPF / Path(path).stem
    d.mkdir(exist_ok=True)
    out = []
    if static:
        img = cv2.imread(path)
        if img is None:
            return []
        for i in range(n):
            fp = d / f'f{i:03d}.png'
            cv2.imwrite(str(fp), img)
            out.append(str(fp))
        return out
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idxs = np.linspace(0, max(total - 1, 0), n).astype(int)
    for j, i in enumerate(idxs):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(i))
        ok, fr = cap.read()
        if ok:
            fp = d / f'f{j:03d}.png'
            cv2.imwrite(str(fp), fr)
            out.append(str(fp))
    cap.release()
    return out

done = set()
if RESULTS.exists():
    for r in csv.DictReader(open(RESULTS, encoding='utf-8-sig')):
        done.add(r['seg_id'])

print('loading model...', flush=True)
t_load = time.time()
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = Thinker.from_pretrained(MODEL_ID, dtype='auto', device_map='auto',
                                attn_implementation='sdpa')
model.eval()
print(f'model loaded in {time.time()-t_load:.0f}s', flush=True)

n_run = n_skip = n_fail = 0
first_write = not RESULTS.exists()
fout = open(RESULTS, 'a', newline='', encoding='utf-8-sig')
writer = csv.DictWriter(fout, fieldnames=['seg_id', 'subject_id', 'strategy_code', 'modality',
                                          'condition', 'raw_output', 'pred3', 'split'])
if first_write:
    writer.writeheader(); fout.flush()

for i, r in enumerate(segs):
    if r['seg_id'] in done:
        n_skip += 1
        continue
    frames = get_frames(r['file_path'], r['modality'] == 'static')
    if not frames:
        n_fail += 1
        print(f"FRAMES_FAIL {r['seg_id']}", flush=True)
        continue
    try:
        content = [{'type': 'video', 'video': frames}, {'type': 'text', 'text': PROMPT}]
        messages = [{'role': 'user', 'content': content}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        audios, images, videos = process_mm_info(messages, use_audio_in_video=False)
        inputs = processor(text=text, audio=audios, images=images, videos=videos,
                           return_tensors='pt', padding=True)
        inputs = {k: (v.to(model.device) if hasattr(v, 'to') else v) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=16, do_sample=False)
        gen = out[0, inputs['input_ids'].shape[1]:]
        raw = processor.tokenizer.decode(gen, skip_special_tokens=True).strip()
        writer.writerow({'seg_id': r['seg_id'], 'subject_id': r['subject_id'],
                         'strategy_code': r['strategy_code'], 'modality': r['modality'],
                         'condition': 'V', 'raw_output': raw, 'pred3': parse_pred(raw),
                         'split': split[int(r['subject_id'])]})
        fout.flush()
        n_run += 1
    except Exception as e:
        n_fail += 1
        print(f"FAIL {r['seg_id']}: {e}", flush=True)
    if (i + 1) % 20 == 0:
        print(f'progress {i+1}/{len(segs)} run={n_run} skip={n_skip} fail={n_fail}', flush=True)
fout.close()

# ---------------- Aggregation ----------------
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
df = pd.read_csv(RESULTS, encoding='utf-8-sig')
df = df[df.pred3 != 'PARSE_FAIL']
for scope, d in [('test', df[df.split == 'test']), ('all', df)]:
    y3 = d.strategy_code.values
    p3 = d.pred3.values
    y2 = [LABEL2[c] for c in y3]
    p2 = [LABEL2[c] for c in p3]
    print(f'[{scope}] n={len(d)} | 3-class acc={accuracy_score(y3, p3):.4f} macroF1={f1_score(y3, p3, average="macro"):.4f}'
          f' | binary acc={accuracy_score(y2, p2):.4f} macroF1={f1_score(y2, p2, average="macro"):.4f}', flush=True)
print(f'EXP1_QWEN_DONE run={n_run} skip={n_skip} fail={n_fail}', flush=True)
