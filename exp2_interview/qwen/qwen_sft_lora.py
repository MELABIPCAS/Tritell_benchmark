#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Qwen3-Omni LoRA-SFT deception-detection main experiment (W2)
usage: python qwen_sft_lora.py <gpu_ids, e.g. 0,1,2>
conditions: AVP (frames+audio+physio prompts, proposed) and AV (ablation), trained in order
data: subject-level split_fixed (train/test), exactly the same as the supervised baselines
output: features/qwen_sft/sft_log.csv (per-epoch metrics)
     features/qwen_sft/preds_{cond}.csv (final per-item test-set predictions)
     /home/lijt/deception_work/sft_adapters/{cond}/ (LoRA weights)
"""

import os
RAW_VIDEOS = os.environ.get("RAW_VIDEOS", "/mnt/disk3/compressed_videos_raw")
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")
DECEPTION_HOME = os.environ.get("DECEPTION_HOME", "/home/lijt/deception_work")
HF_CACHE = os.environ.get("HF_CACHE", "/home/lijt/hf_cache")

import os, sys, csv, time, json, math, random
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ['HF_HOME'] = HF_CACHE
os.environ['HF_HUB_DISABLE_SYMLINKS_WARNING'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '0,1,2'

import numpy as np
import torch
import torch.nn.functional as F
import soundfile as sf
from pathlib import Path
from collections import defaultdict
from transformers import AutoProcessor, get_cosine_schedule_with_warmup
try:
    from transformers import Qwen3OmniThinkerForConditionalGeneration as Thinker
except ImportError:
    from transformers import Qwen3OmniMoeThinkerForConditionalGeneration as Thinker
from qwen_omni_utils import process_mm_info
from peft import LoraConfig, get_peft_model
from sklearn.metrics import accuracy_score, f1_score

WORK = Path(DECEPTION_WORK)
SRC = Path(RAW_VIDEOS)
OUT_DIR = WORK / 'features/qwen_sft'
OUT_DIR.mkdir(parents=True, exist_ok=True)
ADAPT_ROOT = Path(DECEPTION_HOME + '/sft_adapters')
ADAPT_ROOT.mkdir(parents=True, exist_ok=True)
TMP_AUDIO = Path('/tmp/qwen_sft_audio'); TMP_AUDIO.mkdir(exist_ok=True)
MODEL_ID = 'Qwen/Qwen3-Omni-30B-A3B-Instruct'
FPS, N_FRAMES = 30.0, 16
EPOCHS, LR, ACCUM = 2, 1e-4, 8
MAX_NEW = 8
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
ANSWER = {'CS': 'honest truth-telling', 'ZQ': 'deceptive truth-telling', 'JQ': 'falsehood-based deception'}

random.seed(0); np.random.seed(0); torch.manual_seed(0)

# ---------------- Data ----------------
segs = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))
split = {int(r['subject_id']): r['split']
         for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}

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
        if len(clip) < sr // 4:
            return None
        out = TMP_AUDIO / f'{tag}.wav'
        sf.write(str(out), clip, sr)
        return str(out)
    except Exception:
        return None

PROMPT_TMPL = (
    'This is an experimental recording {mod} of a subject answering questions. The experiment has three situations:'
    '[Honest truth-telling (HTT)] The subject answers truthfully with no intent to deceive;'
    '[Deceptive truth-telling (DTT)] The subject tells the truth but with the intent to mislead/deceive the other person;'
    '[Falsehood-based deception (FBD)] The subject deceives the other person with fabricated lies.'
    'Based on the {cue}, judge: which of the three situations does this subject most likely belong to?\n'
    'Output only one of the following three labels, nothing else: honest truth-telling (HTT) / deceptive truth-telling (DTT) / falsehood-based deception (FBD)'
)

def build_sample(r, cond, tag):
    sid, code, sfx = int(r['subject_id']), r['strategy_code'], r['modality']
    t0, t1 = float(r['t_start']), float(r['t_end'])
    content = []
    if cond in ('V', 'AV', 'AVP'):
        frames = get_frames(sid, code, sfx, t0, t1)
        if not frames:
            return None
        content.append({'type': 'video', 'video': frames})
    if cond in ('A', 'AV', 'AVP'):
        audio_path = get_audio(sid, code, sfx, t0, t1, tag)
        if not audio_path:
            return None
        content.append({'type': 'audio', 'audio': audio_path})
    mod = {'V': ' consecutive frames', 'A': ' speech', 'AV': ' video frames and the corresponding speech',
           'AVP': ' video frames, the corresponding speech, and synchronized wrist-worn physiological data'}[cond]
    cue = {'V': "the person's facial expressions, body movements and the scene", 'A': 'speech content, tone of voice and pauses',
           'AV': 'facial expressions, body movements, speech content and tone of voice',
           'AVP': 'facial expressions, body movements, speech content, tone of voice, and physiological responses such as heart rate/PPG (e.g., arousal changes relative to rest)'}[cond]
    prompt = PROMPT_TMPL.format(mod=mod, cue=cue)
    if cond == 'AVP':
        ptxt = build_physio_text(sid, code, sfx)
        if not ptxt:
            return None
        prompt = ptxt + '\n' + prompt
    content.append({'type': 'text', 'text': prompt})
    return {'messages': [{'role': 'user', 'content': content}],
            'answer': ANSWER[code], 'code': code, 'seg_id': r['seg_id'], 'sid': sid}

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
t0 = time.time()
processor = AutoProcessor.from_pretrained(MODEL_ID)
model = Thinker.from_pretrained(MODEL_ID, dtype='auto', device_map='auto',
                                attn_implementation='sdpa')
model.config.use_cache = False
lora_cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias='none',
                      target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj'],
                      task_type='CAUSAL_LM')
model = get_peft_model(model, lora_cfg)
model.print_trainable_parameters()
model.gradient_checkpointing_enable()
model.enable_input_require_grads()
model.train()
print(f'model+lora ready in {time.time()-t0:.0f}s', flush=True)

DEV = 'cuda:0'

def proc_inputs(sample, answer=None):
    """Return dict(inputs) and the prefix length (used for inference when answer is None)."""
    prompt_text = processor.apply_chat_template(sample['messages'], tokenize=False,
                                                add_generation_prompt=True)
    full_text = prompt_text + (answer + '<|im_end|>' if answer else '')
    audios, images, videos = process_mm_info(sample['messages'], use_audio_in_video=False)
    ins_full = processor(text=full_text, audio=audios, images=images, videos=videos,
                         return_tensors='pt', padding=True)
    prefix_len = 0
    if answer:
        ins_pre = processor(text=prompt_text, audio=audios, images=images, videos=videos,
                            return_tensors='pt', padding=True)
        prefix_len = ins_pre['input_ids'].shape[1]
    ins_full = {k: (v.to(DEV) if hasattr(v, 'to') else v) for k, v in ins_full.items()}
    return ins_full, prefix_len

def forward_loss(sample):
    ins, plen = proc_inputs(sample, answer=sample['answer'])
    out = model(**ins)
    logits = out.logits[0, :-1].float()
    tgt = ins['input_ids'][0, 1:]
    mask = torch.zeros_like(tgt, dtype=torch.bool)
    mask[plen - 1:] = True
    if mask.sum() == 0:
        return None
    return F.cross_entropy(logits[mask], tgt[mask])

@torch.no_grad()
def evaluate(samples, cond, tag):
    model.eval()
    rows, y3, p3 = [], [], []
    for i, s in enumerate(samples):
        try:
            ins, _ = proc_inputs(s)
            out = model.generate(**ins, max_new_tokens=MAX_NEW, do_sample=False)
            gen = out[0, ins['input_ids'].shape[1]:]
            text = processor.tokenizer.decode(gen, skip_special_tokens=True).strip()
        except Exception as e:
            text = f'GEN_FAIL:{e}'
        pred = parse_pred(text)
        rows.append({'seg_id': s['seg_id'], 'subject_id': s['sid'], 'true': s['code'],
                     'pred3': pred, 'raw_output': text, 'condition': cond})
        y3.append(LABEL3[s['code']])
        p3.append(LABEL3.get(pred, 0))
        if (i + 1) % 25 == 0:
            print(f'  [{tag}] eval {i+1}/{len(samples)}', flush=True)
    model.train()
    y2 = [LABEL2[s['code']] for s in samples]
    p2 = [LABEL3_to2(v) for v in p3]
    return {'acc3': accuracy_score(y3, p3), 'f1_3': f1_score(y3, p3, average='macro'),
            'acc2': accuracy_score(y2, p2), 'f1_2': f1_score(y2, p2, average='macro')}, rows

def LABEL3_to2(v):
    return 0 if v == 0 else 1

# ---------------- Main flow ----------------
log_path = OUT_DIR / 'sft_log.csv'
first_write = not log_path.exists()
flog = open(log_path, 'a', newline='', encoding='utf-8-sig')
logw = csv.DictWriter(flog, fieldnames=['condition', 'epoch', 'split', 'n',
                                        'acc3', 'f1_3', 'acc2', 'f1_2', 'train_loss'])
if first_write:
    logw.writeheader(); flog.flush()

for cond in ('AVP', 'AV'):
    print(f'===== condition {cond} =====', flush=True)
    train_rows = [r for r in segs if split.get(int(r['subject_id'])) == 'train']
    test_rows = [r for r in segs if split.get(int(r['subject_id'])) == 'test']
    train_set, test_set = [], []
    for i, r in enumerate(train_rows):
        s = build_sample(r, cond, f'tr{i}')
        if s:
            train_set.append(s)
    for i, r in enumerate(test_rows):
        s = build_sample(r, cond, f'te{i}')
        if s:
            test_set.append(s)
    print(f'{cond}: train={len(train_set)} test={len(test_set)}', flush=True)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=LR, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_set) / ACCUM)
    sched = get_cosine_schedule_with_warmup(opt, num_warmup_steps=max(5, steps_per_epoch // 10),
                                            num_training_steps=steps_per_epoch * EPOCHS)
    for ep in range(EPOCHS):
        random.shuffle(train_set)
        tot_loss, nb, opt_steps = 0.0, 0, 0
        opt.zero_grad(set_to_none=True)
        for i, s in enumerate(train_set):
            try:
                loss = forward_loss(s)
                if loss is None:
                    continue
                (loss / ACCUM).backward()
                tot_loss += loss.item(); nb += 1
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f'  OOM skip seg {s["seg_id"]}', flush=True)
                continue
            if (i + 1) % ACCUM == 0 or i == len(train_set) - 1:
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                opt_steps += 1
                if opt_steps % 5 == 0:
                    print(f'  [{cond} ep{ep}] step {opt_steps}/{steps_per_epoch} '
                          f'loss {tot_loss/max(nb,1):.3f}', flush=True)
        m, rows = evaluate(test_set, cond, f'{cond}-ep{ep}')
        avg_loss = tot_loss / max(nb, 1)
        print(f'[{cond} ep{ep}] loss={avg_loss:.3f} test acc3={m["acc3"]:.3f} f1_3={m["f1_3"]:.3f} '
              f'acc2={m["acc2"]:.3f} f1_2={m["f1_2"]:.3f}', flush=True)
        logw.writerow({'condition': cond, 'epoch': ep, 'split': 'test', 'n': len(test_set),
                       'acc3': f'{m["acc3"]:.4f}', 'f1_3': f'{m["f1_3"]:.4f}',
                       'acc2': f'{m["acc2"]:.4f}', 'f1_2': f'{m["f1_2"]:.4f}',
                       'train_loss': f'{avg_loss:.4f}'})
        flog.flush()
        if ep == EPOCHS - 1:
            with open(OUT_DIR / f'preds_{cond}.csv', 'w', newline='', encoding='utf-8-sig') as f:
                w = csv.DictWriter(f, fieldnames=['seg_id', 'subject_id', 'true', 'pred3',
                                                  'raw_output', 'condition'])
                w.writeheader(); w.writerows(rows)
    adir = ADAPT_ROOT / cond
    adir.mkdir(exist_ok=True)
    model.save_pretrained(str(adir))
    print(f'[{cond}] adapter saved to {adir}', flush=True)
    # reset LoRA to reinitialize for the next condition
    model = model.unload()
    model = get_peft_model(model, lora_cfg)
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
    model.train()

print('SFT_DONE', flush=True)
