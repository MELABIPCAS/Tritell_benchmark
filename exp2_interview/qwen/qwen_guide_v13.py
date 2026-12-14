#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v13：MLLM 跨模态引导/增益实验（zero-shot，仅测试被试）
三个条件：
  AVP-CoT    ：真实生理提示 + 分步推理指令（表情→语音→生理→最终判断）
  AV-CoT     ：无生理提示 + 分步推理（表情→语音→最终判断）
  AVP-shuffle：生理提示换成随机其他被试同策略的数据（因果干预）
输出: features/qwen_guide/results.csv（含完整推理文本）
完成打印 GUIDE_DONE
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
    rest_part = f'，其个人静息平均心率 {hr0:.0f} bpm（任务态较静息变化 {hr - hr0:+.0f} bpm）' if hr0 else ''
    parts = [f'平均心率 {hr:.0f} bpm{rest_part}']
    if hrs is not None: parts.append(f'心率波动（标准差）{hrs:.2f}')
    if ppg is not None: parts.append(f'PPG 脉搏波波动幅度 {ppg:.1f}')
    if spo2 is not None: parts.append(f'血氧饱和度均值 {spo2:.1f}%')
    return '【同步腕带生理数据（该试次整体统计）】' + '；'.join(parts) + '。'

# shuffle 池：与被试不同的同策略生理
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

COT_HEAD = ('这是一段被试回答问题的实验录像{mod}。该实验有三种情况：'
            '【诚实】被试真实作答，没有欺骗意图；'
            '【说真话欺骗】被试说的内容是真话，但带有误导/欺骗对方的意图；'
            '【说假话欺骗】被试用虚构的假话欺骗对方。\n'
            '请你像行为分析专家一样分步推理：\n'
            '{steps}'
            '最后一行只输出：最终判断：诚实 / 说真话欺骗 / 说假话欺骗（三选一）')
STEPS_PHYSIO = ('第1步：分析画面中人物的表情、动作线索（一句话）。\n'
                '第2步：分析语音内容与语气线索（一句话）。\n'
                '第3步：分析生理数据反映的唤起水平（一句话）。\n')
STEPS_NOPHYSIO = ('第1步：分析画面中人物的表情、动作线索（一句话）。\n'
                  '第2步：分析语音内容与语气线索（一句话）。\n')

def parse_pred(text):
    m = re.search(r'最终判断[：:]\s*(.+)', text)
    t = (m.group(1) if m else text).strip()
    if '说真话' in t or '真话欺骗' in t: return 'ZQ'
    if '说假话' in t or '假话欺骗' in t: return 'JQ'
    if '诚实' in t: return 'CS'
    if '欺骗' in t or '说谎' in t: return 'JQ'
    if '真话' in t: return 'CS'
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
    mod = '的画面帧、对应语音以及同步腕带生理数据' if 'AVP' in cond else '的画面帧和对应语音'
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

# 汇总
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
