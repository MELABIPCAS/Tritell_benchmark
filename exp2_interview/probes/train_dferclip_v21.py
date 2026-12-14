#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v21: DFER-CLIP (BMVC 2023, CLIP ViT-B/16 + temporal Transformer + learnable text prompts) adapted to this dataset
input: features/face_crops_224/{trial}/{seg}/f*.jpg (mediapipe crops 224x224, 12 frames)
      uniformly resample to 16 frames (with repetition allowed), CLIP normalization
model: OpenAI CLIP ViT-B/16 image encoder (fine-tuning lr=1e-5)
      + Temporal_Transformer_Cls (16 frames, lr=5e-3)
      + PromptLearner (8 learnable context tokens, class text = facial behavior descriptions, lr=1e-3)
training: SGD momentum=0.9 wd=1e-4, 30 epochs, milestones [15,25] gamma=0.1,
      batch 8, class-weighted CE, 3 seeds
tasks: T1/T2/emotion x fixed/5fold; ends with DFERCLIP_DONE
usage: venv/bin/python train_dferclip_v21.py <gpu>
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv, re, random
os.environ['CUDA_VISIBLE_DEVICES'] = sys.argv[1] if len(sys.argv) > 1 else '1'
REPO = '/home/lijt/repos/DFER-CLIP-main'
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.join(REPO, 'models'))
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import accuracy_score, f1_score
from types import SimpleNamespace
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

from clip import clip
from models.Generate_Model import GenerateModel

WORK = Path(DECEPTION_WORK)
CROP = WORK / 'features/face_crops_224'
DEV = 'cuda'
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}

CLIP_MEAN = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
CLIP_STD = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))
segs_meta = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv'.replace('videomae_seg_meta.csv', __import__('os').environ.get('SEG_META', 'videomae_seg_meta.csv')), encoding='utf-8-sig')))

samples = []
for r in segs_meta:
    trial = f"{r['subject_id']}-{r['strategy_code']}-{r['modality']}"
    seg = r['seg_id'].split('/')[-1]
    d = CROP / trial / seg
    if d.is_dir() and len(list(d.glob('f*.jpg'))) >= 4:
        samples.append({'sid': int(r['subject_id']), 'code': r['strategy_code'],
                        'emotion': r['emotion'], 'dir': str(d)})
print('usable:', len(samples), flush=True)

class SegDataset(Dataset):
    def __init__(self, items, labels, train=False):
        self.items, self.labels, self.train = items, labels, train
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        d = self.items[i]['dir']
        fs = sorted(Path(d).glob('f*.jpg'))
        idx = np.linspace(0, len(fs) - 1, 16).round().astype(int)
        frames = []
        for j in idx:
            im = Image.open(fs[j]).convert('RGB')
            a = torch.from_numpy(np.asarray(im)).permute(2, 0, 1).float() / 255.0
            frames.append(a)
        v = torch.stack(frames)  # (16,3,224,224)
        if self.train and random.random() < 0.5:
            v = torch.flip(v, dims=[3])
        v = (v - CLIP_MEAN) / CLIP_STD
        return v, self.labels[i]

ARGS = SimpleNamespace(contexts_number=8, class_token_position='end',
                       class_specific_contexts='False',
                       load_and_tune_prompt_learner='False', temporal_layers=1)

TEXT = {
    'T1 binary': [
        'a relaxed and consistent face, natural eye movement, calm eyebrows, and unforced mouth movements.',
        'subtle tension around the mouth, forced or asymmetric smiles, fleeting eyebrow movements, and restrained facial expressions.'],
    'T2 3-class': [
        'a relaxed and consistent face, natural eye movement, calm eyebrows, and unforced mouth movements.',
        'a friendly face with frequent social smiles, raised cheeks, wrinkled eyes, and an agreeable persuasive manner.',
        'a tense face with suppressed expressions, tightened lips, rare smiles, and carefully controlled facial movements.'],
    # note: the index order must match sorted(emos)=[neutral, disgust, happy]
    'emotion recognition': [
        'relaxed facial muscles, a straight mouth, a smooth forehead, and unremarkable eyebrows.',
        'a wrinkled nose, lowered eyebrows, a tightened mouth, and narrow eyes.',
        'a smiling mouth, raised cheeks, wrinkled eyes, and arched eyebrows.'],
}

def get_clip():
    # reload each time: GenerateModel directly references clip_model's submodules,
    # cache reuse causes token_embedding on GPU but tokenized_prompts on CPU at the second init
    m, _ = clip.load('ViT-B/16', device='cpu',
                     download_root='/home/lijt/.cache/clip')
    return m.float()

def train_eval(tag, labels_all, num_classes, tr, te):
    y = np.array(labels_all)
    seed_a, seed_f = [], []
    for seed in (42, 1, 7):
        random.seed(seed); np.random.seed(seed)
        torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
        clip_model = get_clip()
        model = GenerateModel(input_text=TEXT[tag], clip_model=clip_model, args=ARGS)
        for p in model.parameters():
            p.requires_grad = False
        for name, p in model.named_parameters():
            if any(k in name for k in ('image_encoder', 'temporal_net', 'prompt_learner')):
                p.requires_grad = True
        model = model.to(DEV)
        # tokenized_prompts is a plain attribute; .to(DEV) will not move it, so move it to the GPU manually
        model.prompt_learner.tokenized_prompts = model.prompt_learner.tokenized_prompts.to(DEV)
        model.tokenized_prompts = model.tokenized_prompts.to(DEV)
        cnt = Counter(y[tr].tolist())
        w = torch.tensor([1.0 / max(cnt.get(c, 1), 1) for c in range(num_classes)],
                         dtype=torch.float32).to(DEV)
        ce = nn.CrossEntropyLoss(weight=w / w.sum() * num_classes)
        opt = torch.optim.SGD([
            {'params': model.temporal_net.parameters(), 'lr': 5e-3},
            {'params': model.image_encoder.parameters(), 'lr': 1e-5},
            {'params': model.prompt_learner.parameters(), 'lr': 1e-3}],
            momentum=0.9, weight_decay=1e-4)
        sch = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[15, 25], gamma=0.1)
        tr_items = [samples[i] for i in np.where(tr)[0]]
        te_items = [samples[i] for i in np.where(te)[0]]
        dl = DataLoader(SegDataset(tr_items, y[tr].tolist(), train=True),
                        batch_size=8, shuffle=True, num_workers=4, drop_last=True)
        for ep in range(30):
            model.train()
            for xb, yb in dl:
                xb, yb = xb.to(DEV), yb.to(DEV)
                opt.zero_grad()
                loss = ce(model(xb), yb)
                loss.backward(); opt.step()
            sch.step()
        model.eval()
        preds = []
        with torch.no_grad():
            te_dl = DataLoader(SegDataset(te_items, y[te].tolist()),
                               batch_size=8, shuffle=False, num_workers=4)
            for xb, _ in te_dl:
                preds.append(model(xb.to(DEV)).argmax(1).cpu().numpy())
        pred = np.concatenate(preds)
        seed_a.append(accuracy_score(y[te], pred))
        seed_f.append(f1_score(y[te], pred, average='macro'))
        del model
        torch.cuda.empty_cache()
    return np.mean(seed_a), np.mean(seed_f)

def run_task(tag, labels, num_classes):
    y = np.array(labels)
    g = np.array([s['sid'] for s in samples])
    for proto, folds in [('fixed', [({s2 for s2, v in split_fixed.items() if v == 'train'},
                                     {s2 for s2, v in split_fixed.items() if v == 'test'})]),
                         ('5fold', [({sid for sid, f in folds_5.items() if f != k},
                                     {sid for sid, f in folds_5.items() if f == k}) for k in K5])]:
        accs, f1s = [], []
        for tr_s, te_s in folds:
            tr = np.array([s in tr_s for s in g]); te = np.array([s in te_s for s in g])
            if tr.sum() == 0 or te.sum() == 0:
                continue
            a, f = train_eval(tag, labels, num_classes, tr, te)
            accs.append(a); f1s.append(f)
            print(f'  [{tag}/{proto}] fold acc={a:.3f} F1={f:.3f}', flush=True)
        print(f'[DFER-CLIP/{tag}/{proto}] n={len(y)} acc={np.mean(accs):.3f}±{np.std(accs):.3f} '
              f'F1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)

# task filter: optional argv[2] T1/T2/emo, for multi-GPU parallelism
ONLY = sys.argv[2] if len(sys.argv) > 2 else None

if ONLY in (None, 'T1'):
    run_task('T1 binary', [LABEL2[s['code']] for s in samples], 2)
if ONLY in (None, 'T2'):
    run_task('T2 3-class', [LABEL3[s['code']] for s in samples], 3)
emo_cnt = Counter(s['emotion'] for s in samples)
emos = sorted([e for e, c in emo_cnt.items() if c >= 10])
if len(emos) >= 2 and ONLY in (None, 'emo'):
    EMAP = {e: i for i, e in enumerate(emos)}
    idx = [i for i, s in enumerate(samples) if s['emotion'] in EMAP]
    samples_bak = samples
    samples = [samples_bak[i] for i in idx]
    print('emotion classes:', {e: emo_cnt[e] for e in emos}, flush=True)
    run_task('emotion recognition', [EMAP[s['emotion']] for s in samples], len(emos))

print('\nDFERCLIP_DONE', flush=True)
