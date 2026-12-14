#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v50b: adapted implementation of GenLie (ICASSP 2026) on this dataset
official: https://github.com/AliasDictusZ1/GenLie
kept from official: GenLieModel (ReEmbed 768->512->256 + classification head + identity adversarial head GRL),
  cls CE + 0.1*id CE + 0.1*triplet(margin1.0)、AdamW lr=1e-5 wd=1e-4、batch 64、
  300 epochs, fp16 autocast, WeightedRandomSampler, mean-pooled segment features.
adaptation points (must be disclosed in the paper):
  (1) the official protocol is leave-one-video CV + selecting the best epoch on the test set (best-on-test) -- violating this project's
    statistical discipline; changed to this project's frozen subject-level fixed+5fold + final-round evaluation;
  (2) the classification head supports 3 classes (T2); the official one is binary only;
  (3) official features cover whole videos (<=128 frames); this implementation uses event-level segment frames (face_crops_224, ~12 frames);
  (4) seeds follow this project's convention 42/1/7 (official: 42).
output: /home/lijt/genlie/oof/{task}_{proto}_seed{s}.npz; log lines [GenLie/...]; ends with GENLIE_ALL_DONE
usage: venv/bin/python train_genlie_v50b.py [--tasks T1,T2,CSvsZQ,ZQvsJQ]
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv, random, argparse
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from collections import Counter
from torch.utils.data import DataLoader, WeightedRandomSampler, Subset, Dataset
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
FEAT = Path('/home/lijt/genlie/feats')
OOF = Path('/home/lijt/genlie/oof')
OOF.mkdir(parents=True, exist_ok=True)
DEV = 'cuda'
EPOCHS, LR, WD, BATCH = 300, 1e-5, 1e-4, 64
HIDDEN, RE_DIM, DROP = 512, 256, 0.3
ID_W, TRI_W, LAM = 0.1, 0.1, 1.0

LABEL2 = {'CS': 0, 'ZQ': 1, 'JQ': 1}
LABEL3 = {'CS': 0, 'ZQ': 1, 'JQ': 2}
PAIRS = {'CSvsZQ': ('CS', 'ZQ'), 'ZQvsJQ': ('ZQ', 'JQ')}

split_fixed = {int(r['subject_id']): r['split']
               for r in csv.DictReader(open(WORK / 'splits/split_fixed.csv', encoding='utf-8-sig'))}
folds_5 = {int(r['subject_id']): int(r['fold'])
           for r in csv.DictReader(open(WORK / 'splits/split_5fold.csv', encoding='utf-8-sig'))}
K5 = sorted(set(folds_5.values()))

samples = []
for r in csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')):
    sid = int(r['subject_id'])
    trial = f"{sid}-{r['strategy_code']}-{r['modality']}"
    name = f"{trial}__{r['seg_id'].split('/')[-1]}"
    if (FEAT / f'{name}.pt').exists():
        samples.append(dict(sid=sid, code=r['strategy_code'], name=name))
print('samples with feats:', len(samples), flush=True)

# ---------------- Official model components ----------------
class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)
    @staticmethod
    def backward(ctx, grad_output):
        return -ctx.lam * grad_output, None

def grad_reverse(x, lam=1.0):
    return GradReverse.apply(x, lam)

def sample_triplets(embeddings, labels, pid_idx):
    a, p, n = [], [], []
    B = labels.size(0)
    for i in range(B):
        al, ap_ = labels[i].item(), pid_idx[i].item()
        pos = [j for j in range(B) if labels[j].item() == al and j != i]
        neg = [j for j in range(B) if labels[j].item() != al and pid_idx[j].item() != ap_]
        if not pos or not neg:
            continue
        a.append(i); p.append(random.choice(pos)); n.append(random.choice(neg))
    if not a:
        return None, None, None
    return torch.tensor(a), torch.tensor(p), torch.tensor(n)

class ReEmbedEncoder(nn.Module):
    def __init__(self, in_dim, hidden=512, out_dim=256, drop=0.3):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(hidden, out_dim))
    def forward(self, x):
        return self.net(x)

class ClassifierHead(nn.Module):
    def __init__(self, in_dim, hidden=512, drop=0.3, num_cls=2):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(drop),
                                 nn.Linear(hidden, num_cls))
    def forward(self, x):
        return self.net(x)

class GenLieModel(nn.Module):
    def __init__(self, feat_dim, re_dim, hidden, drop, num_persons, num_cls=2):
        super().__init__()
        self.re = ReEmbedEncoder(feat_dim, hidden, re_dim, drop)
        self.cls = ClassifierHead(re_dim, hidden, drop, num_cls=num_cls)
        self.idh = ClassifierHead(re_dim, hidden, drop, num_cls=num_persons)
    def forward(self, feats, lam=1.0):
        emb = self.re(feats)
        return self.cls(emb), self.idh(grad_reverse(emb, lam)), emb

class FeatDS(Dataset):
    def __init__(self, items):
        self.items = items
        self.feats = [torch.load(FEAT / f"{it['name']}.pt").mean(0) for it in items]
    def __len__(self):
        return len(self.items)
    def __getitem__(self, i):
        return self.feats[i], self.items[i]['y'], self.items[i]['sid']

triplet_loss = nn.TripletMarginLoss(margin=1.0)
cls_loss = nn.CrossEntropyLoss()
id_loss_fn = nn.CrossEntropyLoss()

def run_split(task, proto_tag, tr_items, te_items, num_classes, seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tr_pids = sorted({it['sid'] for it in tr_items})
    pid2idx = {p: i for i, p in enumerate(tr_pids)}
    tr_ds, te_ds = FeatDS(tr_items), FeatDS(te_items)
    cnt = Counter(it['y'] for it in tr_items)
    # official WeightedRandomSampler: all samples share one weight = uniform sampling with replacement
    maj = max(cnt.values()); min_ = min(cnt.values())
    w = [maj / min_ for _ in tr_items]
    spl = WeightedRandomSampler(w, len(tr_items), True)
    tld = DataLoader(tr_ds, batch_size=BATCH, sampler=spl)
    ted = DataLoader(te_ds, batch_size=BATCH)
    model = GenLieModel(768, RE_DIM, HIDDEN, DROP, len(tr_pids), num_classes).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    scaler = torch.amp.GradScaler('cuda')
    for ep in range(EPOCHS):
        model.train()
        for feats, lbls, pids in tld:
            feats, lbls = feats.to(DEV), lbls.to(DEV)
            pid_idx = torch.tensor([pid2idx[int(p)] for p in pids], device=DEV)
            with torch.amp.autocast('cuda'):
                logits, idl, emb = model(feats, lam=LAM)
                loss = cls_loss(logits, lbls) + ID_W * id_loss_fn(idl, pid_idx)
                a, p, n = sample_triplets(emb, lbls, pid_idx)
                lt = torch.tensor(0., device=DEV, requires_grad=True) if a is None else \
                    triplet_loss(emb[a.long()], emb[p.long()], emb[n.long()])
                loss = loss + TRI_W * lt
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad()
    # final-round evaluation
    model.eval()
    probs, ys, names, sids = [], [], [], []
    with torch.no_grad():
        for i in range(0, len(te_items), BATCH):
            chunk = te_items[i:i + BATCH]
            f = torch.stack([torch.load(FEAT / f"{it['name']}.pt").mean(0) for it in chunk]).to(DEV)
            logits, _, _ = model(f)
            probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
            ys.extend([it['y'] for it in chunk])
            names.extend([it['name'] for it in chunk])
            sids.extend([it['sid'] for it in chunk])
    prob = np.concatenate(probs)
    y = np.array(ys); pred = prob.argmax(1)
    acc = accuracy_score(y, pred)
    balacc = balanced_accuracy_score(y, pred)
    f1m = f1_score(y, pred, average='macro')
    cm = confusion_matrix(y, pred).tolist()
    auc = roc_auc_score(y, prob[:, 1]) if num_classes == 2 else None
    np.savez_compressed(OOF / f'GenLie_{task}_{proto_tag}_seed{seed}.npz',
                        names=np.array(names), y=y, sids=np.array(sids), prob=prob,
                        config=dict(task=task, proto=proto_tag, seed=seed, epochs=EPOCHS,
                                    lr=LR, wd=WD, batch=BATCH, hidden=HIDDEN, re_dim=RE_DIM,
                                    drop=DROP, id_w=ID_W, tri_w=TRI_W, lam=LAM,
                                    backbone='VideoMAEv2-Base(frozen, CLS mean-pool)',
                                    sampler='WeightedRandomSampler(official-uniform)',
                                    ckpt_select='none(final epoch)'))
    print(f'  [GenLie/{task}/{proto_tag}/seed{seed}] n={len(y)} acc={acc:.3f} '
          f'balAcc={balacc:.3f} macroF1={f1m:.3f}'
          + (f' AUC={auc:.3f}' if auc else '') + f' cm={cm}', flush=True)
    return acc, f1m

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=str, default='T1,T2,CSvsZQ,ZQvsJQ')
    args = ap.parse_args()
    NCLASS = {'T1': 2, 'T2': 3, 'CSvsZQ': 2, 'ZQvsJQ': 2}
    for task in args.tasks.split(','):
        pair = PAIRS.get(task)
        sub = [s for s in samples if pair is None or s['code'] in pair]
        for s in sub:
            if task == 'T1':
                s['y'] = LABEL2[s['code']]
            elif task == 'T2':
                s['y'] = LABEL3[s['code']]
            else:
                s['y'] = 0 if s['code'] == pair[0] else 1
        split_defs = [('fixed', [({x for x, v in split_fixed.items() if v == 'train'},
                                  {x for x, v in split_fixed.items() if v == 'test'})]),
                      ('5fold', [({x for x, f in folds_5.items() if f != k},
                                  {x for x, f in folds_5.items() if f == k}) for k in K5])]
        for proto, folds in split_defs:
            accs, f1s = [], []
            for fi, (tr_s, te_s) in enumerate(folds):
                tr_items = [s for s in sub if s['sid'] in tr_s]
                te_items = [s for s in sub if s['sid'] in te_s]
                if not tr_items or not te_items:
                    continue
                tag = f'{proto}:fixed' if proto == 'fixed' else f'{proto}:fold{fi}'
                sa, sf = [], []
                for seed in (42, 1, 7):
                    a_, f_ = run_split(task, tag, tr_items, te_items, NCLASS[task], seed)
                    sa.append(a_); sf.append(f_)
                accs.append(np.mean(sa)); f1s.append(np.mean(sf))
            print(f'[GenLie/{task}/{proto}] acc={np.mean(accs):.3f}±{np.std(accs):.3f} '
                  f'macroF1={np.mean(f1s):.3f}±{np.std(f1s):.3f}', flush=True)
    print('GENLIE_ALL_DONE', flush=True)

if __name__ == '__main__':
    main()
