#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v51b: adapted implementation of AFFAKT (AAAI 2025) on this dataset
official: https://github.com/ (AAAI 2025 Oral, AFFAKT)
kept from official: TransferOT (two-level Sinkhorn + prototype calibration + Map knowledge transfer),
  FusionModel (VideoMAE-base visual 12-layer efficient_conv adapter +
  Wav2Vec2-base audio 12-layer efficient_conv adapter, 0.5/0.5 fusion -> 512d),
  AdamW lr1e-5 wd1e-5、StepLR(step20,γ0.1)、batch 4、20 epochs、
  audio fixed-length resampling formula 321.893491124260*num_frames/duration, VideoMAEImageProcessor,
  transfer hyperparameters xi=0.2/delta=0.5/nu=0.1/alpha=0.95/epsilon=0.01/ot_max_iter=200
  (transfer_ot.py constructor defaults; the config.py CLI default xi=0.0 would disable transfer, so enable it per the paper's semantics).
adaptation points (must be disclosed in the paper):
 (1) torchaudio is incompatible with torch 2.15 -> load Wav2Vec2-base via transformers (facebook/wav2vec2-base,
   same official checkpoint), exposed through a shim that mimics the torchaudio module tree;
 (2) the official code updates the best checkpoint on the test set (best-on-test) -> final-round evaluation without checkpoint selection;
 (3) the official target datasets are only RealLife/DOLOS -> customized to all-condition event-level segments of this dataset (same-session speaking videos);
 (4) official nn.Softmax() has no dim (degenerates to whole-batch normalization in PyTorch 2.x) -> per-sample Softmax(dim=1);
 (5) source-domain HDF5: MAE-DFER (DFEW 5-fold supervised weights, the same extractor as the S0 baseline) over all of FERV39k
   38,935 clips extracted with emb mean+prob mean (the official FERV39k fine-tuned weights are released on Google Drive,
   unreachable from both the local machine and the server);
 (6) protocol: frozen subject fixed+5fold + final round + seeds 42/1/7; classification head supports 3 classes (T2).
output: /home/lijt/affakt/oof/AFFAKT_{task}_{proto}_seed{s}.npz; ends with AFFAKT_ALL_DONE
usage: venv/bin/python train_affakt_v51b.py [--tasks T1,T2,CSvsZQ,ZQvsJQ] [--smoke]
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv, random, argparse, types
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
import soundfile as sf
import librosa
from PIL import Image
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             confusion_matrix, roc_auc_score)
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
FE = WORK / 'features'
PROTO = Path('/home/lijt/pecl/pecl_protocols')
OOF = Path('/home/lijt/affakt/oof_official')
OOF.mkdir(parents=True, exist_ok=True)
AFFAKT_REPO = '/home/lijt/repos/AFFAKT-main'
SRC_H5 = '/home/lijt/ferv39k_feats_official/ferv39k_source.h5'
VIS_CKPT = ('/home/lijt/.cache/huggingface/hub/'
            'models--MCG-NJU--videomae-base-finetuned-kinetics/snapshots/'
            '488eb9a0565f257b32866000305c8178965eb9f6')
DEV = 'cuda'
NUM_FRAMES = 16
TARGET_SAMPLES = int(round(321.893491124260 * NUM_FRAMES))   # 5150
BATCH, EPOCHS, LR, WD = 4, 20, 1e-5, 1e-5

# ---------------- torchaudio shim (adaptation point 1; must be injected before importing AFFAKT models) ----------------
from transformers import Wav2Vec2Model

def _build_w2v2_shim():
    hf = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base')
    class FExt(nn.Module):
        def __init__(self, fe):
            super().__init__(); self.fe = fe
        def forward(self, x, lengths=None):
            return self.fe(x).transpose(1, 2), None        # (B,T,512) aligned with torchaudio
    class PosConv(nn.Module):
        def __init__(self, pc):
            super().__init__(); self.pc = pc
        def forward(self, x):
            return x + self.pc(x)                          # torchaudio version has the residual built in
    class Attn2(nn.Module):
        """HF attention returns a variable-length tuple -> fix to a 2-tuple (the official adapter unpacks attention, _)"""
        def __init__(self, attn):
            super().__init__(); self.attn = attn
        def forward(self, x):
            out = self.attn(x)
            return out[0], None
    class UnwrapT(nn.Module):
        """In transformers 5.x feature_projection returns a (projected, features) tuple -> take the first item"""
        def __init__(self, m):
            super().__init__(); self.m = m
        def forward(self, x):
            out = self.m(x)
            return out[0] if isinstance(out, tuple) else out
    model = nn.Module()
    model.feature_extractor = FExt(hf.feature_extractor)
    enc = nn.Module()
    enc.feature_projection = UnwrapT(hf.feature_projection)
    tr = nn.Module()
    tr.pos_conv_embed = PosConv(hf.encoder.pos_conv_embed)
    tr.layer_norm = hf.encoder.layer_norm
    tr.dropout = hf.encoder.dropout
    layers = nn.ModuleList()
    for l in hf.encoder.layers:
        w = nn.Module()
        w.attention = Attn2(l.attention)
        w.dropout = l.dropout
        w.layer_norm = l.layer_norm
        w.feed_forward = l.feed_forward
        w.final_layer_norm = l.final_layer_norm
        layers.append(w)
    tr.layers = layers
    enc.transformer = tr
    model.encoder = enc
    return model

_fake_ta = types.ModuleType('torchaudio')
_fake_ta.pipelines = types.SimpleNamespace(
    WAV2VEC2_BASE=types.SimpleNamespace(get_model=lambda dl_kwargs=None: _build_w2v2_shim()))
sys.modules['torchaudio'] = _fake_ta

sys.path.insert(0, AFFAKT_REPO)
# adaptation patch: VideoMAEAttention.forward in transformers 5.x only takes hidden_states,
# the official adapter calls with (hidden_states, None, output_attentions=False) -> wrap into a variable-length signature
from transformers.models.videomae import modeling_videomae as _vm  # noqa: E402
_vm_orig_attn_fwd = _vm.VideoMAEAttention.forward
def _vm_attn_fwd(self, hidden_states, *args, **kwargs):
    return _vm_orig_attn_fwd(self, hidden_states)
_vm.VideoMAEAttention.forward = _vm_attn_fwd

from models.transfer_ot import TransferOT          # noqa: E402
from transformers import VideoMAEImageProcessor     # noqa: E402

# ---------------- Data ----------------
segs_meta = {f"{int(r['subject_id'])}-{r['strategy_code']}-{r['modality']}__{r['seg_id'].split('/')[-1]}":
             (float(r['t_start']), float(r['t_end']),
              f"{int(r['subject_id'])}-{r['strategy_code']}-{r['modality']}",
              r['seg_id'].split('/')[-1], int(r['subject_id']), r['strategy_code'])
             for r in csv.DictReader(open(FE / 'videomae_seg_meta.csv', encoding='utf-8-sig'))
             if r['modality'] == 'all'}

LABEL_BIN = {'truth': 0, 'deception': 1}
LABEL_T2 = {'CS': 0, 'ZQ': 1, 'JQ': 2}

class DC:
    """Isomorphic to the official data.utils.DataCollection"""
    def __init__(self, visual, audio, label):
        self.visual, self.audio, self.label = visual, audio, label

class AffaktDataset(Dataset):
    """Adapted DOLOS_Dataset: this dataset's layout; frame-sampling/audio-resampling logic same as official"""
    def __init__(self, csv_path, task, proc):
        self.task = task
        self.proc = proc
        self.items = []
        n_skip = 0
        for r in csv.DictReader(open(csv_path, encoding='utf-8')):
            name, lab = r['file_name'], r['label']
            meta = segs_meta.get(name)
            if meta is None:
                n_skip += 1; continue
            t0, t1, trial, seg, sid, code = meta
            wav = WORK / 'audio16k/video_tracks/17-78' / str(sid) / trial / f'{trial}.wav'
            fdir = FE / 'face_crops_224' / trial / seg
            nfr = len(list(fdir.glob('f*.jpg'))) if fdir.is_dir() else 0
            if not wav.exists() or nfr < 4:
                n_skip += 1; continue
            y = LABEL_T2[lab] if task == 'T2' else LABEL_BIN[lab]
            self.items.append(dict(name=name, wav=str(wav), t0=t0, t1=t1,
                                   fdir=str(fdir), nfr=nfr, y=y, sid=sid))
        print(f'  dataset {os.path.basename(csv_path)}: usable={len(self.items)} skip={n_skip}',
              flush=True)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        it = self.items[i]
        y_full, sr = sf.read(it['wav'], dtype='float32', always_2d=True)
        y_full = y_full[:, 0]
        a, b = int(it['t0'] * sr), int(it['t1'] * sr)
        w = y_full[a:b] if b > a else y_full
        dur = max(len(w) / sr, 1e-3)
        new_sr = max(int(round(321.893491124260 * NUM_FRAMES / dur)), 1000)
        if abs(new_sr - sr) > 10:
            w = librosa.resample(w, orig_sr=sr, target_sr=new_sr).astype(np.float32)
        if len(w) >= TARGET_SAMPLES:
            w = w[:TARGET_SAMPLES]
        else:
            w = np.pad(w, (0, TARGET_SAMPLES - len(w)))
        # 16-frame uniform sampling (official linspace+round)
        idx = np.linspace(0, it['nfr'] - 1, NUM_FRAMES).round().astype(int)
        files = sorted(Path(it['fdir']).glob('f*.jpg'))
        imgs = [np.asarray(Image.open(files[j]).convert('RGB')) for j in idx]
        pix = self.proc(imgs, return_tensors='pt')['pixel_values'].squeeze(0)  # (16,3,224,224)
        return DC(visual=pix, audio=torch.from_numpy(w).unsqueeze(0), label=it['y']), \
            it['name'], it['sid']

def collate(batch):
    dcs = [b[0] for b in batch]
    vis = torch.stack([d.visual for d in dcs])
    aud = torch.stack([d.audio for d in dcs])           # (B,1,5150)
    lab = torch.tensor([d.label for d in dcs])
    names = [b[1] for b in batch]
    sids = [b[2] for b in batch]
    return DC(visual=vis, audio=aud, label=lab), names, sids

# ---------------- Training/evaluation ----------------
def run_split(task, proto, tr_csv, te_csv, num_classes, seed, epochs):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    proc = VideoMAEImageProcessor.from_pretrained(VIS_CKPT)
    tr_ds = AffaktDataset(tr_csv, task, proc)
    te_ds = AffaktDataset(te_csv, task, proc)
    tr_dl = DataLoader(tr_ds, batch_size=BATCH, shuffle=True, num_workers=4,
                       collate_fn=collate, drop_last=True)
    te_dl = DataLoader(te_ds, batch_size=BATCH, shuffle=False, num_workers=4,
                       collate_fn=collate)
    model = TransferOT(
        source_feature=SRC_H5, backbone_type='FusionModel',
        feature_dim=512, num_classes=num_classes,
        num_encoders=12, num_frames=NUM_FRAMES, hidden_dim=768,
        pretrained_model_visual=VIS_CKPT, pretrained_model_audio=None,
        adapter=True, num_adapter=12, adapter_type='efficient_conv', adapter_hidden_dim=32,
        xi=0.2, delta=0.5, epsilon=0.01, ot_max_iter=200, reduction=None,
        thresh=1e-5, num_map_layer=2, hidden_dim_map=128, nu=0.1, alpha=0.95)
    # adaptation point 4: per-sample softmax
    model.classifier = nn.Sequential(model.classifier[0], nn.Softmax(dim=1))
    model = model.to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=20, gamma=0.1)
    for ep in range(epochs):
        model.train()
        for dc, _, _ in tr_dl:
            opt.zero_grad()
            res = model(dc, train_stage=True)
            res.loss.backward()
            opt.step()
        sched.step()
        print(f'    [{task}/{proto}/seed{seed}] ep{ep+1}/{epochs} loss={res.loss.item():.4f}',
              flush=True)
    # final-round evaluation (no checkpoint selection)
    model.eval()
    probs, ys_all, names, sids = [], [], [], []
    with torch.no_grad():
        for dc, nm, sd in te_dl:
            res = model(dc, train_stage=False)
            probs.append(res.output.detach().float().cpu().numpy())
            ys_all.extend(dc.label.tolist()); names.extend(nm); sids.extend(sd)
    prob = np.concatenate(probs)
    y = np.array(ys_all); pred = prob.argmax(1)
    acc = accuracy_score(y, pred)
    balacc = balanced_accuracy_score(y, pred)
    f1m = f1_score(y, pred, average='macro')
    cm = confusion_matrix(y, pred).tolist()
    auc = roc_auc_score(y, prob[:, 1]) if num_classes == 2 else None
    np.savez_compressed(OOF / f'AFFAKT_{task}_{proto.replace("/", "_")}_seed{seed}.npz',
                        names=np.array(names), y=y, sids=np.array(sids), prob=prob,
                        config=dict(task=task, proto=proto, seed=seed, epochs=epochs,
                                    lr=LR, wd=WD, batch=BATCH, num_classes=num_classes,
                                    backbone='VideoMAE-base(K400)+Wav2Vec2-base(HF)',
                                    adapter='efficient_conv x12+x12', fusion='0.5/0.5',
                                    transfer='TransferOT xi=0.2 delta=0.5 nu=0.1 alpha=0.95 '
                                             'eps=0.01 ot_iter=200 map=2x128',
                                    source='FERV39k(all 38935) MAE-DFER official ferv39k_supervised ckpt',
                                    opt='AdamW+StepLR(20,0.1)',
                                    ckpt_select='none(final epoch)'))
    print(f'  [AFFAKT/{task}/{proto}/seed{seed}] n={len(y)} acc={acc:.3f} '
          f'balAcc={balacc:.3f} macroF1={f1m:.3f}'
          + (f' AUC={auc:.3f}' if auc else '') + f' cm={cm}', flush=True)
    return dict(acc=acc, f1=f1m)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--tasks', type=str, default='T1,T2,CSvsZQ,ZQvsJQ')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    NCLASS = {'T1': 2, 'T2': 3, 'CSvsZQ': 2, 'ZQvsJQ': 2}
    EPOCHS = 2 if args.smoke else 20
    SEEDS = (42,) if args.smoke else (42, 1, 7)
    for task in args.tasks.split(','):
        for proto, split_list in [('fixed', [('fixed__train.csv', 'fixed__test.csv')]),
                                  ('5fold', [(f'fold{k}__train.csv', f'fold{k}__test.csv')
                                             for k in range(5)])]:
            accs, f1s = [], []
            for tr_c, te_c in split_list:
                fold = tr_c.split('__')[0]
                sa, sf = [], []
                for seed in SEEDS:
                    r = run_split(task, f'{proto}:{fold}', str(PROTO / task / tr_c),
                                  str(PROTO / task / te_c), NCLASS[task], seed, EPOCHS)
                    sa.append(r['acc']); sf.append(r['f1'])
                accs.append(np.mean(sa)); f1s.append(np.mean(sf))
            print(f'[AFFAKT/{task}/{proto}] acc={np.mean(accs):.3f}±{np.std(accs):.3f} '
                  f'macroF1={np.mean(f1s):.3f}±{np.std(f1s):.3f}（seeds {SEEDS}）', flush=True)
    print('AFFAKT_ALL_DONE', flush=True)

if __name__ == '__main__':
    main()
