#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v49: adapted implementation of PECL (ICCV 2023) on this dataset
official: https://github.com/NMS05/Audio-Visual-Deception-Detection-DOLOS-Dataset-and-Parameter-Efficient-Crossmodal-Learning
kept from official: model structure (cnn_face + ViT-B/16 first-4-layer efficient_conv adapter; Wav2Vec2-base first 4 layers
  efficient_conv adapter; PAVF cross2 layer-wise cross fusion; 64 tokens; batch16; 30 epochs; Adam;
  plain CE; seeds 2222/321; audio resampling fixed-length formula 321.893491124260*num_tokens/duration).
adaptation points (must be disclosed in the paper):
  (1) torchaudio is unavailable in the torch 2.15 environment -> load Wav2Vec2-base via transformers instead
    (facebook/wav2vec2-base, the same official checkpoint); audio reading/resampling via soundfile/librosa;
  (2) the classification head supports 3 classes (T2); the official one is binary only;
  (3) the official code selects the best epoch on the test set (best-on-test) -- violating this project's statistical discipline; changed to final-round evaluation,
    no checkpoint selection; lr is chosen by a subject-level val inside the training set (--lr_select mode);
  (4) data are all-condition segments of this dataset (same-session speaking videos, audio-visual synchronized); audio sliced online by t_start/t_end;
  (5) MUMIN auxiliary supervision is not reproduced (this dataset has no MUMIN annotations).
output: /home/lijt/pecl/oof/{task}_{proto}_seed{s}.npz (names/y/sid/prob/config)
      log lines [PECL/{task}/{proto}]; ends with PECL_ALL_DONE
usage: venv/bin/python train_pecl_v49.py <gpu> [--tasks T1,T2,CSvsZQ,ZQvsJQ] [--lr 1e-4]
      [--lr_select] [--smoke]
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv, time, argparse, random
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from pathlib import Path
from collections import Counter
from torch.utils.data import Dataset, DataLoader
import torchvision
from torchvision.models.vision_transformer import EncoderBlock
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
OOF = Path('/home/lijt/pecl/oof')
OOF.mkdir(parents=True, exist_ok=True)
DEV = 'cuda'
NUM_TOKENS = 64
FRAME_SIZE = 160
TARGET_SAMPLES = int(round(321.893491124260 * NUM_TOKENS))  # 20601

# ---------------- Data ----------------
segs_meta = {f"{int(r['subject_id'])}-{r['strategy_code']}-{r['modality']}__{r['seg_id'].split('/')[-1]}":
             (float(r['t_start']), float(r['t_end']),
              f"{int(r['subject_id'])}-{r['strategy_code']}-{r['modality']}",
              r['seg_id'].split('/')[-1], int(r['subject_id']), r['strategy_code'])
             for r in csv.DictReader(open(FE / 'videomae_seg_meta.csv', encoding='utf-8-sig'))
             if r['modality'] == 'all'}

LABEL_BIN = {'truth': 0, 'deception': 1}
LABEL_T2 = {'CS': 0, 'ZQ': 1, 'JQ': 2}

class PeclDataset(Dataset):
    """Adapted AudioVisualDataset: this dataset's layout + multi-class labels; resampling/frame-sampling logic same as official"""
    def __init__(self, csv_path, task):
        self.task = task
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
        new_sr = max(int(321.893491124260 * NUM_TOKENS / dur), 1000)
        w = librosa.resample(w, orig_sr=sr, target_sr=new_sr).astype(np.float32)
        if len(w) >= TARGET_SAMPLES:
            w = w[:TARGET_SAMPLES]
        else:
            w = np.pad(w, (0, TARGET_SAMPLES - len(w)))
        # 64-frame uniform sampling (official linspace+round logic)
        idx = np.linspace(0, it['nfr'] - 1, NUM_TOKENS).round().astype(int)
        frames = []
        files = sorted(Path(it['fdir']).glob('f*.jpg'))
        for j in idx:
            img = np.asarray(Image.open(files[j]).convert('RGB'), dtype=np.float32) / 255.0
            t = torch.from_numpy(img).permute(2, 0, 1)
            t = F.interpolate(t.unsqueeze(0), size=(FRAME_SIZE, FRAME_SIZE),
                              mode='bilinear', align_corners=False).squeeze(0)
            t = (t - torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)) / \
                torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            frames.append(t)
        return torch.from_numpy(w).unsqueeze(0), torch.stack(frames), it['y'], it['name'], it['sid']

def collate(batch):
    waves = [b[0] for b in batch]
    faces = torch.stack([b[1] for b in batch])
    ys = torch.tensor([b[2] for b in batch])
    names = [b[3] for b in batch]
    sids = [b[4] for b in batch]
    return torch.stack(waves), faces, ys, names, sids

# ---------------- Model (structure same as official; W2V2 loaded via transformers) ----------------
class AttnOnly(nn.Module):
    """HF Wav2Vec2Attention returns a tuple; wrap it to match torchaudio SelfAttention behavior"""
    def __init__(self, attn):
        super().__init__()
        self.attn = attn
    def forward(self, x):
        return self.attn(x)[0]

class Efficient_Conv_Pass(nn.Module):
    def __init__(self):
        super().__init__()
        self.adapter_down = nn.Linear(768, 32)
        self.adapter_gelu = nn.GELU()
        self.adapter_1d_cnn = nn.Conv1d(32, 32, 3, 1, padding='same', bias=True)
        self.adapter_up = nn.Linear(32, 768)
        self.adapter_norm = nn.LayerNorm(768, eps=1e-05)
    def forward(self, x):
        down = self.adapter_gelu(self.adapter_down(x)).permute(0, 2, 1)
        conv = self.adapter_gelu(self.adapter_1d_cnn(down)).permute(0, 2, 1)
        up = self.adapter_gelu(self.adapter_up(conv))
        return self.adapter_norm(up + x)

class w2v2_adapter_conv_hf(nn.Module):
    """Official w2v2_adapter_conv with input layers replaced by HF Wav2Vec2EncoderLayer attributes"""
    def __init__(self, layer):
        super().__init__()
        self.attention = nn.Sequential(AttnOnly(layer.attention), layer.dropout, layer.layer_norm)
        self.mhsa_conv_pass = Efficient_Conv_Pass()
        self.ffn_conv_pass = Efficient_Conv_Pass()
        self.adapter_norm1 = nn.LayerNorm(768, eps=1e-05)
        self.adapter_norm2 = nn.LayerNorm(768, eps=1e-05)
        self.feed_forward = nn.Sequential(layer.feed_forward, layer.final_layer_norm)
    def forward(self, x):
        mhsa = self.attention(x) + x + self.mhsa_conv_pass(x)
        mhsa = self.adapter_norm1(mhsa)
        ffn = self.feed_forward(mhsa) + mhsa + self.ffn_conv_pass(mhsa)
        return self.adapter_norm2(ffn)

class vit_adapter_conv(nn.Module):
    """Official vit_adapter_conv (torchvision EncoderBlock attributes ln_1/self_attention/dropout/ln_2/mlp)"""
    def __init__(self, layer):
        super().__init__()
        self.ln1 = layer.ln_1
        self.attention = layer.self_attention
        self.drop = layer.dropout
        self.mhsa_conv_pass = Efficient_Conv_Pass()
        self.ffn_conv_pass = Efficient_Conv_Pass()
        self.adapter_norm1 = nn.LayerNorm(768, eps=1e-05)
        self.adapter_norm2 = nn.LayerNorm(768, eps=1e-05)
        self.feed_forward = nn.Sequential(layer.ln_2, layer.mlp)
    def forward(self, x):
        norm_x = self.ln1(x)
        attention, _ = self.attention(query=norm_x, key=norm_x, value=norm_x, need_weights=False)
        mhsa = self.drop(attention) + x + self.mhsa_conv_pass(x)
        mhsa = self.adapter_norm1(mhsa)
        ffn = self.feed_forward(mhsa) + mhsa + self.ffn_conv_pass(mhsa)
        return self.adapter_norm2(ffn)

class conv2d_block(nn.Module):
    def __init__(self, cin, cout, pad='same', k=3, s=1):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, s, pad, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.relu = nn.ReLU()
    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))

class cnn_face(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = conv2d_block(3, 64, k=7, pad=(3, 3), s=2)
        self.layer1 = nn.Sequential(conv2d_block(64, 64), conv2d_block(64, 64))
        self.conv2 = conv2d_block(64, 128, k=3, pad=(1, 1), s=2)
        self.layer2 = nn.Sequential(conv2d_block(128, 128), conv2d_block(128, 128))
        self.conv3 = conv2d_block(128, 256, k=3, pad=(1, 1), s=2)
        self.layer3 = nn.Sequential(conv2d_block(256, 256), conv2d_block(256, 256))
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
    def forward(self, x):
        x = self.conv1(x)
        x = self.layer1(x) + x
        x = self.conv2(x)
        x = self.layer2(x) + x
        x = self.conv3(x)
        x = self.layer3(x) + x
        return self.avg_pool(x)

class CrossFusionModule(nn.Module):
    def __init__(self, dim=256):
        super().__init__()
        self.project_audio = nn.Linear(768, dim)
        self.project_vision = nn.Linear(768, dim)
        self.corr_weights = nn.Parameter(torch.empty(dim, dim))
        nn.init.xavier_normal_(self.corr_weights)
        self.project_bottleneck = nn.Sequential(
            nn.Linear(dim * 2, 64), nn.LayerNorm(64, eps=1e-05), nn.ReLU())
    def forward(self, audio_feat, visual_feat):
        audio_feat = self.project_audio(audio_feat)
        visual_feat = self.project_vision(visual_feat)
        visual_feat = visual_feat.transpose(1, 2)
        a1 = torch.matmul(audio_feat, self.corr_weights)
        cc_mat = torch.bmm(a1, visual_feat)
        audio_att = F.softmax(cc_mat, dim=1)
        visual_att = F.softmax(cc_mat.transpose(1, 2), dim=1)
        atten_audio = torch.bmm(audio_feat.transpose(1, 2), audio_att) + audio_feat.transpose(1, 2)
        atten_visual = torch.bmm(visual_feat, visual_att) + visual_feat
        return self.project_bottleneck(torch.cat((atten_audio, atten_visual), dim=1).transpose(1, 2))

class PeclFusion(nn.Module):
    """Official Fusion(cross2, num_encoders=4, adapter=efficient_conv); the classification head supports num_classes"""
    def __init__(self, num_classes=2, num_encoders=4):
        super().__init__()
        from transformers import Wav2Vec2Model
        w2v2 = Wav2Vec2Model.from_pretrained('facebook/wav2vec2-base')
        for p in w2v2.parameters():
            p.requires_grad = False
        self.w2v2_feature_extractor = w2v2.feature_extractor
        self.w2v2_feature_projection = w2v2.feature_projection
        self.w2v2_pos_conv = w2v2.encoder.pos_conv_embed
        self.w2v2_ln = w2v2.encoder.layer_norm
        self.w2v2_drop = w2v2.encoder.dropout
        self.audio_layers = nn.ModuleList(
            [w2v2_adapter_conv_hf(w2v2.encoder.layers[i]) for i in range(num_encoders)])

        self.projection = nn.Sequential(nn.Linear(256, 768), nn.ReLU())
        try:
            vit_b_16 = torchvision.models.vit_b_16(weights='IMAGENET1K_V1')
        except TypeError:
            vit_b_16 = torchvision.models.vit_b_16(pretrained=True)
        for p in vit_b_16.parameters():
            p.requires_grad = False
        vit = vit_b_16.encoder
        self.pos_embedding = nn.Parameter(torch.empty(1, NUM_TOKENS, 768).normal_(std=0.02))
        self.visual_layers = nn.ModuleList(
            [vit_adapter_conv(vit.layers[i]) for i in range(num_encoders)])
        self.cnn_feature_extractor = cnn_face()
        self.cross_layers = nn.ModuleList(
            [CrossFusionModule(dim=256) for _ in range(num_encoders)])
        self.classifier = nn.Sequential(nn.Linear(64 * num_encoders, 64),
                                        nn.Dropout(p=0.5), nn.Linear(64, num_classes))

    def forward(self, wave, faces):
        # audio frontend (official frozen pipeline; HF structurally-equivalent decomposition)
        x = self.w2v2_feature_extractor(wave)
        if isinstance(x, tuple):
            x = x[0]
        x = x.transpose(1, 2)                                   # (B,T,512)
        x = self.w2v2_feature_projection(x)                     # LN+proj+drop → (B,T,768)
        if isinstance(x, tuple):
            x = x[0]
        x = x + self.w2v2_pos_conv(x)
        audios = self.w2v2_drop(self.w2v2_ln(x))                # (B,64,768)
        # visual frontend
        b_s, nf, C, H, W = faces.shape
        f = self.cnn_feature_extractor(faces.reshape(b_s * nf, C, H, W))
        f = f.reshape(b_s, nf, 256)
        faces_t = self.projection(f) + self.pos_embedding       # (B,64,768)
        feat_ls = []
        for a_net, v_net, cross in zip(self.audio_layers, self.visual_layers, self.cross_layers):
            audios = a_net(audios)
            faces_t = v_net(faces_t)
            feat_ls.append(cross(audios, faces_t))
        fused = torch.cat(feat_ls, dim=-1)
        return torch.mean(self.classifier(fused), 1)

# ---------------- Training/evaluation ----------------
def run_split(task, proto, tr_csv, te_csv, num_classes, lr, seed, epochs, tag_extra=''):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    tr_ds, te_ds = PeclDataset(tr_csv, task), PeclDataset(te_csv, task)
    tr_dl = DataLoader(tr_ds, batch_size=16, shuffle=True, num_workers=4,
                       collate_fn=collate, drop_last=False)
    te_dl = DataLoader(te_ds, batch_size=16, shuffle=False, num_workers=4,
                       collate_fn=collate)
    model = PeclFusion(num_classes=num_classes).to(DEV)
    opt = torch.optim.Adam(model.parameters(), lr=lr)   # official: one Adam over all trainable parameters
    ce = nn.CrossEntropyLoss()                          # official: plain CE
    for ep in range(epochs):
        model.train()
        for waves, faces, ys, _, _ in tr_dl:
            waves = waves.squeeze(1).to(DEV)
            faces, ys = faces.to(DEV), ys.to(DEV)
            opt.zero_grad()
            loss = ce(model(waves, faces), ys)
            loss.backward()
            opt.step()
    # final-round evaluation (no checkpoint selection)
    model.eval()
    probs, ys_all, names, sids = [], [], [], []
    with torch.no_grad():
        for waves, faces, ys, nm, sd in te_dl:
            waves = waves.squeeze(1).to(DEV)
            logits = model(waves, faces.to(DEV))
            probs.append(torch.softmax(logits, 1).cpu().numpy())
            ys_all.extend(ys.tolist()); names.extend(nm); sids.extend(sd)
    prob = np.concatenate(probs)
    y = np.array(ys_all); pred = prob.argmax(1)
    acc = accuracy_score(y, pred)
    balacc = balanced_accuracy_score(y, pred)
    f1m = f1_score(y, pred, average='macro')
    cm = confusion_matrix(y, pred).tolist()
    auc = roc_auc_score(y, prob[:, 1]) if num_classes == 2 else None
    tag = f'{task}/{proto}{tag_extra}'
    np.savez_compressed(OOF / f'PECL_{tag.replace("/", "_")}_seed{seed}.npz',
                        names=np.array(names), y=y, sids=np.array(sids), prob=prob,
                        config=dict(task=task, proto=proto, lr=lr, seed=seed,
                                    epochs=epochs, num_classes=num_classes,
                                    backbone='wav2vec2-base(HF)+ViT-B/16(ImageNet)',
                                    adapter='efficient_conv', num_encoders=4,
                                    fusion='cross2/PAVF', batch=16, opt='Adam',
                                    loss='plainCE', ckpt_select='none(final epoch)'))
    print(f'  [PECL/{tag}/seed{seed}] n={len(y)} acc={acc:.3f} balAcc={balacc:.3f} '
          f'macroF1={f1m:.3f}' + (f' AUC={auc:.3f}' if auc else '') + f' cm={cm}', flush=True)
    return dict(acc=acc, balacc=balacc, f1=f1m, auc=auc)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('gpu', type=str, nargs='?', default='0')
    ap.add_argument('--tasks', type=str, default='T1,T2,CSvsZQ,ZQvsJQ')
    ap.add_argument('--lr', type=float, default=None)
    ap.add_argument('--lr_select', action='store_true')
    ap.add_argument('--smoke', action='store_true')
    args = ap.parse_args()
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    tasks = args.tasks.split(',')
    NCLASS = {'T1': 2, 'T2': 3, 'CSvsZQ': 2, 'ZQvsJQ': 2}
    EPOCHS = 2 if args.smoke else 30
    SEEDS = (2222,) if args.smoke else (2222, 321)

    if args.lr_select:
        # subject-level val inside the training set (the 212 fixed/train segments split 85/15 by subject, seed 0) for lr selection
        base = list(csv.DictReader(open(PROTO / 'T1/fixed__train.csv', encoding='utf-8')))
        sids = sorted({int(segs_meta[r['file_name']][4]) for r in base})
        rng = np.random.default_rng(0)
        val_s = set(rng.choice(sids, size=max(1, len(sids) // 7), replace=False).tolist())
        tr_p, va_p = Path('/home/lijt/pecl/lrsel_tr.csv'), Path('/home/lijt/pecl/lrsel_va.csv')
        for p, keep in ((tr_p, lambda s: s not in val_s), (va_p, lambda s: s in val_s)):
            with open(p, 'w', newline='', encoding='utf-8') as f:
                w = csv.writer(f); w.writerow(['file_name', 'label'])
                for r in base:
                    if keep(int(segs_meta[r['file_name']][4])):
                        w.writerow([r['file_name'], r['label']])
        for lr in (1e-4, 1e-3):
            print(f'== lr_select lr={lr} ==', flush=True)
            run_split('T1', 'lrsel', str(tr_p), str(va_p), 2, lr, 2222, 20)
        print('LR_SELECT_DONE', flush=True)
        return

    lr = args.lr if args.lr is not None else 1e-4
    for task in tasks:
        res = {}
        for proto, split_list in [('fixed', [('fixed__train.csv', 'fixed__test.csv')])] + \
                [('5fold', [(f'fold{k}__train.csv', f'fold{k}__test.csv') for k in range(0, 5)])]:
            accs, f1s = [], []
            for tr_c, te_c in split_list:
                fold = tr_c.split('__')[0]
                sa, sf = [], []
                for seed in SEEDS:
                    r = run_split(task, f'{proto}:{fold}', str(PROTO / task / tr_c),
                                  str(PROTO / task / te_c), NCLASS[task], lr, seed, EPOCHS)
                    sa.append(r['acc']); sf.append(r['f1'])
                accs.append(np.mean(sa)); f1s.append(np.mean(sf))
            res[proto] = (np.mean(accs), np.std(accs), np.mean(f1s), np.std(f1s))
            print(f'[PECL/{task}/{proto}] acc={res[proto][0]:.3f}±{res[proto][1]:.3f} '
                  f'macroF1={res[proto][2]:.3f}±{res[proto][3]:.3f}（seeds {SEEDS}）', flush=True)
    print('PECL_ALL_DONE', flush=True)

if __name__ == '__main__':
    main()
