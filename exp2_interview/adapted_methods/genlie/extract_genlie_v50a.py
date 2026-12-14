#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v50a：GenLie 适配版特征提取（VideoMAEv2-Base CLS，官方 run_extract 逻辑）
官方流程：≤128 帧均匀采样 → 16 帧一段（不足补零帧）→ VideoMAEImageProcessor →
backbone.model.forward_features → CLS → (T,768) 缓存。
适配：数据换本数据集 face_crops_224 片段（all+expression）；权重走 HF 镜像。
输出：/home/lijt/genlie/feats/{name}.pt；结尾 GENLIE_EXTRACT_DONE
用法: venv/bin/python extract_genlie_v50a.py <gpu> [--limit N]
"""

import os
DECEPTION_WORK = os.environ.get("DECEPTION_WORK", "/mnt/disk3/deception_work")

import os, sys, csv
os.environ['CUDA_VISIBLE_DEVICES__UNUSED'] = ''
import numpy as np
import torch
from pathlib import Path
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

WORK = Path(DECEPTION_WORK)
OUT = Path('/home/lijt/genlie/feats')
OUT.mkdir(parents=True, exist_ok=True)
SEG_LEN = 16
MAX_FRAMES = 128
DEV = 'cuda'

def main():
    import sys
    gpu = sys.argv[1] if len(sys.argv) > 1 else '2'
    os.environ['CUDA_VISIBLE_DEVICES'] = gpu
    limit = None
    if '--limit' in sys.argv:
        limit = int(sys.argv[sys.argv.index('--limit') + 1])

    from transformers import AutoConfig, AutoModel, VideoMAEImageProcessor
    import transformers.modeling_utils as _mu
    # 适配补丁：transformers 5.23 的 _finalize_model_loading 访问
    # model.all_tied_weights_keys（5.x 新增），而 VideoMAEv2 远程代码未定义该属性。
    # 在 finalize 前为该类补一个空表，保持其余加载逻辑不变。
    _orig_finalize = _mu.PreTrainedModel._finalize_model_loading
    def _patched_finalize(model, load_config, loading_info):
        if not hasattr(model, 'all_tied_weights_keys'):
            type(model).all_tied_weights_keys = {}
        return _orig_finalize(model, load_config, loading_info)
    _mu.PreTrainedModel._finalize_model_loading = staticmethod(_patched_finalize)
    ckpt = 'OpenGVLab/VideoMAEv2-Base'
    mcfg = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
    backbone = AutoModel.from_pretrained(ckpt, config=mcfg, trust_remote_code=True).to(DEV).eval()
    # 适配补丁 2：pos_embed 为确定性正弦表（use_learnable_pos_emb=false），
    # transformers 5.x 的 meta 设备初始化会让它留在 meta 上（检查点无此键）。
    # 加载后用远程模块的 get_sinusoid_encoding_table 现算重建。
    _m = backbone.model
    if getattr(_m, 'pos_embed', None) is not None and getattr(_m.pos_embed, 'is_meta', False):
        _mod = next((v for k, v in sys.modules.items() if 'modeling_videomaev2' in k), None)
        _m.pos_embed = _mod.get_sinusoid_encoding_table(_m.patch_embed.num_patches, _m.embed_dim)
    proc = VideoMAEImageProcessor.from_pretrained(ckpt)
    print('backbone loaded:', mcfg.model_type if hasattr(mcfg, 'model_type') else type(backbone).__name__,
          flush=True)

    segs = list(csv.DictReader(open(WORK / 'features/videomae_seg_meta.csv', encoding='utf-8-sig')))
    if limit:
        segs = segs[:limit]
    n_done = n_skip = 0
    for r in segs:
        sid = int(r['subject_id'])
        trial = f"{sid}-{r['strategy_code']}-{r['modality']}"
        seg = r['seg_id'].split('/')[-1]
        name = f'{trial}__{seg}'
        out_f = OUT / f'{name}.pt'
        if out_f.exists():
            n_done += 1
            continue
        fdir = WORK / 'features/face_crops_224' / trial / seg
        files = sorted(fdir.glob('f*.jpg')) if fdir.is_dir() else []
        if len(files) < 1:
            n_skip += 1
            continue
        if len(files) > MAX_FRAMES:
            idx = [min(int(i * len(files) / MAX_FRAMES), len(files) - 1) for i in range(MAX_FRAMES)]
            files = [files[i] for i in idx]
        frames = [torch.tensor(np.array(Image.open(p).convert('RGB')).transpose(2, 0, 1)).float()
                  for p in files]
        # 16 帧一段，不足补零帧（官方 segment_frames_pad_zero 逻辑）
        zero = torch.zeros((3, 224, 224))
        chunks = []
        for i in range(0, len(frames), SEG_LEN):
            ch = frames[i:i + SEG_LEN]
            ch = ch + [zero.clone() for _ in range(SEG_LEN - len(ch))]
            chunks.append(ch)
        seg_feats = []
        with torch.no_grad():
            for ch in chunks:
                pix = proc(ch, return_tensors='pt', do_rescale=True)['pixel_values'].to(DEV)
                pix = pix.permute(0, 2, 1, 3, 4)           # (1,C,T,H,W)
                f = backbone.model.forward_features(pix)
                c = f[:, 0, :] if f.dim() == 3 else f      # CLS
                seg_feats.append(c.squeeze(0).cpu())
        torch.save(torch.stack(seg_feats), out_f)          # (T,768)
        n_done += 1
        if n_done % 50 == 0:
            print(f'extract {n_done}/{len(segs)}', flush=True)
    print(f'GENLIE_EXTRACT_DONE done={n_done} skip={n_skip}', flush=True)

if __name__ == '__main__':
    main()
