#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v50a: GenLie adapted feature extraction (VideoMAEv2-Base CLS, official run_extract logic)
official pipeline: <=128 frames uniform sampling -> 16 frames per clip (zero-pad if short) -> VideoMAEImageProcessor ->
backbone.model.forward_features -> CLS -> (T,768) cache.
adaptation: data swapped to this dataset's face_crops_224 segments (all+expression); weights via the HF mirror.
output: /home/lijt/genlie/feats/{name}.pt; ends with GENLIE_EXTRACT_DONE
usage: venv/bin/python extract_genlie_v50a.py <gpu> [--limit N]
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
    # adaptation patch: transformers 5.23's _finalize_model_loading accesses
    # model.all_tied_weights_keys (new in 5.x) is not defined by the VideoMAEv2 remote code.
    # Before finalize, add an empty table for this class, keeping the rest of the loading logic unchanged.
    _orig_finalize = _mu.PreTrainedModel._finalize_model_loading
    def _patched_finalize(model, load_config, loading_info):
        if not hasattr(model, 'all_tied_weights_keys'):
            type(model).all_tied_weights_keys = {}
        return _orig_finalize(model, load_config, loading_info)
    _mu.PreTrainedModel._finalize_model_loading = staticmethod(_patched_finalize)
    ckpt = 'OpenGVLab/VideoMAEv2-Base'
    mcfg = AutoConfig.from_pretrained(ckpt, trust_remote_code=True)
    backbone = AutoModel.from_pretrained(ckpt, config=mcfg, trust_remote_code=True).to(DEV).eval()
    # adaptation patch 2: pos_embed is a deterministic sinusoid table (use_learnable_pos_emb=false),
    # The meta-device initialization in transformers 5.x would leave it on meta (the checkpoint lacks this key).
    # After loading, recompute with the remote module's get_sinusoid_encoding_table.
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
        # 16 frames per clip; pad with zero frames if short (official segment_frames_pad_zero logic)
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
