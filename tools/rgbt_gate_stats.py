#!/usr/bin/env python3
"""Gate interpretability statistics for the cm_sia model.

For a given (config, checkpoint, dataset) triple, runs extract_feat over the
whole dataset and reports per-level mean + std of the modality gate weights
[w_rgb, w_tir] for the 4 feature levels (Level 0 = shallowest ... Level 3).

Usage (on 3090, repo root, pf_rpn env):
    PYTHONPATH=. python tools/rgbt_gate_stats.py \
        --config configs/pf-rpn/RGBT/m3fd_cmsia_6ep.py \
        --checkpoint <path/to/best.pth> \
        --dataset m3fd_val
    (--dataset llvip_test additionally swaps in the LLVIP val pipeline)
"""
import argparse
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)

from mmengine.config import Config
from mmengine.registry import DefaultScope
from mmengine.runner import Runner

DefaultScope.get_instance('rgbt-gate-stats', scope_name='mmdet')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--dataset', choices=['m3fd_val', 'llvip_test',
                                          'flir_val'],
                    required=True)
    ap.add_argument('--subset-file', default=None,
                    help='optional txt of COCO image file_names; only those '
                         'images contribute to the gate statistics')
    args = ap.parse_args()

    subset = None
    if args.subset_file:
        subset = set()
        with open(args.subset_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    subset.add(line)
                    subset.add(os.path.basename(line))
        print(f'[gate stats] subset filter: {args.subset_file} '
              f'({len(subset) // 2} names)')

    cfg = Config.fromfile(args.config)
    if args.dataset == 'llvip_test':
        llvip = Config.fromfile(
            os.path.join(REPO, 'configs/pf-rpn/RGBT/llvip_avg_eval.py'))
        cfg.val_dataloader = llvip.val_dataloader

    runner = Runner.from_cfg(cfg)
    # load the EXPLICIT checkpoint (cfg.load_from would be the A0 hot-start,
    # whose state has no cmm keys -> gates would stay at zero-init 0.5/0.5)
    from mmengine.runner import load_checkpoint
    load_checkpoint(runner.model, args.checkpoint)
    model = runner.model
    model.eval()

    dl = Runner.build_dataloader(cfg.val_dataloader, seed=42)
    acc = [[] for _ in range(4)]
    n_imgs = 0
    with torch.no_grad():
        for data in dl:
            data = model.data_preprocessor(data, training=False)
            model.extract_feat(data['inputs'], data['data_samples'])
            gw = model._cmm_gate_weights
            assert gw is not None and len(gw) == 4
            keep = [True] * len(data['data_samples'])
            if subset is not None:
                for i, ds in enumerate(data['data_samples']):
                    p = ds.metainfo.get('img_path', '')
                    keep[i] = (p in subset) or (
                        os.path.basename(p) in subset)
            for l in range(4):
                w = gw[l].detach()
                if w.dim() == 4:
                    w = w.mean(dim=(2, 3))  # spatial mean PER BATCH:
                    # per-batch padded H/W may differ across batches
                acc[l].append(w[keep].cpu())  # (B_kept, 2)
            n_imgs += sum(keep)

    print(f'[gate stats] dataset={args.dataset} images={n_imgs}')
    print(f'[gate stats] checkpoint={args.checkpoint}')
    print('level | mean_w_rgb | std_w_rgb | mean_w_tir | std_w_tir')
    for l in range(4):
        w = torch.cat(acc[l], dim=0)  # (N, 2)
        m = w.mean(0)
        s = w.std(0)
        print(f'  L{l}  |   {m[0]:.4f}   |  {s[0]:.4f}   |   {m[1]:.4f}   '
              f'|  {s[1]:.4f}')
    print('GATE_STATS_DONE')


if __name__ == '__main__':
    main()
