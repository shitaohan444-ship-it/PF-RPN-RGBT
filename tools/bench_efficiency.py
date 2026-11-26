#!/usr/bin/env python3
"""Stage-6 Table 5: efficiency benchmark on 3090.

bs=1, input 1024x768 (3ch for A0, 6ch for RGB-T models), FP32,
warmup 20 + timed 100 forwards with torch.cuda.synchronize() per iter.
Metrics: total params, added (cmm) params, trainable params (hook logic
replicated exactly), training peak VRAM (parsed from existing train logs),
inference peak VRAM (torch.cuda.max_memory_allocated during timed loop),
avg latency and FPS.

Writes /path/to/rgbt_pf_rpn_repo/paper_assets/table5_efficiency.{json,md}
"""
import contextlib
import io
import json
import os
import re
import sys
import time
from types import SimpleNamespace

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
sys.path.insert(0, REPO)

from mmengine.config import Config
from mmengine.registry import DefaultScope
from mmengine.runner import load_checkpoint

from mmdet.engine.hooks import SelectiveFinetuneHook
from mmdet.engine.hooks.rgbt_freeze_hook import RGBTFreezeHook
from mmdet.registry import MODELS
from mmdet.structures import DetDataSample

DefaultScope.get_instance('bench-eff', scope_name='mmdet')

OUT_DIR = '/path/to/rgbt_pf_rpn_repo/paper_assets'
A0_CKPT = ('/path/to/pf_rpn_workspace/checkpoints/a0_run/'
           'a0_run/best_coco_bbox_AR@1000_epoch_3.pth')

SPECS = [
    # name, config, ckpt, n_channels, train-log, rgb_t freeze hook?
    ('A0 (PF-RPN, RGB)', 'configs/pf-rpn/pf-rpn_coco-imagenet.py',
     A0_CKPT, 3, '/path/to/pf_rpn_workspace/experiments/a0_run/'
     'train.log', False),
    ('Run A (avg)', 'configs/pf-rpn/RGBT/m3fd_avg_6ep.py',
     'checkpoints/rgbt_m3fd_avg_6ep/m3fd_avg_6ep/'
     'best_coco_bbox_AR@1000_epoch_*.pth', 6,
     'logs/m3fd_avg_6ep.log', True),
    ('Run B (CM-SIA v1)', 'configs/pf-rpn/RGBT/m3fd_cmsia_6ep.py',
     'checkpoints/rgbt_m3fd_cmsia_6ep/m3fd_cmsia_6ep/'
     'best_coco_bbox_AR@1000_epoch_*.pth', 6,
     'logs/m3fd_cmsia_6ep.log', True),
    ('Run C (CM-SIA v2)', 'configs/pf-rpn/RGBT/m3fd_cmsia_v2_6ep.py',
     'checkpoints/rgbt_m3fd_cmsia_v2_6ep/m3fd_cmsia_v2_6ep/'
     'best_coco_bbox_AR@1000_epoch_*.pth', 6,
     'logs/m3fd_cmsia_v2_6ep.log', True),
]


def best_ckpt(pattern):
    import glob
    hits = sorted(glob.glob(pattern))
    assert hits, pattern
    return hits[0]


def peak_vram_mb(log_path):
    vals = []
    with open(log_path, errors='ignore') as f:
        for line in f:
            m = re.search(r'memory:\s*([0-9.]+)', line)
            if m:
                vals.append(float(m.group(1)))
    assert vals, f'no memory lines in {log_path}'
    return max(vals)


def apply_freeze(model, use_rgbt_freeze):
    with contextlib.redirect_stdout(io.StringIO()):
        SelectiveFinetuneHook().before_train(SimpleNamespace(model=model))
        if use_rgbt_freeze:
            RGBTFreezeHook(prefixes=('backbone.', 'neck.')).before_train(
                SimpleNamespace(model=model))
    return model


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for name, cfg_path, ckpt_pattern, nch, train_log, use_freeze in SPECS:
        cfg = Config.fromfile(cfg_path)
        model = MODELS.build(cfg.model).cuda()
        load_checkpoint(model, best_ckpt(ckpt_pattern))
        model.eval()

        total = sum(p.numel() for p in model.parameters())
        added = sum(p.numel() for nm, p in model.named_parameters()
                    if 'cmm_' in nm)
        apply_freeze(model, use_freeze)
        trainable = sum(p.numel() for p in model.parameters()
                        if p.requires_grad)

        x = torch.randn(1, nch, 768, 1024, device='cuda')
        samples = []
        for _ in range(1):
            ds = DetDataSample()
            ds.set_metainfo({'img_shape': (768, 1024),
                             'ori_shape': (768, 1024),
                             'batch_input_shape': (768, 1024),
                             'scale_factor': (1.0, 1.0),
                             'flip': False,
                             'flip_direction': None})
            samples.append(ds)

        with torch.no_grad():
            for _ in range(20):  # warmup
                model.predict(x, samples)
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
            times = []
            for _ in range(100):
                t0 = time.perf_counter()
                model.predict(x, samples)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1000)
            infer_vram_gb = torch.cuda.max_memory_allocated() / 1024 ** 3

        avg_ms = sum(times) / len(times)
        train_gb = peak_vram_mb(train_log) / 1024
        rows.append({
            'model': name,
            'total_params_M': total / 1e6,
            'added_fusion_params_M': added / 1e6,
            'trainable_params_M': trainable / 1e6,
            'train_peak_vram_GB': train_gb,
            'infer_peak_vram_GB': infer_vram_gb,
            'latency_ms': avg_ms,
            'fps': 1000.0 / avg_ms,
        })
        print(f'[bench] {name}: total={total/1e6:.2f}M added={added/1e6:.3f}M '
              f'trainable={trainable/1e6:.2f}M train_vram={train_gb:.2f}GB '
              f'infer_vram={infer_vram_gb:.2f}GB '
              f'latency={avg_ms:.1f}ms fps={1000/avg_ms:.1f}')
        del model, x
        torch.cuda.empty_cache()

    with open(os.path.join(OUT_DIR, 'table5_efficiency.json'), 'w') as f:
        json.dump(rows, f, indent=2)

    lines = [
        '# Table 5: Efficiency comparison (RTX 3090, bs=1, FP32, '
        '1024x768, 100 runs after 20 warmups)',
        '',
        '| Model | Total Params (M) | Added Fusion (M) | Trainable (M) | '
        'Train Peak VRAM (GB) | Infer Peak VRAM (GB) | Latency (ms/img) | '
        'FPS |',
        '|---|---|---|---|---|---|---|---|',
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['total_params_M']:.2f} | "
            f"{r['added_fusion_params_M']:.3f} | "
            f"{r['trainable_params_M']:.2f} | {r['train_peak_vram_GB']:.2f} | "
            f"{r['infer_peak_vram_GB']:.2f} | {r['latency_ms']:.1f} | "
            f"{r['fps']:.1f} |")
    lines.append('')
    with open(os.path.join(OUT_DIR, 'table5_efficiency.md'), 'w') as f:
        f.write('\n'.join(lines))
    print('BENCH_DONE')


if __name__ == '__main__':
    main()
