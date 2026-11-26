#!/usr/bin/env python3
"""Stage-5A single-stream forward tests (RGB-T trunk optimization).

Run on 3090, repo root:
    PYTHONPATH=. python tests/test_single_stream.py

Checks:
  1. rgb_only / tir_only invoke the shared trunk (backbone+neck) EXACTLY
     ONCE per forward (hook counting), instead of twice as before.
  2. Bit-exact equivalence (0.00e+00) with the ORIGINAL double-trunk
     implementation: the optimized extract_feat output must equal the
     reference computed by running backbone+neck on the selected 3-ch
     slice explicitly.
  3. Wall-clock speedup of rgb_only vs avg (avg still runs both trunks).
"""
import os
import sys
import time

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)

from mmengine.config import Config
from mmengine.registry import DefaultScope
from mmengine.runner import load_checkpoint

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample

DefaultScope.get_instance('single-stream-test', scope_name='mmdet')

A0_CKPT = ('/path/to/pf_rpn_workspace/checkpoints/a0_run/'
           'a0_run/best_coco_bbox_AR@1000_epoch_3.pth')


def build_cfg(fusion_mode):
    cfg = Config.fromfile(os.path.join(
        REPO, 'configs/pf-rpn/RGBT/m3fd_base_6ep.py'))
    cfg.model.fusion_mode = fusion_mode
    return cfg


def make_batch(bs=2, h=512, w=800):
    torch.manual_seed(7)
    x = torch.randn(bs, 6, h, w).cuda()
    samples = []
    for _ in range(bs):
        ds = DetDataSample()
        ds.set_metainfo({'img_shape': (h, w), 'ori_shape': (h, w),
                         'batch_input_shape': (h, w)})
        samples.append(ds)
    return x, samples


def ref_trunk(model, x):
    """Original implementation: run the trunk on ONE modality slice."""
    with torch.no_grad():
        f = model.backbone(x)
        f = model.neck(f)
    return f


def test_single_stream():
    x, samples = make_batch()
    x_rgb = x[:, :3]
    x_tir = x[:, 3:]

    for mode, ref in [('rgb_only', x_rgb), ('tir_only', x_tir)]:
        m = MODELS.build(build_cfg(mode).model).cuda()
        load_checkpoint(m, A0_CKPT)
        m.eval()
        counts = {'backbone': 0, 'neck': 0}

        def mk(name):
            def hook(module, args, kwargs, output=None):
                counts[name] += 1
                return output
            return hook

        handles = [
            m.backbone.register_forward_hook(mk('backbone')),
            m.neck.register_forward_hook(mk('neck')),
        ]
        with torch.no_grad():
            out = m.extract_feat(x, samples)
        for h in handles:
            h.remove()
        assert counts['backbone'] == 1, (
            f'{mode}: backbone ran {counts["backbone"]}x, expected 1')
        assert counts['neck'] == 1, (
            f'{mode}: neck ran {counts["neck"]}x, expected 1')
        ref_feats = ref_trunk(m, ref)
        neq = sum(int((a != b).sum()) for a, b in zip(out, ref_feats))
        print(f'[{mode}] trunk calls backbone={counts["backbone"]} '
              f'neck={counts["neck"]}  unequal elems vs original impl = {neq}')
        assert neq == 0, f'{mode}: output differs from original impl'
        del m
    print('SINGLE_STREAM_TESTS_PASS')


def test_timing():
    m_rgb = MODELS.build(build_cfg('rgb_only').model).cuda()
    load_checkpoint(m_rgb, A0_CKPT)
    m_rgb.eval()
    m_avg = MODELS.build(build_cfg('avg').model).cuda()
    load_checkpoint(m_avg, A0_CKPT)
    m_avg.eval()
    x, samples = make_batch()

    def bench(m, n=5):
        with torch.no_grad():
            for _ in range(2):  # warmup
                m.extract_feat(x, samples)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(n):
                m.extract_feat(x, samples)
            torch.cuda.synchronize()
            return (time.perf_counter() - t0) / n

    t_rgb = bench(m_rgb)
    t_avg = bench(m_avg)
    print(f'[timing] rgb_only {t_rgb * 1000:.1f} ms/fwd | avg(dual-trunk) '
          f'{t_avg * 1000:.1f} ms/fwd | ratio {t_rgb / t_avg:.3f}')
    assert t_rgb < t_avg * 0.75, 'rgb_only should be markedly faster'


if __name__ == '__main__':
    test_single_stream()
    test_timing()
