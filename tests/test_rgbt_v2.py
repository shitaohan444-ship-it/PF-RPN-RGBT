#!/usr/bin/env python3
"""Stage-3 unit tests: CM-SIA v2 / TG-CGQS.

Run on the 3090 with the pf_rpn env, from the repo root:
    PYTHONPATH=. python tests/test_rgbt_v2.py

Tests:
  1. Zero-init equivalence: with the A0 best checkpoint loaded and NO
     training, the forward output of cm_sia_v2 (use_tg_cgqs False AND True)
     must be elementwise identical to fusion_mode='avg' (max diff < 1e-5):
     (a) extract_feat at all 4 levels;
     (b) the full forward_transformer output dict (pre_decoder injection
         included -> top-k selection identical).
  2. cmm_* parameter budget < 0.25M for both v2 variants.
"""
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)

from mmengine.config import Config
from mmengine.registry import DefaultScope
from mmengine.runner import load_checkpoint

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample

DefaultScope.get_instance('rgbt-v2-test', scope_name='mmdet')

A0_CKPT = ('/path/to/pf_rpn_workspace/checkpoints/a0_run/'
           'a0_run/best_coco_bbox_AR@1000_epoch_3.pth')

CFG = Config.fromfile(
    os.path.join(REPO, 'configs/pf-rpn/RGBT/m3fd_base_6ep.py'))


def build(fusion_mode, use_tg):
    cfg = Config.fromfile(
        os.path.join(REPO, 'configs/pf-rpn/RGBT/m3fd_base_6ep.py'))
    cfg.model.fusion_mode = fusion_mode
    cfg.model.use_tg_cgqs = use_tg
    model = MODELS.build(cfg.model)
    load_checkpoint(model, A0_CKPT)
    model.eval()
    return model


def make_batch(bs=2, h=512, w=800):
    torch.manual_seed(7)
    x = torch.randn(bs, 6, h, w)
    samples = []
    for _ in range(bs):
        ds = DetDataSample()
        ds.set_metainfo({
            'img_shape': (h, w),
            'ori_shape': (h, w),
            'batch_input_shape': (h, w),
        })
        samples.append(ds)
    return x, samples


def forward_dict(model, x, samples):
    with torch.no_grad():
        feats = model.extract_feat(x, samples)
        text_dict = {}
        out = model.forward_transformer(feats, text_dict, samples)
    flat = []
    for v in out.values():
        if isinstance(v, torch.Tensor):
            flat.append(v.float() if v.dtype == torch.bool else v)
        elif isinstance(v, (tuple, list)):
            flat.extend([t.float() if t.dtype == torch.bool else t
                         for t in v if isinstance(t, torch.Tensor)])
    return feats, flat


def max_diff(a, b):
    return max((x - y).abs().max().item() for x, y in zip(a, b))


def test_equivalence():
    x, samples = make_batch()
    m_avg = build('avg', False)
    m_v2 = build('cm_sia_v2', False)
    m_v2_tg = build('cm_sia_v2', True)

    f_avg, o_avg = forward_dict(m_avg, x, samples)
    f_v2, o_v2 = forward_dict(m_v2, x, samples)
    f_v2tg, o_v2tg = forward_dict(m_v2_tg, x, samples)

    d_f = max_diff(f_avg, f_v2)
    d_o = max_diff(o_avg, o_v2)
    d_f_tg = max_diff(f_avg, f_v2tg)
    d_o_tg = max_diff(o_avg, o_v2tg)
    print(f'[equiv] avg vs cm_sia_v2          : feat {d_f:.2e}  out {d_o:.2e}')
    print(f'[equiv] avg vs cm_sia_v2+TG-CGQS  : feat {d_f_tg:.2e}  out {d_o_tg:.2e}')
    assert d_f < 1e-5 and d_o < 1e-5, 'cm_sia_v2 must equal avg at step 0'
    assert d_f_tg < 1e-5 and d_o_tg < 1e-5, \
        'cm_sia_v2+TG must equal avg at step 0'


def test_param_budget():
    for name, mode, tg in [('cm_sia_v2', 'cm_sia_v2', False),
                           ('cm_sia_v2+TG', 'cm_sia_v2', True)]:
        m = build(mode, tg)
        n = sum(p.numel() for n_, p in m.named_parameters()
                if n_.startswith('cmm_'))
        print(f'[params] {name}: cmm_* total = {n:,}')
        assert n < 250_000, f'{name} cmm params exceed 0.25M: {n:,}'


if __name__ == '__main__':
    test_equivalence()
    test_param_budget()
    print('ALL V2 UNIT TESTS PASSED')
