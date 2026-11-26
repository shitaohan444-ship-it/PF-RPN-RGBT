#!/usr/bin/env python3
"""Stage-5C CM-SIA v2 component-ablation switch tests.

Run on 3090, repo root:
    PYTHONPATH=. python tests/test_v2_ablation_switches.py

Checks:
  1. Default (all-True) model: state_dict keys match Run C best ckpt exactly
     (0 missing / 0 unexpected).
  2. Step-0 bit-exact equivalence with avg: the full model and each of the
     3 ablated variants produce EXACTLY the avg-fusion forward outputs
     (unequal elements == 0).
  3. Forward + backward smoke per ablated variant: finite loss, finite and
     non-None grads for the cmm params that exist.
  4. Printed cmm param counts per variant (full vs each ablation).
"""
import os
import sys

import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)

from mmengine.config import Config
from mmengine.registry import DefaultScope
from mmengine.runner import load_checkpoint
from mmengine.structures import InstanceData

from mmdet.registry import MODELS
from mmdet.structures import DetDataSample

DefaultScope.get_instance('v2-ablation-test', scope_name='mmdet')

A0_CKPT = ('/path/to/pf_rpn_workspace/checkpoints/a0_run/'
           'a0_run/best_coco_bbox_AR@1000_epoch_3.pth')
RUN_C_CKPT = ('checkpoints/rgbt_m3fd_cmsia_v2_6ep/m3fd_cmsia_v2_6ep/'
              'best_coco_bbox_AR@1000_epoch_4.pth')

VARIANTS = {
    'full': {},
    'no_phys': {'use_phys_stats': False},
    'no_spatial': {'use_spatial_gate': False},
    'no_ctx': {'use_sia_ctx': False},
}


def build_cfg(overrides):
    cfg = Config.fromfile(os.path.join(
        REPO, 'configs/pf-rpn/RGBT/m3fd_cmsia_v2_6ep.py'))
    cfg.model.update(overrides)
    return cfg


def make_batch(bs=2, h=512, w=800):
    torch.manual_seed(7)
    x = torch.randn(bs, 6, h, w).cuda()
    samples = []
    for _ in range(bs):
        ds = DetDataSample()
        ds.set_metainfo({'img_shape': (h, w), 'ori_shape': (h, w),
                         'batch_input_shape': (h, w)})
        ds.gt_instances = InstanceData(
            bboxes=torch.zeros((0, 4), device='cuda'),
            labels=torch.zeros((0,), dtype=torch.long, device='cuda'))
        samples.append(ds)
    return x, samples


def forward_dict(model, x, samples):
    feats = model.extract_feat(x, samples)
    out = model.forward_transformer(feats, {}, samples)
    flat = []
    for v in out.values():
        if isinstance(v, torch.Tensor):
            flat.append(v)
        elif isinstance(v, (tuple, list)):
            flat.extend([t for t in v if isinstance(t, torch.Tensor)])
    return feats, flat


def neq(a, b):
    if isinstance(a, torch.Tensor):
        return int((a != b).sum())
    return sum(neq(p, q) for p, q in zip(a, b))


def test_key_compat_and_param_counts():
    m_full = MODELS.build(build_cfg({}).model).cuda()
    sd = torch.load(RUN_C_CKPT, map_location='cpu')
    if 'state_dict' in sd:
        sd = sd['state_dict']
    mk = set(m_full.state_dict().keys())
    missing = mk - set(sd.keys())
    unexpected = set(sd.keys()) - mk
    print(f'[keys] missing={len(missing)} unexpected={len(unexpected)}')
    assert not missing and not unexpected, (missing, unexpected)

    counts = {}
    for name, ov in VARIANTS.items():
        m = MODELS.build(build_cfg(ov).model).cuda()
        n = sum(p.numel() for nm, p in m.named_parameters() if 'cmm_' in nm)
        counts[name] = n
        print(f'[params] {name}: cmm_* = {n:,}')
        del m
    for name in ('no_phys', 'no_spatial', 'no_ctx'):
        print(f'[params] delta {name} = '
              f'{counts["full"] - counts[name]:,}')
    return m_full


def test_step0_bit_exact():
    x, samples = make_batch()
    m_avg = MODELS.build(build_cfg({'fusion_mode': 'avg'}).model).cuda()
    load_checkpoint(m_avg, A0_CKPT)
    m_avg.eval()
    with torch.no_grad():
        f_avg, o_avg = forward_dict(m_avg, x, samples)
    del m_avg

    for name, ov in VARIANTS.items():
        m = MODELS.build(build_cfg(ov).model).cuda()
        load_checkpoint(m, A0_CKPT)
        m.eval()
        with torch.no_grad():
            f, o = forward_dict(m, x, samples)
        n = neq(f, f_avg) + neq(o, o_avg)
        print(f'[step0] {name}: unequal elems vs avg = {n}')
        assert n == 0, f'{name} not bit-exact vs avg at step 0'
        del m


def test_backward_smoke():
    x, samples = make_batch()
    for name in ('no_phys', 'no_spatial', 'no_ctx'):
        m = MODELS.build(build_cfg(VARIANTS[name]).model).cuda()
        load_checkpoint(m, A0_CKPT)
        m.train()
        feats = m.extract_feat(x, samples)
        out = m.forward_transformer(feats, {}, samples)
        total = torch.zeros((), device='cuda')
        for v in out.values():
            if isinstance(v, torch.Tensor) and v.dtype.is_floating_point:
                total = total + v.abs().sum()
        total.backward()
        bad = []
        n_grad = 0
        for nm, p in m.named_parameters():
            if 'cmm_' in nm:
                g = p.grad
                if g is None or not torch.isfinite(g).all():
                    bad.append(nm)
                elif g.abs().sum() > 0:
                    n_grad += 1
        print(f'[backward] {name}: total={float(total):.4f} '
              f'bad_cmm_grads={bad} nonzero_grad_params={n_grad}')
        assert not bad, f'{name}: broken cmm grads {bad}'
        assert n_grad > 0, f'{name}: no cmm grad at all'
        del m
    print('V2_ABLATION_TESTS_PASS')


if __name__ == '__main__':
    test_key_compat_and_param_counts()
    test_step0_bit_exact()
    test_backward_smoke()
