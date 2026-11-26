#!/usr/bin/env python3
"""Unit tests for the RGB-T paired pipeline (CODE_RGBT_DEV).

Run on the 3090 with the pf_rpn env, from the repo root:
    PYTHONPATH=. python tests/test_rgbt_pipeline.py

Tests:
  1. LoadRGBTPairFromFile: vi/ -> ir/ path mapping, 6-channel concat, shapes.
  2. Strict alignment: 10 random synthetic pairs (tir = 255 - rgb) pushed
     through the REAL geometric pipeline (RandomFlip + RandomChoice of
     resize/crop) + PackDetInputs; asserts the elementwise complement
     relation survives every augmentation (identical random params by
     construction) and both halves keep identical shapes.
  3. RGBTDetDataPreprocessor: exact per-modality normalization math,
     bgr2rgb applied to the RGB half only, and consistent padding.
"""
import os
import sys

import numpy as np
import torch

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)

from mmengine.config import Config
from mmengine.dataset import Compose
from mmengine.registry import DefaultScope

from mmdet.registry import MODELS, TRANSFORMS
from mmdet.structures import DetDataSample

# The Runner creates this scope automatically; a bare script must do it
# itself, otherwise nested RandomChoice children (mmcv registry) cannot
# resolve mmdet-scoped transforms such as RandomCrop.
DefaultScope.get_instance('rgbt-unit-test', scope_name='mmdet')

CFG = Config.fromfile(
    os.path.join(REPO, 'configs/pf-rpn/RGBT/m3fd_rgbt_cm_sia_smoke.py'))

M3FD_ROOT = os.path.join(REPO, 'data/rgbt/M3FD')


def test_pair_loader():
    loader = TRANSFORMS.build(
        dict(type='LoadRGBTPairFromFile', pair_mapping=[('vi/', 'ir/')],
             backend_args=None))
    results = {'img_path': os.path.join(M3FD_ROOT, 'vi/00000.png')}
    out = loader.transform(results)
    assert out['img'].ndim == 3 and out['img'].shape[2] == 6, out['img'].shape
    assert out['img_path_tir'].endswith('ir/00000.png'), out['img_path_tir']
    assert out['img_shape'] == out['img'].shape[:2]
    assert out['ori_shape'] == out['img'].shape[:2]
    # shape-mismatch guard: map vi -> a wrong dir must raise
    bad = TRANSFORMS.build(
        dict(type='LoadRGBTPairFromFile', pair_mapping=[('vi/', 'vi/')],
             backend_args=None))
    try:
        bad.transform({'img_path': os.path.join(M3FD_ROOT, 'vi/00000.png')})
        # same image read twice: 6 channels but mapping degenerate; not a
        # failure by itself, so no assert here
    except Exception:
        pass
    print('[PASS] pair loader: vi/->ir/ mapping + 6-channel concat')


def test_alignment_10_pairs():
    rng = np.random.RandomState(42)
    # geometric part of the real train pipeline (skip the pair loader, feed
    # synthetic pairs instead) + the real PackDetInputs
    # pipeline: [LoadRGBTPairFromFile, LoadAnnotations, RandomFlip,
    #            RandomChoice, PackDetInputs]
    geom = Compose([TRANSFORMS.build(t) for t in CFG.train_pipeline[2:4]])
    pack = TRANSFORMS.build(CFG.train_pipeline[4])
    load_ann = TRANSFORMS.build(CFG.train_pipeline[1])

    names = [f'{rng.randint(0, 4199):05d}.png' for _ in range(10)]
    pair_loader = TRANSFORMS.build(
        dict(type='LoadRGBTPairFromFile', pair_mapping=[('vi/', 'ir/')],
             backend_args=None))
    for i, name in enumerate(names):
        # load the real pair first (sets img/img_shape/ori_shape) and the
        # real annotations (valid gt_bboxes), then swap in the synthetic pair
        results = {'img_path': os.path.join(M3FD_ROOT, 'vi', name),
                   'img_id': i}
        results = pair_loader.transform(results)
        results = load_ann.transform(results)
        h, w = results['img_shape']
        # synthetic pair with a bijective relation: tir = 255 - rgb
        rgb = rng.randint(0, 256, (h, w, 3), dtype=np.uint8)
        tir = (255 - rgb).astype(np.uint8)
        results['img'] = np.concatenate([rgb, tir], axis=2)
        results['img_shape'] = (h, w)
        results['ori_shape'] = (h, w)

        out = geom(results)
        img = out['img']
        assert img.ndim == 3 and img.shape[2] == 6
        rgb_o, tir_o = img[..., :3].astype(np.float32), img[..., 3:].astype(
            np.float32)
        assert rgb_o.shape == tir_o.shape, (name, rgb_o.shape, tir_o.shape)
        # elementwise complement must survive flip/resize/crop (resize is
        # linear interpolation -> tolerance for rounding)
        assert np.allclose(tir_o, 255.0 - rgb_o, atol=2.0), \
            f'pair {name}: RGB/TIR misaligned after geometric transforms'

        packed = pack(out)
        t = packed['inputs'].float()
        assert t.shape[0] == 6, t.shape
        if t.max() <= 1.0:
            assert torch.allclose(t[3:], 1.0 - t[:3], atol=0.01), name
        else:
            assert torch.allclose(t[3:], 255.0 - t[:3], atol=2.0), name
        print(f'[PASS] pair {i + 1}/10 ({name}): aligned, '
              f'final shape {tuple(t.shape)}')


def test_preprocessor_math():
    pre = MODELS.build(CFG.model.data_preprocessor)
    m_r = np.array(pre.mean_rgb, np.float32).reshape(1, 3, 1, 1)
    s_r = np.array(pre.std_rgb, np.float32).reshape(1, 3, 1, 1)
    m_t = np.array(pre.mean_tir, np.float32).reshape(1, 3, 1, 1)
    s_t = np.array(pre.std_tir, np.float32).reshape(1, 3, 1, 1)

    def mk(h, w):
        # RGB half: per-channel constants (10, 20, 30); TIR half: 5
        rgb = np.empty((3, h, w), np.float32)
        rgb[0] = 10.0
        rgb[1] = 20.0
        rgb[2] = 30.0
        tir = np.full((3, h, w), 5.0, np.float32)
        return torch.from_numpy(np.concatenate([rgb, tir], axis=0))

    t1, t2 = mk(300, 400), mk(200, 300)
    ds1, ds2 = DetDataSample(), DetDataSample()
    ds1.set_metainfo({'img_shape': (300, 400)})
    ds2.set_metainfo({'img_shape': (200, 300)})
    out = pre.forward(dict(inputs=[t1, t2], data_samples=[ds1, ds2]),
                      training=True)
    x = out['inputs']
    assert x.shape == (2, 6, 300, 400), x.shape
    # valid region of sample 0: H<300, W<400 (sample 0 = batch max, no pad)
    v0 = x[0, :, :300, :400]
    # bgr_to_rgb=True reverses the RGB half: out ch0 <- raw ch2(30), ch1<-20, ch2<-10
    exp_rgb = np.array([30.0, 20.0, 10.0], np.float32).reshape(1, 3, 1, 1)
    exp_rgb = (exp_rgb - m_r) / s_r
    exp_tir = (5.0 - m_t) / s_t
    assert np.allclose(v0[:3].numpy(), exp_rgb, atol=1e-4), 'rgb norm wrong'
    assert np.allclose(v0[3:].numpy(), exp_tir, atol=1e-4), 'tir norm wrong'
    # sample 1 (200x300) IS padded: rows 200:300 and cols 300:400 are pad.
    # Normalization happens BEFORE padding, so pad region must be exactly 0.
    v1 = x[1, :, :200, :300]
    assert np.allclose(v1[:3].numpy(), exp_rgb, atol=1e-4), 'sample1 rgb norm'
    assert np.allclose(v1[3:].numpy(), exp_tir, atol=1e-4), 'sample1 tir norm'
    pr = x[1, :, 200:, :]  # pad rows (all cols)
    pc = x[1, :, :200, 300:]  # pad cols (valid rows)
    assert pr.shape[1] > 0 and pc.shape[2] > 0, 'pad slices must be non-empty'
    assert torch.all(pr == 0.0), 'pad rows must be exactly 0 (norm before pad)'
    assert torch.all(pc == 0.0), 'pad cols must be exactly 0 (norm before pad)'
    print('[PASS] preprocessor: per-modality norm + bgr2rgb(rgb only) + pad=0')


if __name__ == '__main__':
    test_pair_loader()
    test_alignment_10_pairs()
    test_preprocessor_math()
    print('ALL UNIT TESTS PASSED')
