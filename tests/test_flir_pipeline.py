#!/usr/bin/env python3
"""FLIR train pipeline smoke test (stage 5B).

Run on 3090, repo root:
    PYTHONPATH=. python tests/test_flir_pipeline.py

Checks on the first 10 training samples of flir_base_6ep:
  - inputs shape (6, H, W) uint8 with H, W > 0
  - the RGB and TIR halves are not identical (pair sanity)
  - gt_instances present; total boxes across samples > 0
"""
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)

from mmengine.config import Config
from mmengine.registry import DefaultScope

from mmdet.registry import DATASETS

DefaultScope.get_instance('flir-pipeline-test', scope_name='mmdet')


def main():
    cfg = Config.fromfile(os.path.join(
        REPO, 'configs/pf-rpn/RGBT/flir_base_6ep.py'))
    ds = DATASETS.build(cfg.train_dataloader.dataset)
    total_gt = 0
    for i in range(10):
        item = ds[i]
        img = item['inputs']
        if hasattr(img, 'cpu'):
            img = img.cpu().numpy()  # PackDetInputs to_tensor=True
        assert isinstance(img, np.ndarray), type(img)
        assert img.dtype == np.uint8 and img.ndim == 3, (img.dtype, img.shape)
        c, h, w = img.shape
        assert c == 6 and h > 0 and w > 0, img.shape
        diff = float(np.abs(img[:3].astype(np.int16)
                            - img[3:].astype(np.int16)).mean())
        assert diff > 1.0, f'sample {i}: rgb/tir halves look identical'
        gt = item['data_samples'].gt_instances.bboxes
        total_gt += len(gt)
        print(f'[{i}] img={w}x{h}x6 diff_rgbt={diff:.1f} gt={len(gt)}')
    assert total_gt > 0, 'no gt boxes in first 10 samples'
    print('FLIR_PIPELINE_PASS')


if __name__ == '__main__':
    main()
