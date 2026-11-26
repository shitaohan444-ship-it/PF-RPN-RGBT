"""Custom dataset + transform for official GroundingDINO zero-shot eval.

Used with the STOCK mmdet installation (site-packages), NOT the fork repo:
the PF-RPN fork deleted the language models, so these evals run from this
isolated workdir with NO PYTHONPATH pointing at the fork root.
"""
import numpy as np

from mmcv.transforms import BaseTransform
from mmdet.datasets import CocoDataset
from mmdet.registry import DATASETS, TRANSFORMS


@DATASETS.register_module()
class GDTextCocoDataset(CocoDataset):
    """One-class COCO dataset injecting the fixed prompt 'object.' with its
    char-level token span, so the stock GroundingDINO detector builds the
    text embedding + positive map itself."""

    def parse_data_info(self, raw_data_info):
        info = super().parse_data_info(raw_data_info)
        info['text'] = 'object.'
        info['tokens_positive'] = [[[0, 6]]]  # char span of 'object'
        return info


@TRANSFORMS.register_module()
class EnsureRGB3Ch(BaseTransform):
    """Replicate a 1-channel image to 3 channels (TIR grayscale input)."""

    def transform(self, results):
        img = results['img']
        if img.ndim == 2:
            img = np.repeat(img[:, :, None], 3, axis=2)
        elif img.shape[2] == 1:
            img = np.repeat(img, 3, axis=2)
        results['img'] = img
        return results
