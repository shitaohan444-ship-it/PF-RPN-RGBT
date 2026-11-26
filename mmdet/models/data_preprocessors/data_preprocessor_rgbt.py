# Copyright (c) OpenMMLab. All rights reserved.
"""RGB-T data preprocessor for PF-RPN RGB-T experiments (CODE_RGBT_DEV).

Each sample's ``img`` is a 6-channel array (RGB | TIR concatenated on the
channel axis, produced by ``LoadRGBTPairFromFile``); ``PackDetInputs`` turns
it into a (6, H, W) float32 tensor.

Semantics mirror the original DetDataPreprocessor EXACTLY:
normalization is applied per sample FIRST, padding (pad_value=0) happens
AFTER, so the padded region is exactly 0 — identical to the A0 single-modality
behavior (mmengine ImgDataPreprocessor pads post-normalization).
"""
from typing import List, Optional, Sequence

import torch
import torch.nn.functional as F
from mmengine.model.utils import stack_batch
from mmengine.utils import is_seq_of

from mmdet.models.data_preprocessors import DetDataPreprocessor
from mmdet.models.utils.misc import samplelist_boxtype2tensor
from mmdet.registry import MODELS


@MODELS.register_module()
class RGBTDetDataPreprocessor(DetDataPreprocessor):
    """Det data preprocessor for paired RGB-TIR input.

    Args:
        mean_rgb (Sequence[float]): 3 mean values for the RGB half.
        std_rgb (Sequence[float]): 3 std values for the RGB half.
        mean_tir (Sequence[float]): 3 mean values for the TIR half.
        std_tir (Sequence[float]): 3 std values for the TIR half.
        bgr_to_rgb (bool): Reverse the channel order of the RGB half only
            (default True, matching the original PF-RPN config).
        Other keyword arguments are passed to ``DetDataPreprocessor``
        unchanged (pad_size_divisor, pad_value, pad_mask, batch_augments...).
    """

    def __init__(self,
                 mean_rgb: Sequence[float],
                 std_rgb: Sequence[float],
                 mean_tir: Sequence[float],
                 std_tir: Sequence[float],
                 bgr_to_rgb: bool = True,
                 **kwargs):
        super().__init__(
            mean=None, std=None, bgr_to_rgb=False, rgb_to_bgr=False, **kwargs)
        self.mean_rgb = mean_rgb
        self.std_rgb = std_rgb
        self.mean_tir = mean_tir
        self.std_tir = std_tir
        self.bgr_to_rgb = bgr_to_rgb

    def _normalize_sample(self, x: torch.Tensor) -> torch.Tensor:
        """Per-modality normalization of one (6, H, W) tensor."""
        assert x.dim() == 3 and x.shape[0] == 6, x.shape
        rgb = x[:3].float()
        tir = x[3:].float()
        if self.bgr_to_rgb:
            rgb = rgb[[2, 1, 0]]
        mean_rgb = rgb.new_tensor(self.mean_rgb).view(3, 1, 1)
        std_rgb = rgb.new_tensor(self.std_rgb).view(3, 1, 1)
        mean_tir = tir.new_tensor(self.mean_tir).view(3, 1, 1)
        std_tir = tir.new_tensor(self.std_tir).view(3, 1, 1)
        rgb = (rgb - mean_rgb) / std_rgb
        tir = (tir - mean_tir) / std_tir
        return torch.cat([rgb, tir], dim=0).contiguous()

    def forward(self, data: dict, training: bool = False) -> dict:
        batch_pad_shape = self._get_pad_shape(data)
        data = self.cast_data(data)  # device transfer only
        _batch_inputs = data['inputs']

        # normalize first, pad after (pad region = exactly 0, as in A0)
        if is_seq_of(_batch_inputs, torch.Tensor):
            batch_inputs = [
                self._normalize_sample(x) for x in _batch_inputs
            ]
            batch_inputs = stack_batch(batch_inputs, self.pad_size_divisor,
                                       self.pad_value)
        elif isinstance(_batch_inputs, torch.Tensor):
            assert _batch_inputs.dim() == 4 and _batch_inputs.shape[1] == 6, (
                'The input of `RGBTDetDataPreprocessor` should be a NCHW '
                f'tensor with 6 channels or a list of tensor, but got a '
                f'tensor with shape: {_batch_inputs.shape}')
            batch_inputs = torch.stack(
                [self._normalize_sample(t) for t in _batch_inputs], dim=0)
            h, w = batch_inputs.shape[2:]
            target_h = (h + self.pad_size_divisor - 1) // \
                self.pad_size_divisor * self.pad_size_divisor
            target_w = (w + self.pad_size_divisor - 1) // \
                self.pad_size_divisor * self.pad_size_divisor
            pad_h = target_h - h
            pad_w = target_w - w
            batch_inputs = F.pad(batch_inputs, (0, pad_w, 0, pad_h),
                                 'constant', self.pad_value)
        else:
            raise TypeError(
                'Output of `cast_data` should be a dict of list/tuple with '
                'inputs and data_samples, but got '
                f'{type(_batch_inputs)}: {_batch_inputs}')

        inputs, data_samples = batch_inputs, data['data_samples']

        if data_samples is not None:
            # NOTE the batched image size information may be useful, e.g.
            # in DETR, this is needed for the construction of masks, which
            # is then used for the transformer_head.
            batch_input_shape = tuple(inputs[0].size()[-2:])
            for data_sample, pad_shape in zip(data_samples, batch_pad_shape):
                data_sample.set_metainfo({
                    'batch_input_shape': batch_input_shape,
                    'pad_shape': pad_shape
                })

            if self.boxtype2tensor:
                samplelist_boxtype2tensor(data_samples)

            if self.pad_mask and training:
                self.pad_gt_masks(data_samples)

            if self.pad_seg and training:
                self.pad_gt_sem_seg(data_samples)

        if training and self.batch_augments is not None:
            for batch_aug in self.batch_augments:
                inputs, data_samples = batch_aug(inputs, data_samples)

        return {'inputs': inputs, 'data_samples': data_samples}
