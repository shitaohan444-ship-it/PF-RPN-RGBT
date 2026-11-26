# Copyright (c) OpenMMLab. All rights reserved.
"""RGB-T paired data loading for PF-RPN RGB-T experiments (CODE_RGBT_DEV).

LoadRGBTPairFromFile reads the RGB image from ``results['img_path']``, derives
the paired TIR path via a configurable mapping, and concatenates both into a
single 6-channel ``results['img']`` (RGB|TIR along the channel axis).

Because the pair lives in ONE 6-channel array, every downstream geometric
transform (RandomFlip / RandomChoiceResize / RandomCrop / FixScaleResize)
applies IDENTICAL random parameters to both modalities by construction —
the strictest possible spatial-alignment guarantee.
"""
import numpy as np
import mmcv
from mmcv.transforms import BaseTransform
from mmengine.fileio import get

from mmdet.registry import TRANSFORMS


@TRANSFORMS.register_module()
class LoadRGBTPairFromFile(BaseTransform):
    """Load an RGB image and its paired TIR image as one 6-channel array.

    Required Keys: img_path
    Modified Keys: img, img_shape, ori_shape, img_path_tir

    Args:
        pair_mapping (Sequence[Tuple[str, str]]): Ordered prefix replacements
            applied to the RGB path to obtain the TIR path. First match wins,
            e.g. ``[('vi/', 'ir/')]`` for M3FD, ``[('visible/',
            'infrared/')]`` for LLVIP.
        pair_key_replace (Tuple[str, str], optional): Simple string replace
            fallback, e.g. ``('Vis', 'Ir')``. Ignored when pair_mapping
            matches. Defaults to None.
        to_float32 (bool): Whether to convert the loaded image to float32.
            Defaults to False.
        backend_args (dict, optional): Arguments passed to
            ``FileClient.infer_client``. Defaults to None (local files).
        imdecode_backend (str): Backend for :func:`mmcv.imfrombytes`.
            Defaults to 'cv2'.
    """

    def __init__(self,
                 pair_mapping=None,
                 pair_key_replace=None,
                 to_float32: bool = False,
                 backend_args: dict = None,
                 imdecode_backend: str = 'cv2'):
        super().__init__()
        self.pair_mapping = pair_mapping
        self.pair_key_replace = pair_key_replace
        self.to_float32 = to_float32
        self.backend_args = backend_args
        self.imdecode_backend = imdecode_backend

    def map_tir_path(self, rgb_path: str) -> str:
        """Derive the TIR path from the RGB path."""
        tir_path = None
        if self.pair_mapping:
            for src, dst in self.pair_mapping:
                if src in rgb_path:
                    tir_path = rgb_path.replace(src, dst)
                    break
        if tir_path is None and self.pair_key_replace is not None:
            src, dst = self.pair_key_replace
            tir_path = rgb_path.replace(src, dst)
        if tir_path is None:
            raise ValueError(
                f'Cannot map RGB path to TIR path: {rgb_path}. Configure '
                'pair_mapping or pair_key_replace.')
        return tir_path

    def transform(self, results: dict) -> dict:
        rgb_path = results['img_path']
        tir_path = self.map_tir_path(rgb_path)

        rgb = mmcv.imfrombytes(
            get(rgb_path, backend_args=self.backend_args),
            flag='color',
            backend=self.imdecode_backend)
        tir = mmcv.imfrombytes(
            get(tir_path, backend_args=self.backend_args),
            flag='unchanged',
            backend=self.imdecode_backend)
        if tir.ndim == 2:
            tir = np.stack([tir] * 3, axis=2)
        elif tir.shape[2] == 1:
            tir = tir.repeat(3, axis=2)
        if tir.shape[:2] != rgb.shape[:2]:
            raise ValueError(
                f'RGB/TIR shape mismatch: {rgb_path} {rgb.shape} vs '
                f'{tir_path} {tir.shape}')

        if self.to_float32:
            rgb = rgb.astype(np.float32)
            tir = tir.astype(np.float32)

        results['img'] = np.concatenate([rgb, tir], axis=2)
        results['img_path_tir'] = tir_path
        results['img_shape'] = rgb.shape[:2]
        results['ori_shape'] = rgb.shape[:2]
        return results

    def __repr__(self) -> str:
        return (f'{self.__class__.__name__}(pair_mapping={self.pair_mapping}, '
                f'pair_key_replace={self.pair_key_replace})')
