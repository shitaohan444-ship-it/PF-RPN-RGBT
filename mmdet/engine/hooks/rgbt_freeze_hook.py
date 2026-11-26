# Copyright (c) OpenMMLab. All rights reserved.
"""Hard-freeze hook for the RGB-T refactor (CODE_RGBT_DEV).

Run AFTER SelectiveFinetuneHook (later position in custom_hooks): the
SelectiveFinetuneHook whitelist makes Swin-backbone FFN layers trainable by
design (vit_ffn_pattern); for the shared frozen trunk required by RGB-T
training this hook re-freezes every ``backbone.*`` and ``neck.*`` parameter,
including those FFN layers, while leaving all other whitelist decisions
(encoder/decoder FFN, SIA/CSP, head, cmm_*) untouched.
"""
from mmengine.hooks import Hook
from mmengine.model.wrappers import is_model_wrapper

from mmdet.registry import HOOKS


@HOOKS.register_module()
class RGBTFreezeHook(Hook):
    """Freeze backbone and neck parameters before training.

    Args:
        prefixes (tuple[str]): Parameter-name prefixes to hard-freeze.
            Default ('backbone.', 'neck.').
        log (bool): Print a one-line summary. Default True.
    """

    def __init__(self, prefixes=('backbone.', 'neck.'), log: bool = True):
        self.prefixes = prefixes
        self.log = log

    def before_train(self, runner) -> None:
        model = runner.model.module if is_model_wrapper(runner.model) \
            else runner.model
        n_frozen = 0
        for name, param in model.named_parameters():
            if name.startswith(self.prefixes):
                param.requires_grad = False
                n_frozen += 1
        if self.log:
            print(f'[RGBTFreezeHook] hard-froze {n_frozen} params matching '
                  f'{self.prefixes}')
