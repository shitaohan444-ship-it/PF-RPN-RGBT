# A0 zero-shot single-modal evaluation on M3FD val (TIR / infrared)
_base_ = '../pf-rpn_coco-imagenet.py'

data_root = 'data/rgbt/M3FD/'

val_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/m3fd_val_tir_oneclass.json',
        data_prefix=dict(img=''),
        test_mode=True,
        metainfo=dict(classes=('object',)),
        return_classes=True,
        backend_args=None,
        pipeline=[
            dict(type='LoadImageFromFile', backend_args=None),
            dict(type='FixScaleResize', scale=(800, 1333), keep_ratio=True),
            dict(type='LoadAnnotations', with_bbox=True),
            dict(
                type='PackDetInputs',
                meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                           'scale_factor', 'text', 'custom_entities')),
        ]),
)
test_dataloader = val_dataloader

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/m3fd_val_tir_oneclass.json',
    metric='bbox',
    format_only=False,
    proposal_nums=(100, 300, 900),
    backend_args=None)
test_evaluator = val_evaluator

work_dir = 'work_dirs/rgbt/m3fd_zero_shot_tir'
