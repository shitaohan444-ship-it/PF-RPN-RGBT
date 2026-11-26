# Common 6-epoch M3FD RGB-T training base for the avg-vs-cm_sia controlled
# comparison. Derived configs differ ONLY in fusion_mode (+ work_dir /
# checkpoint out_dir). Everything else — seed, bs, FP32, optimizer, LR
# schedule (100-iter linear warmup + MultiStepLR[5] x0.1), augmentations,
# A0 hot-start, freeze strategy — is identical by construction.
_base_ = '../pf-rpn_coco-imagenet.py'

data_root = 'data/rgbt/M3FD/'

model = dict(
    type='RGBTPFRPN',
    fusion_mode='avg',  # derived configs override this (and only this)
    freeze_backbone_neck=True,
    modality_drop_prob=0.15,
    data_preprocessor=dict(
        _delete_=True,
        type='RGBTDetDataPreprocessor',
        mean_rgb=[123.675, 116.28, 103.53],
        std_rgb=[58.395, 57.12, 57.375],
        mean_tir=[82.677, 82.677, 82.677],
        std_tir=[50.939, 50.939, 50.939],
        bgr_to_rgb=True,
        pad_mask=False),
)

train_pipeline = [
    dict(type='LoadRGBTPairFromFile', pair_mapping=[('vi/', 'ir/')],
         backend_args=None),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='RandomFlip', prob=0.5),
    dict(
        type='RandomChoice',
        transforms=[
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333),
                            (576, 1333), (608, 1333), (640, 1333),
                            (672, 1333), (704, 1333), (736, 1333),
                            (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ],
            [
                dict(
                    type='RandomChoiceResize',
                    scales=[(400, 4200), (500, 4200), (600, 4200)],
                    keep_ratio=True),
                dict(
                    type='RandomCrop',
                    crop_type='absolute_range',
                    crop_size=(384, 600),
                    allow_negative_crop=True),
                dict(
                    type='RandomChoiceResize',
                    scales=[(480, 1333), (512, 1333), (544, 1333),
                            (576, 1333), (608, 1333), (640, 1333),
                            (672, 1333), (704, 1333), (736, 1333),
                            (768, 1333), (800, 1333)],
                    keep_ratio=True)
            ]
        ]),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'flip', 'flip_direction', 'text',
                   'custom_entities'))
]

test_pipeline = [
    dict(type='LoadRGBTPairFromFile', pair_mapping=[('vi/', 'ir/')],
         backend_args=None),
    dict(type='FixScaleResize', scale=(800, 1333), keep_ratio=True),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities')),
]

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    pin_memory=True,
    sampler=dict(type='DefaultSampler', shuffle=True),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/m3fd_train_rgb_oneclass.json',
        data_prefix=dict(img=''),
        metainfo=dict(classes=('object',)),
        return_classes=True,
        filter_cfg=dict(filter_empty_gt=False),
        backend_args=None,
        pipeline=train_pipeline,
    ))

val_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='CocoDataset',
        data_root=data_root,
        ann_file='annotations/m3fd_val_rgb_oneclass.json',
        data_prefix=dict(img=''),
        test_mode=True,
        metainfo=dict(classes=('object',)),
        return_classes=True,
        backend_args=None,
        pipeline=test_pipeline,
    ))
test_dataloader = val_dataloader

val_evaluator = dict(
    type='CocoMetric',
    ann_file=data_root + 'annotations/m3fd_val_rgb_oneclass.json',
    metric='bbox',
    format_only=False,
    proposal_nums=(100, 300, 900),
    backend_args=None)
test_evaluator = val_evaluator

optim_wrapper = dict(
    type='OptimWrapper',
    clip_grad=dict(max_norm=0.1, norm_type=2),
    optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.0001),
    paramwise_cfg=dict(
        custom_keys=dict({
            'meta_net': dict(lr_mult=0.1),
            'conf_branches': dict(lr_mult=1.0),
            'router': dict(lr_mult=1.0),
            'learnable_text_embedding': dict(lr_mult=0.1),
            'absolute_pos_embed': dict(decay_mult=0.0),
            'backbone': dict(lr_mult=0.5),
            'backbone.channel_align_layers': dict(lr_mult=10.0),
            'decoder': dict(lr_mult=1.0),
            'cmm': dict(lr_mult=1.0),
        })))

custom_hooks = [
    dict(type='SelectiveFinetuneHook'),
    dict(type='RGBTFreezeHook', prefixes=('backbone.', 'neck.')),
]

# 100-iter linear warmup (stabilizes zero-init fusion at start) +
# MultiStepLR decay x0.1 at epoch 5 (A0-style schedule)
param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False,
         begin=0, end=100),
    dict(type='MultiStepLR', milestones=[5], gamma=0.1,
         by_epoch=True, begin=0, end=6),
]

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        by_epoch=True,
        save_best='coco/bbox_AR@1000',
        rule='greater',
        out_dir='checkpoints/rgbt_m3fd_6ep'),
    logger=dict(type='LoggerHook', interval=50),
)

train_cfg = dict(
    _delete_=True,
    type='EpochBasedTrainLoop',
    max_epochs=6,
    val_interval=1)
randomness = dict(seed=42)

load_from = ('/path/to/pf_rpn_workspace/checkpoints/a0_run/'
             'a0_run/best_coco_bbox_AR@1000_epoch_3.pth')

work_dir = 'work_dirs/rgbt/m3fd_base_6ep'
