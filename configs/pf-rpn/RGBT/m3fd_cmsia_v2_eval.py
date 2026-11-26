# Zero-shot avg-fusion evaluation of A0 weights on M3FD val (RGB-T pair input)
_base_ = '../pf-rpn_coco-imagenet.py'

data_root = 'data/rgbt/M3FD/'

model = dict(
    type='RGBTPFRPN',
    fusion_mode='cm_sia_v2',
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

load_from = ('/path/to/pf_rpn_workspace/checkpoints/a0_run/'
             'a0_run/best_coco_bbox_AR@1000_epoch_3.pth')

work_dir = 'work_dirs/rgbt/m3fd_cmsia_v2_eval'
