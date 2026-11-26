# Run J: FLIR 6-epoch tir_only single-modal baseline (same base as Run H/I;
# differs ONLY in fusion_mode + work_dir/out_dir)
_base_ = './flir_base_6ep.py'

model = dict(fusion_mode='tir_only')

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        by_epoch=True,
        save_best='coco/bbox_AR@1000',
        rule='greater',
        out_dir='checkpoints/rgbt_flir_tir_only_6ep'))

work_dir = 'work_dirs/rgbt/flir_tir_only_6ep'
