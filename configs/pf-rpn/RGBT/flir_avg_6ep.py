# Run H: FLIR 6-epoch avg fusion (identical to flir_base_6ep except
# fusion_mode + work_dir/out_dir)
_base_ = './flir_base_6ep.py'

model = dict(fusion_mode='avg')

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        by_epoch=True,
        save_best='coco/bbox_AR@1000',
        rule='greater',
        out_dir='checkpoints/rgbt_flir_avg_6ep'))

work_dir = 'work_dirs/rgbt/flir_avg_6ep'
