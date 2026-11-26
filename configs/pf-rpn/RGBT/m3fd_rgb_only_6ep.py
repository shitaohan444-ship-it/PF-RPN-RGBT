# Run E: M3FD 6-epoch rgb_only single-modal baseline (same base as
# Run A/B/C/D/G; differs ONLY in fusion_mode + work_dir/out_dir)
_base_ = './m3fd_base_6ep.py'

model = dict(fusion_mode='rgb_only')

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        by_epoch=True,
        save_best='coco/bbox_AR@1000',
        rule='greater',
        out_dir='checkpoints/rgbt_m3fd_rgb_only_6ep'))

work_dir = 'work_dirs/rgbt/m3fd_rgb_only_6ep'
