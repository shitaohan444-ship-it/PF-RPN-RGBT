# Run B: M3FD 6-epoch cm_sia fusion (fusion_mode + modality dropout + dirs)
_base_ = './m3fd_base_6ep.py'

model = dict(fusion_mode='cm_sia', modality_drop_prob=0.15)

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        by_epoch=True,
        save_best='coco/bbox_AR@1000',
        rule='greater',
        out_dir='checkpoints/rgbt_m3fd_cmsia_6ep'))

work_dir = 'work_dirs/rgbt/m3fd_cmsia_6ep'
