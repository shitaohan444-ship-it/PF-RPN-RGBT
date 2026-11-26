# Abl-1: CM-SIA v2 WITHOUT the 6-dim Pre-GN physical statistics
# (use_phys_stats=False). Everything else identical to Run C.
_base_ = './m3fd_cmsia_v2_6ep.py'

model = dict(fusion_mode='cm_sia_v2', use_tg_cgqs=False,
             use_phys_stats=False)

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        by_epoch=True,
        save_best='coco/bbox_AR@1000',
        rule='greater',
        out_dir='checkpoints/rgbt_m3fd_v2_no_phys_6ep'))

work_dir = 'work_dirs/rgbt/m3fd_v2_no_phys_6ep'
