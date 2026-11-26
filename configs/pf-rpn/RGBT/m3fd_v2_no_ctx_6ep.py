# Abl-3: CM-SIA v2 WITHOUT the cross-modal MoE router context injection
# (use_sia_ctx=False). Everything else identical to Run C.
_base_ = './m3fd_cmsia_v2_6ep.py'

model = dict(fusion_mode='cm_sia_v2', use_tg_cgqs=False,
             use_sia_ctx=False)

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        by_epoch=True,
        save_best='coco/bbox_AR@1000',
        rule='greater',
        out_dir='checkpoints/rgbt_m3fd_v2_no_ctx_6ep'))

work_dir = 'work_dirs/rgbt/m3fd_v2_no_ctx_6ep'
