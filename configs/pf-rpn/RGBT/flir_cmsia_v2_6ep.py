# Run I: FLIR 6-epoch CM-SIA v2 (illumination+spatial gates), no TG-CGQS.
# Same protocol as Run H (flir_base_6ep.py): only fusion_mode + cmm lr_mult
# + work_dir/out_dir differ.
_base_ = './flir_base_6ep.py'

model = dict(fusion_mode='cm_sia_v2', use_tg_cgqs=False)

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
            'cmm': dict(lr_mult=5.0),
        })))

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook',
        interval=1,
        by_epoch=True,
        save_best='coco/bbox_AR@1000',
        rule='greater',
        out_dir='checkpoints/rgbt_flir_cmsia_v2_6ep'))

work_dir = 'work_dirs/rgbt/flir_cmsia_v2_6ep'
