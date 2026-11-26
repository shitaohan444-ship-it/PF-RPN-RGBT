#!/usr/bin/env python3
"""Generate the 4 GroundingDINO zero-shot eval configs (server-side).

Usage (stock python, cwd anywhere):
    python make_configs.py \
        --stock-cfg <abs path to site-packages mmdet
                      grounding_dino_swin-b_pretrain_mixeddata.py> \
        --ckpt <abs path to groundingdino_swinb_cogcoor_mmdet-55949c9c.pth> \
        --data-root /path/to/rgbt_pf_rpn_repo/data/rgbt
        [--out-dir .]

Writes gdino_m3fd_rgb.py, gdino_m3fd_tir.py, gdino_llvip_rgb.py,
gdino_llvip_tir.py into out-dir. Also writes the LLVIP tir-side COCO json
(llvip_test_oneclass_tir.json) next to the original ann file.
"""
import argparse
import copy
import json
import os

TEMPLATE = """\
_base_ = ['{stock_cfg}']

custom_imports = dict(
    imports=['gdino_text_dataset'], allow_failed_imports=False)

data_root = '{data_root}'

model = dict(test_cfg=dict(max_per_img=300))

test_pipeline = [
    dict(
        type='LoadImageFromFile',
        backend_args=None,
        imdecode_backend='pillow'),{ensure3ch}
    dict(
        type='FixScaleResize',
        scale=(800, 1333),
        keep_ratio=True,
        backend='pillow'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape',
                   'scale_factor', 'text', 'custom_entities',
                   'tokens_positive')),
]

val_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='GDTextCocoDataset',
        data_root=data_root,
        ann_file='{ann_file}',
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
    ann_file=data_root + '{ann_file}',
    metric='bbox',
    format_only=False,
    proposal_nums=(100, 300, 900),
    backend_args=None)
test_evaluator = val_evaluator

load_from = '{ckpt}'

work_dir = '{work_dir}'
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stock-cfg', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data-root', required=True)
    ap.add_argument('--out-dir', default='.')
    ap.add_argument('--work-dir-prefix', default='work_dirs/gdino')
    args = ap.parse_args()

    specs = [
        ('gdino_m3fd_rgb.py', 'M3FD', 'annotations/m3fd_val_rgb_oneclass.json',
         False, 'm3fd_rgb', 'ir/'),
        ('gdino_m3fd_tir.py', 'M3FD', 'annotations/m3fd_val_tir_oneclass.json',
         True, 'm3fd_tir', 'ir/'),
        ('gdino_llvip_rgb.py', 'LLVIP',
         'annotations/llvip_test_oneclass.json', False, 'llvip_rgb',
         'infrared/'),
        ('gdino_llvip_tir.py', 'LLVIP',
         'annotations/llvip_test_oneclass_tir.json', True, 'llvip_tir',
         'infrared/'),
        ('gdino_flir_rgb.py', 'FLIR_aligned',
         'annotations/flir_val_oneclass.json', False, 'flir_rgb', 'thermal/'),
        ('gdino_flir_tir.py', 'FLIR_aligned',
         'annotations/flir_val_oneclass_tir.json', True, 'flir_tir',
         'thermal/'),
    ]

    for fname, dset, ann_file, tir, tag, tir_dir in specs:
        ensure3ch = '' if not tir else '\n    dict(type=\'EnsureRGB3Ch\'),'
        cfg_text = TEMPLATE.format(
            stock_cfg=args.stock_cfg,
            data_root=args.data_root.rstrip('/') + '/' + dset + '/',
            ann_file=ann_file,
            ensure3ch=ensure3ch,
            ckpt=args.ckpt,
            work_dir=f'{args.work_dir_prefix}/{tag}',
        )
        out_path = os.path.join(args.out_dir, fname)
        with open(out_path, 'w') as f:
            f.write(cfg_text)
        print(f'[make_configs] wrote {out_path}')

    # TIR-side ann jsons: same ids/boxes, file_name prefix swapped
    for fname, dset, ann_file, tir, tag, tir_dir in specs:
        if not tir:
            continue
        src = os.path.join(args.data_root.rstrip('/'), dset, ann_file)
        dst = os.path.join(args.data_root.rstrip('/'), dset,
                           'annotations', os.path.basename(ann_file))
        # reconstruct the non-tir json path: strip the _tir suffix
        base_name = os.path.basename(ann_file).replace('_tir.json', '.json')
        src_rgb = os.path.join(args.data_root.rstrip('/'), dset,
                               'annotations', base_name)
        if os.path.exists(dst):
            print(f'[make_configs] {dst} already exists')
            continue
        with open(src_rgb) as f:
            ann = json.load(f)
        vis_dir, tir_dir2 = ('visible/', tir_dir)
        for im in ann['images']:
            im['file_name'] = im['file_name'].replace(vis_dir, tir_dir2)
        with open(dst, 'w') as f:
            json.dump(ann, f)
        print(f'[make_configs] wrote {dst}')


if __name__ == '__main__':
    main()
