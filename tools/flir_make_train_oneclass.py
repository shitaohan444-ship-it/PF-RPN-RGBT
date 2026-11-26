#!/usr/bin/env python3
"""FLIR Aligned train-set one-class COCO conversion + validation.

Converts coco_annotations/train.json (all 4 categories merged) into
annotations/flir_train_oneclass.json, matching the stage-4B val convention
(int ids 1-based in source order, file_name 'visible/train/FLIR_xxxxx.jpeg',
category_id=1 'object', bbox/area/iscrowd/ignore kept, segmentation []).

Validations (printed; --write only writes after checks):
  1. visible/train <-> thermal/train 1:1 stem match (4129 pairs)
  2. per-pair resolution equality (PIL header read, no full decode)
  3. all boxes within image bounds

Usage (3090, repo root):
    PYTHONPATH=. python tools/flir_make_train_oneclass.py [--write]
"""
import argparse
import glob
import json
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)

from PIL import Image

BASE = 'data/rgbt/FLIR_aligned'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--write', action='store_true')
    args = ap.parse_args()

    src = json.load(open(os.path.join(BASE, 'coco_annotations/train.json')))
    assert len(src['images']) == 4129, f'unexpected train size: {len(src["images"])}'

    # --- 1. alignment check ---
    vis = set(os.path.splitext(os.path.basename(p))[0]
              for p in glob.glob(os.path.join(BASE, 'visible/train/*.jpeg')))
    tir = set(os.path.splitext(os.path.basename(p))[0]
              for p in glob.glob(os.path.join(BASE, 'thermal/train/*.jpeg')))
    print(f'[flir] visible/train={len(vis)} thermal/train={len(tir)} '
          f'intersect={len(vis & tir)}')
    assert vis == tir, 'visible/thermal train sets differ'

    # --- 2. per-pair resolution check (header only) ---
    names = sorted(vis)
    bad = 0
    for n in names:
        wv, hv = Image.open(os.path.join(BASE, 'visible/train',
                                         n + '.jpeg')).size
        wt, ht = Image.open(os.path.join(BASE, 'thermal/train',
                                         n + '.jpeg')).size
        if (wv, hv) != (wt, ht):
            bad += 1
            if bad <= 3:
                print(f'[flir] RES MISMATCH {n}: vis={wv}x{hv} tir={wt}x{ht}')
    print(f'[flir] per-pair resolution mismatch: {bad}/{len(names)}')
    assert bad == 0, f'{bad} pairs with mismatched resolution'

    # --- build oneclass json ---
    id_map = {}
    images = []
    for i, im in enumerate(src['images']):
        stem = os.path.splitext(im['file_name'])[0]
        assert stem in vis, f'train json stem not on disk: {stem}'
        new_id = i + 1
        id_map[im['id']] = new_id
        images.append({
            'id': new_id,
            'file_name': f'visible/train/{stem}.jpeg',
            'width': im['width'],
            'height': im['height'],
        })

    info = {im['id']: im for im in src['images']}
    anns = []
    n_clipped = 0
    for j, a in enumerate(src['annotations']):
        im = info[a['image_id']]
        x, y, w, h = a['bbox']
        if x < 0 or y < 0 or x + w > im['width'] or y + h > im['height']:
            # official annotation, 1px over the edge: clip to image bounds
            x2 = min(x + w, im['width'])
            y2 = min(y + h, im['height'])
            x, y = max(x, 0), max(y, 0)
            w, h = x2 - x, y2 - y
            n_clipped += 1
            print(f'[flir] CLIPPED box {a["id"]}: {a["bbox"]} -> '
                  f'[{x}, {y}, {w}, {h}] in {im["width"]}x{im["height"]}')
        anns.append({
            'id': j + 1,
            'image_id': id_map[a['image_id']],
            'category_id': 1,
            'bbox': [x, y, w, h],
            'area': float(w * h),
            'iscrowd': a.get('iscrowd', 0),
            'ignore': a.get('ignore', 0),
            'segmentation': [],
        })
    print(f'[flir] images={len(images)} anns={len(anns)} '
          f'clipped-out-of-bounds={n_clipped}')
    assert n_clipped <= 1, f'unexpected clip count {n_clipped}'

    out = {
        'images': images,
        'annotations': anns,
        'categories': [{'id': 1, 'name': 'object', 'supercategory': ''}],
    }
    if args.write:
        os.makedirs(os.path.join(BASE, 'annotations'), exist_ok=True)
        with open(os.path.join(BASE,
                               'annotations/flir_train_oneclass.json'),
                  'w') as f:
            json.dump(out, f)
        print('[flir] wrote annotations/flir_train_oneclass.json')
    print('FLIR_TRAIN_CONVERT_OK')


if __name__ == '__main__':
    main()
