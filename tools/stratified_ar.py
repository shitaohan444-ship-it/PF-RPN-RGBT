#!/usr/bin/env python3
"""Stratified (subset) fine-grained AR from prediction pkls.

Usage (3090, repo root, pf_rpn env):
    PYTHONPATH=. python tools/stratified_ar.py \
        --ann data/rgbt/M3FD/annotations/m3fd_val_rgb_oneclass.json \
        --subset-file work_dirs/eval_pkls/subsets/m3fd_val_night.txt \
        --subset-name night \
        --pkl "RunA" work_dirs/eval_pkls/runA_m3fd.pkl \
        --pkl "RunB" work_dirs/eval_pkls/runB_m3fd.pkl ...

Subset file: one COCO image file_name per line (same string as in the ann
json's images[].file_name). AR is computed ONLY on that image subset:
AR@10/30/100/900 (IoU 0.5:0.95) plus AR_s@100 and AR_s@900.
"""
import argparse
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from mmengine.fileio import load


def load_subset_ids(coco_gt, subset_file):
    with open(subset_file) as f:
        names = set(line.strip() for line in f if line.strip())
    id_map = {im['file_name']: im['id'] for im in coco_gt.dataset['images']}
    missing = names - set(id_map.keys())
    if missing:
        print(f'[subset] WARNING {len(missing)} names not in gt json, '
              f'e.g. {sorted(missing)[:3]}')
    ids = [id_map[n] for n in names if n in id_map]
    ids.sort()
    return ids


def pkl_to_dt(pkl_path, subset_ids):
    subset = set(subset_ids)
    preds = load(pkl_path)
    dt = []
    for item in preds:
        img_id = int(item['img_id'])
        if img_id not in subset:
            continue
        pi = item['pred_instances']
        bboxes = np.asarray(pi['bboxes'])
        scores = np.asarray(pi['scores'])
        for box, s in zip(bboxes, scores):
            x1, y1, x2, y2 = box
            dt.append({
                'image_id': img_id,
                'category_id': 1,
                'bbox': [float(x1), float(y1), float(x2 - x1),
                         float(y2 - y1)],
                'score': float(s),
            })
    return dt


def evaluate(coco_gt, dt, subset_ids, max_dets=(10, 30, 100, 900)):
    coco_dt = coco_gt.loadRes(dt)
    ev = COCOeval(coco_gt, coco_dt, 'bbox')
    ev.params.catIds = coco_gt.getCatIds()
    ev.params.imgIds = subset_ids
    ev.params.maxDets = list(max_dets)
    ev.params.areaRng = [[0 ** 2, 1e5 ** 2], [0 ** 2, 32 ** 2],
                         [32 ** 2, 96 ** 2], [96 ** 2, 1e5 ** 2]]
    ev.params.areaRngLbl = ['all', 'small', 'medium', 'large']
    ev.evaluate()
    ev.accumulate()
    rec = ev.eval['recall']  # (T=10, K, A=4, M)
    m = len(max_dets)
    ar = [float(rec[:, 0, 0, i].mean()) for i in range(m)]
    ar_s = [float(rec[:, 0, 1, i].mean()) for i in range(m)]
    return ar, ar_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True)
    ap.add_argument('--subset-file', required=True)
    ap.add_argument('--subset-name', required=True)
    pairs = []
    args, extra = ap.parse_known_args()
    it = iter(extra)
    names, paths = [], []
    for tok in it:
        if tok == '--pkl':
            names.append(next(it))
            paths.append(next(it))
    assert names, 'need at least one --pkl NAME PATH'

    gt = COCO(args.ann)
    subset_ids = load_subset_ids(gt, args.subset_file)
    n_gt = sum(len(gt.getAnnIds(imgIds=i)) for i in subset_ids)
    print(f'[subset] {args.subset_name}: {len(subset_ids)} images, '
          f'{n_gt} gt boxes')

    print()
    print(f'{args.subset_name:<16} | AR@10  AR@30  AR@100 AR@900 | '
          f's@100  s@900')
    for name, p in zip(names, paths):
        dt = pkl_to_dt(p, subset_ids)
        ar, ar_s = evaluate(gt, dt, subset_ids)
        print(f'{name:<16} | ' + ' '.join(f'{x:.4f}' for x in ar)
              + f' | {ar_s[2]:.4f} {ar_s[3]:.4f}')
        print(f'[loaded] {name}: {len(dt)} boxes in subset')
    print('STRATIFIED_AR_DONE')


if __name__ == '__main__':
    main()
