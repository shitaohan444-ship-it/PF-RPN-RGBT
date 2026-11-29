#!/usr/bin/env python3
"""single-pkl fine-grained AR -> JSON summary (IoU 0.5:0.95).

Protocol identical to tools/ar_fine_analysis.py (stages 5/6): AR@10/30/
100/300/900 plus s/m/l at maxDets 100 and 900, averaged over the 10 IoU
thresholds. Optional --subset-file restricts evaluation to that image
subset (same semantics as tools/stratified_ar.py).

Usage (repository root):
    PYTHONPATH=. python tools/ar_summary.py \
        --ann data/rgbt/M3FD/annotations/m3fd_val_rgb_oneclass.json \
        --pkl work_dirs/eval_pkls/multiseed/xxx.pkl \
        --out work_dirs/multiseed_results/ar_xxx.json \
        [--subset-file work_dirs/eval_pkls/subsets/m3fd_val_night.txt]
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from mmengine.fileio import load


def pkl_to_dt(pkl_path, subset_ids=None):
    preds = load(pkl_path)
    subset = None if subset_ids is None else set(subset_ids)
    dt = []
    for item in preds:
        img_id = int(item['img_id'])
        if subset is not None and img_id not in subset:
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


def load_subset_ids(coco_gt, subset_file):
    with open(subset_file) as f:
        names = set(line.strip() for line in f if line.strip())
    id_map = {im['file_name']: im['id'] for im in coco_gt.dataset['images']}
    missing = names - set(id_map.keys())
    if missing:
        print(f'[ar_summary] WARNING {len(missing)} subset names not in gt, '
              f'e.g. {sorted(missing)[:3]}')
    ids = sorted(id_map[n] for n in names if n in id_map)
    return ids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True)
    ap.add_argument('--pkl', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--subset-file', default=None)
    args = ap.parse_args()

    gt = COCO(args.ann)
    subset_ids = None
    if args.subset_file:
        subset_ids = load_subset_ids(gt, args.subset_file)
    dt = pkl_to_dt(args.pkl, subset_ids)
    coco_dt = gt.loadRes(dt)
    ev = COCOeval(gt, coco_dt, 'bbox')
    ev.params.catIds = gt.getCatIds()
    ev.params.imgIds = (subset_ids if subset_ids is not None
                        else gt.getImgIds())
    max_dets = [10, 30, 100, 300, 900]
    ev.params.maxDets = max_dets
    ev.params.areaRng = [[0 ** 2, 1e5 ** 2], [0 ** 2, 32 ** 2],
                         [32 ** 2, 96 ** 2], [96 ** 2, 1e5 ** 2]]
    ev.params.areaRngLbl = ['all', 'small', 'medium', 'large']
    ev.evaluate()
    ev.accumulate()
    rec = ev.eval['recall']  # (T=10, K=1, A=4, M=5)
    res = {
        'pkl': args.pkl,
        'ann': args.ann,
        'subset_file': args.subset_file,
        'n_imgs': len(ev.params.imgIds),
        'n_gt': sum(len(gt.getAnnIds(imgIds=[i])) for i in ev.params.imgIds),
        'ar@10': float(rec[:, 0, 0, 0].mean()),
        'ar@30': float(rec[:, 0, 0, 1].mean()),
        'ar@100': float(rec[:, 0, 0, 2].mean()),
        'ar@300': float(rec[:, 0, 0, 3].mean()),
        'ar@900': float(rec[:, 0, 0, 4].mean()),
        's@100': float(rec[:, 0, 1, 2].mean()),
        's@900': float(rec[:, 0, 1, 4].mean()),
        'm@100': float(rec[:, 0, 2, 2].mean()),
        'm@900': float(rec[:, 0, 2, 4].mean()),
        'l@100': float(rec[:, 0, 3, 2].mean()),
        'l@900': float(rec[:, 0, 3, 4].mean()),
    }
    with open(args.out, 'w') as f:
        json.dump(res, f, indent=2)
    print(f"[ar_summary] wrote {args.out} ar@100={res['ar@100']:.4f} "
          f"ar@900={res['ar@900']:.4f}")
    print('AR_SUMMARY_DONE')


if __name__ == '__main__':
    main()
