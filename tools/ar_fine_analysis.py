#!/usr/bin/env python3
"""Fine-grained AR analysis from test.py prediction pkls.

Usage (3090, repo root):
    PYTHONPATH=. python tools/ar_fine_analysis.py \
        --ann data/rgbt/M3FD/annotations/m3fd_val_rgb_oneclass.json \
        --name "Run A avg" work_dirs/eval_pkls/runA_m3fd.pkl \
        --name "Run B v1" work_dirs/eval_pkls/runB_m3fd.pkl \
        --name "Run C v2" work_dirs/eval_pkls/runC_m3fd.pkl \
        [--name "CSP sim" work_dirs/eval_pkls/csp_dual_sim_m3fd.pkl ...]

Computes AR@10/30/100/300/900 (iou=0.5) plus AR_s/m/l at maxDets 100 and 900.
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


def pkl_to_dt(pkl_path):
    preds = load(pkl_path)
    dt = []
    for item in preds:
        img_id = item['img_id']
        pi = item['pred_instances']
        bboxes = np.asarray(pi['bboxes'])
        scores = np.asarray(pi['scores'])
        for box, s in zip(bboxes, scores):
            x1, y1, x2, y2 = box
            dt.append({
                'image_id': int(img_id),
                'category_id': 1,
                'bbox': [float(x1), float(y1), float(x2 - x1), float(y2 - y1)],
                'score': float(s),
            })
    return dt


def evaluate(coco_gt, dt, max_dets):
    coco_dt = coco_gt.loadRes(dt)
    ev = COCOeval(coco_gt, coco_dt, 'bbox')
    ev.params.catIds = coco_gt.getCatIds()
    ev.params.imgIds = coco_gt.getImgIds()
    # project protocol: IoU 0.5:0.95 (10 thresholds), AR averaged over IoUs
    ev.params.maxDets = list(max_dets)
    ev.params.areaRng = [[0 ** 2, 1e5 ** 2], [0 ** 2, 32 ** 2],
                         [32 ** 2, 96 ** 2], [96 ** 2, 1e5 ** 2]]
    ev.params.areaRngLbl = ['all', 'small', 'medium', 'large']
    ev.evaluate()
    ev.accumulate()
    # recall: (T=10, K=1, A=4, M=len(max_dets)); AR = mean over T
    rec = ev.eval['recall']
    m = len(max_dets)
    ar = [float(rec[:, 0, 0, i].mean()) for i in range(m)]
    ar_s = [float(rec[:, 0, 1, i].mean()) for i in range(m)]
    ar_m = [float(rec[:, 0, 2, i].mean()) for i in range(m)]
    ar_l = [float(rec[:, 0, 3, i].mean()) for i in range(m)]
    return ar, ar_s, ar_m, ar_l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True)
    pairs = []
    args, extra = ap.parse_known_args()
    it = iter(extra)
    names, paths = [], []
    for tok in it:
        if tok == '--name':
            names.append(next(it))
        else:
            paths.append(tok)
    assert len(names) == len(paths), '--name/path mismatch'

    gt = COCO(args.ann)
    rows = {}
    for name, p in zip(names, paths):
        dt = pkl_to_dt(p)
        ar, ar_s, ar_m, ar_l = evaluate(gt, dt, [10, 30, 100, 300, 900])
        rows[name] = (ar, ar_s, ar_m, ar_l)
        print(f'[loaded] {name}: {len(dt)} boxes')

    print()
    print('model            | AR@10  AR@30  AR@100 AR@300 AR@900 | '
          's@100  m@100  l@100 | s@900  m@900  l@900')
    for name, (ar, ar_s, ar_m, ar_l) in rows.items():
        print(f'{name:<16} | ' + ' '.join(f'{x:.4f}' for x in ar)
              + f' | {ar_s[2]:.4f} {ar_m[2]:.4f} {ar_l[2]:.4f}'
              + f' | {ar_s[4]:.4f} {ar_m[4]:.4f} {ar_l[4]:.4f}')
    print('AR_ANALYSIS_DONE')


if __name__ == '__main__':
    main()
