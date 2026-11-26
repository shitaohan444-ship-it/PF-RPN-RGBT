#!/usr/bin/env python3
"""M3FD val day/night stratification by RGB gray-mean statistics.

Fallback used when no official per-image scene label is available.
Computes the luminance (0.299R+0.587G+0.114B) mean of every val RGB image,
prints the distribution (percentiles + counts below candidate thresholds)
and, with --commit, writes the low-light/night and day subset file lists.

Usage (3090, repo root, pf_rpn env):
    PYTHONPATH=. python tools/m3fd_daynight_split.py \
        --ann data/rgbt/M3FD/annotations/m3fd_val_rgb_oneclass.json \
        --img-root data/rgbt/M3FD \
        --out-dir work_dirs/eval_pkls/subsets \
        [--threshold 75] [--commit]
"""
import argparse
import json
import os
import sys

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)

from mmengine.fileio import load, dump

from mmcv.image import imread


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ann', required=True)
    ap.add_argument('--img-root', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--threshold', type=float, default=75.0)
    ap.add_argument('--commit', action='store_true')
    args = ap.parse_args()

    ann = load(args.ann)
    names = [im['file_name'] for im in ann['images']]
    means = []
    for n in names:
        img = imread(os.path.join(args.img_root, n), channel_order='rgb')
        img = img.astype(np.float32)
        luma = (0.299 * img[..., 0] + 0.587 * img[..., 1]
                + 0.114 * img[..., 2]).mean()
        means.append(float(luma))
    means = np.array(means)

    print(f'[daynight] {len(names)} val images')
    for q in (5, 10, 20, 25, 30, 40, 50):
        print(f'[daynight] p{q} = {np.percentile(means, q):.1f}')
    for thr in (60, 75, 90):
        n = int((means < thr).sum())
        print(f'[daynight] gray_mean < {thr}: {n} images '
              f'({100 * n / len(means):.1f}%)')

    thr = args.threshold
    night_mask = means < thr
    n_night = int(night_mask.sum())
    print(f'[daynight] CHOSEN threshold {thr}: night={n_night} '
          f'({100 * n_night / len(means):.1f}%), '
          f'day={len(means) - n_night}')

    if args.commit:
        os.makedirs(args.out_dir, exist_ok=True)
        night = [n for n, m in zip(names, night_mask) if m]
        day = [n for n, m in zip(names, night_mask) if not m]
        dump(night, os.path.join(args.out_dir, 'm3fd_val_night.txt'),
             file_format='txt')
        dump(day, os.path.join(args.out_dir, 'm3fd_val_day.txt'),
             file_format='txt')
        dump({'threshold': thr, 'n_night': n_night, 'n_day': len(day),
              'night': night, 'day': day},
             os.path.join(args.out_dir, 'm3fd_val_daynight.json'))
        print(f'[daynight] written: m3fd_val_night.txt / '
              f'm3fd_val_day.txt / m3fd_val_daynight.json')
    print('DAYNIGHT_SPLIT_DONE')


if __name__ == '__main__':
    main()
