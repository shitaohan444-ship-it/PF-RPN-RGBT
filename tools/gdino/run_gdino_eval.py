#!/usr/bin/env python3
"""Official GroundingDINO zero-shot eval runner (stock mmdet, site-packages).

Mirrors the stock mmdet tools/test.py core: build runner from config, load
cfg.load_from, run test, optionally dump the results pkl.

Run from this workdir with the STOCK mmdet python and NO PYTHONPATH to the
fork repo, e.g. (cwd = rgbt_dev root so relative data paths resolve):
    env -u PYTHONPATH /home/user/miniconda3/envs/pf_rpn/bin/python \
        tools/gdino/run_gdino_eval.py tools/gdino/gdino_m3fd_rgb.py \
        --out work_dirs/eval_pkls/gdino_m3fd_rgb.pkl
"""
import argparse

from mmengine.config import Config
from mmengine.runner import Runner


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('config')
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    if 'runner_type' not in cfg:
        runner = Runner.from_cfg(cfg)
    else:
        from mmengine.registry import RUNNERS
        runner = RUNNERS.build(cfg)

    runner.call_hook('before_run')
    runner.load_or_resume()

    if args.out:
        # stock mmdet test.py dumps results through an evaluator metric
        assert args.out.endswith(('.pkl', '.pickle'))
        from mmdet.evaluation import DumpDetResults
        runner.test_evaluator.metrics.append(
            DumpDetResults(out_file_path=args.out))

    runner.test()
    print('GDINO_EVAL_DONE')


if __name__ == '__main__':
    main()
