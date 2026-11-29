#!/usr/bin/env python3
"""merge seed42/100/2024 AR summaries into Mean +/- Std tables.

Reads work_dirs/multiseed_results/ar_*.json and gate_*.txt (produced by
the stage-7 queue via tools/ar_summary.py and tools/rgbt_gate_stats.py)
and writes multiseed_summary.md with:
  - per (model, train-set, dataset, protocol) Mean +/- Std across the
    three seeds for AR@10/30/100/300/900 and s/m/l@100/@900, plus the
    M3FD official day/night stratification;
  - per-seed paired differences (CM-SIA v2 - avg) for the same metrics;
  - gate-weight reproducibility table (L0-L3 mean_w_rgb +/- std) per
    seed/dataset/protocol.

Usage (repository root):
    PYTHONPATH=. python tools/summarize_multiseed.py \
        [--results-dir work_dirs/multiseed_results]
"""
import argparse
import glob
import json
import os
import re
import statistics
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, REPO)

METRICS = ['ar@10', 'ar@30', 'ar@100', 'ar@300', 'ar@900',
           's@100', 's@900', 'm@100', 'm@900', 'l@100', 'l@900']
SEEDS = [42, 100, 2024]
# (dataset, subsets to report)
DSETS = [('m3fd', ['', 'night', 'day']), ('llvip', ['']), ('flir', [''])]

NAME_RE = re.compile(
    r'ar_(\w+?)(42|100|2024)_(m3fd|flir)_(best|ep6)_(\w+?)(?:_(\w+))?\.json')
GATE_RE = re.compile(
    r'gate_(\w+?)(42|100|2024)_(m3fd|flir)_(best|ep6)_(\w+)\.txt')


def parse_ar_name(path):
    m = NAME_RE.match(os.path.basename(path))
    if not m:
        raise ValueError(f'unparsable AR name: {path}')
    model, seed, train, proto, ds, subset = m.groups()
    return model, int(seed), train, proto, ds, subset or ''


def fmt(values):
    m = statistics.mean(values)
    s = statistics.stdev(values) if len(values) > 1 else 0.0
    return f'{m:.4f}+/-{s:.4f}'


def fmt_diff(values):
    m = statistics.mean(values)
    s = statistics.stdev(values) if len(values) > 1 else 0.0
    return f'{m:+.4f}+/-{s:.4f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results-dir', default='work_dirs/multiseed_results')
    args = ap.parse_args()
    rd = args.results_dir

    data = {}  # (model, train, ds, subset, proto) -> {seed: json}
    for p in sorted(glob.glob(f'{rd}/ar_*.json')):
        model, seed, train, proto, ds, subset = parse_ar_name(p)
        data.setdefault((model, train, ds, subset, proto), {})[seed] = \
            json.load(open(p))

    lines = []
    a = lines.append
    a('# Stage 7 multi-seed summary (seed 42 / 100 / 2024)')
    a('')
    a('IoU 0.5:0.95 AR protocol; Mean +/- Std across the three seeds '
      '(missing seeds are skipped). train = the training set of the '
      'model (m3fd or flir); ds = the evaluation set; night/day = M3FD '
      'official scene stratification.')
    a('')

    for proto in ('best', 'ep6'):
        a(f'## Protocol: {proto} weights')
        a('')
        a('| model | train | ds | ' + ' | '.join(METRICS) + ' |')
        a('|---|---|---|' + '---|' * len(METRICS))
        for (model, train, ds, subset, p), seeds in sorted(data.items()):
            if p != proto:
                continue
            seeds = sorted(seeds)
            if len(seeds) < 2:
                continue
            rows = data[(model, train, ds, subset, proto)]
            cells = []
            for m in METRICS:
                vals = [rows[s][m] for s in seeds if m in rows[s]]
                cells.append(fmt(vals) if len(vals) >= 2 else 'n/a')
            name = f'{ds}{"/" + subset if subset else ""}'
            a(f'| {model} | {train} | {name} | ' + ' | '.join(cells) + ' |')
        a('')
        a('### Paired difference (v2 - avg) per seed')
        a('')
        a('| train | ds | seed | ' + ' | '.join(METRICS) + ' |')
        a('|---|---|---|' + '---|' * len(METRICS))
        for (train, ds, subset) in sorted(
                {(k[1], k[2], k[3]) for k in data if k[4] == proto}):
            if subset:
                continue  # diffs on full sets only; subsets below
            for seed in SEEDS:
                kv = data.get(('v2', train, ds, '', proto), {}).get(seed)
                ka = data.get(('avg', train, ds, '', proto), {}).get(seed)
                if not kv or not ka:
                    continue
                diffs = [kv[m] - ka[m] for m in METRICS]
                a(f'| {train} | {ds} | {seed} | ' + ' | '.join(
                    f'{d:+.4f}' for d in diffs) + ' |')
        a('')

    a('## Gate weights (mean_w_rgb +/- std_w_rgb per level)')
    a('')
    a('| model/seed | train | dataset | proto | L0 | L1 | L2 | L3 |')
    a('|---|---|---|---|---|---|---|---|')
    for p in sorted(glob.glob(f'{rd}/gate_*.txt')):
        m = GATE_RE.match(os.path.basename(p))
        if not m:
            continue
        model, seed, train, proto, ds = m.groups()
        w = {}
        for line in open(p, errors='ignore'):
            mm = re.match(r'\s*L(\d)\s*\|\s*([\d.]+)\s*\|\s*([\d.]+)',
                          line)
            if mm:
                w[int(mm.group(1))] = (float(mm.group(2)),
                                       float(mm.group(3)))
        cells = []
        for l in range(4):
            if l in w:
                mw, sw = w[l]
                cells.append(f'{mw:.4f}+/-{sw:.4f}')
            else:
                cells.append('n/a')
        a(f'| {model}{seed} | {train} | {ds} | {proto} | '
          + ' | '.join(cells) + ' |')
    a('')

    out = os.path.join(rd, 'multiseed_summary.md')
    with open(out, 'w') as f:
        f.write('\n'.join(lines))
    print(f'[multiseed] wrote {out}')
    print('MULTISEED_DONE')


if __name__ == '__main__':
    main()
