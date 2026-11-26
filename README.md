# RGB-T PF-RPN: Prompt-Free Region Proposal Network for RGB-Thermal Object Detection

Official code release of the paper **RGB-T PF-RPN (CM-SIA v2)** — a
prompt-free universal region proposal network extended to paired
RGB-Thermal inputs with Cross-Modal Sparse Interaction (CM-SIA v2).

## Overview

- **Base codebase**: [PF-RPN](https://github.com/tangqh03/PF-RPN)
  (commit `2cc1085`) built on mmdetection 3.3.0. This repository ships the
  RGB-T extension only; install the base codebase first and drop the files
  under `mmdet/` into the corresponding package paths.
- **Extension**: `RGBTPFRPN` — a shared frozen Swin-B trunk processes both
  modalities; CM-SIA v2 fuses them with illumination-aware level gates
  (fed by 6-dim physical statistics), per-pixel spatial convex gates, and a
  cross-modal residual injected into the SIA MoE router before expert
  top-k selection. All new parameters are zero-initialized (bit-exact
  equivalence with naive averaging at step 0).
- **Headline results** (AR@900, IoU 0.5:0.95, 6-epoch fine-tuning
  protocol): M3FD val **0.742** (vs avg 0.739, best single-modal 0.686);
  LLVIP test zero-shot **0.779**; FLIR Aligned val in-domain **0.696**
  (vs avg 0.672) with the L0 gate suppressing parallax RGB to W_rgb=0.14.

## Repository layout

- `mmdet/` — drop-in files for the PF-RPN (2cc1085) codebase:
  `models/detectors/rgbt_pf_rpn.py`,
  `models/data_preprocessors/data_preprocessor_rgbt.py`,
  `datasets/transforms/loading_rgbt.py`, `engine/hooks/rgbt_freeze_hook.py`
- `configs/pf-rpn/RGBT/` — training/evaluation configs for every
  experiment in the paper: M3FD 6ep baselines (avg / CM-SIA v1 / CM-SIA
  v2), single-modal baselines, FLIR Aligned in-domain runs, the four
  component ablations, and all zero-shot evaluation configs.
- `tools/` — fine-grained AR analysis (`ar_fine_analysis.py`), day/night
  stratification (`m3fd_daynight_split.py`, `stratified_ar.py`), gate
  statistics (`rgbt_gate_stats.py`), FLIR train-set conversion
  (`flir_make_train_oneclass.py`), efficiency benchmark
  (`bench_efficiency.py`), and the Grounding DINO zero-shot baseline
  (`gdino/`).
- `tests/` — pipeline alignment and ablation-switch unit tests.
- `assets/` — architecture figure.

## Requirements

- Python 3.10, PyTorch 2.1 (CUDA 11.8), mmcv 2.1.0, mmengine 0.10.7
- mmdetection 3.3.0 + the official PF-RPN codebase (commit `2cc1085`)
- `pycocotools`, `matplotlib` (analysis only), `transformers` (Grounding
  DINO baseline only)

## Installation

1. Install the PF-RPN codebase (mmdetection 3.3.0 with the PF-RPN
   detector/head, commit `2cc1085`).
2. Copy the four files under `mmdet/` into the same package paths of that
   installation (they only ADD new modules; nothing existing is modified).
3. `pip install pycocotools matplotlib`

## Data preparation

Place the datasets under `data/rgbt/`:

- **M3FD**: `vi/` + `ir/` (4200 paired images)
- **LLVIP**: `visible/` + `infrared/` (official test split, 3463 pairs)
- **FLIR Aligned**: `visible/{train,test}` + `thermal/{train,test}`
  (4129 train / 1013 val pairs)

Build one-class COCO annotations (`category_id=1`, name `object`):

- M3FD / LLVIP: use your preferred converter (single-class COCO).
- FLIR train: `python tools/flir_make_train_oneclass.py --write` — reads
  the official `coco_annotations/train.json`, validates 1:1 pair
  alignment, per-pair resolution equality and box bounds, and writes
  `annotations/flir_train_oneclass.json`.

## Training (6-epoch protocol)

All runs share one protocol: seed 42, batch size 2, FP32, 6 epochs,
AdamW lr 1e-4, 100-iteration linear warmup, MultiStepLR decay x0.1 at
epoch 5, frozen Swin-B + neck, `cmm_*` lr_mult 5.0 (v2/v1), A0 hot-start
(set `load_from` in the config to your PF-RPN checkpoint).

- M3FD: `m3fd_avg_6ep.py`, `m3fd_cmsia_6ep.py`, `m3fd_cmsia_v2_6ep.py`
- Single-modal: `m3fd_rgb_only_6ep.py`, `m3fd_tir_only_6ep.py`
- FLIR: `flir_avg_6ep.py`, `flir_cmsia_v2_6ep.py`, `flir_tir_only_6ep.py`
- Ablations: `m3fd_v2_no_phys_6ep.py` / `..._no_spatial_6ep.py` /
  `..._no_ctx_6ep.py` / `..._no_moddrop_6ep.py`

## Evaluation

```bash
python tools/test.py <config> <checkpoint> --out results.pkl
python tools/ar_fine_analysis.py --ann <val.json> --name MODEL results.pkl
```

- Day/night stratification: `tools/m3fd_daynight_split.py` then
  `tools/stratified_ar.py`
- Gate statistics: `tools/rgbt_gate_stats.py --config ... --checkpoint ...
  --dataset {m3fd_val,llvip_test,flir_val} [--subset-file night.txt]`
- Efficiency: `tools/bench_efficiency.py`

## Grounding DINO zero-shot baseline

Uses the stock mmdet 3.3.0 package (isolated install, no PF-RPN fork):

```bash
pip install mmdet==3.3.0 transformers
python tools/gdino/make_configs.py \
    --stock-cfg <mmdet>/configs/grounding_dino/grounding_dino_swin-b_pretrain_mixeddata.py \
    --ckpt /path/to/groundingdino_swinb_cogcoor_mmdet-55949c9c.pth \
    --data-root /path/to/dataset
python tools/gdino/run_gdino_eval.py tools/gdino/gdino_m3fd_rgb.py \
    --out gdino_m3fd_rgb.pkl
```

## License

Apache License 2.0 (same as mmdetection). See `LICENSE`.

## Citation

```bibtex
@article{rgb_t_pf_rpn,
  title={TODO},
  author={TODO},
  journal={TODO},
  year={2026}
}
```
