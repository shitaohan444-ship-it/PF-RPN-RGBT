# Prompt-Free All-Weather Universal Region Proposal: Physical Illumination-Aware Convex Gating for RGB-Thermal Fusion

**Shitao Han, Qiaosheng Zhang** — Jiangsu Ocean University

Official code release of the paper. This repository ships the RGB-T
extension (**CM-SIA v2**) of PF-RPN — a prompt-free universal region
proposal network for paired visible + infrared images.

## Overview & Architecture

- **Base**: [PF-RPN](https://github.com/tangqh03/PF-RPN) (commit
  `2cc1085`) on mmdetection 3.3.0. Only the four files under `mmdet/`
  are added on top of that codebase; nothing existing is modified.
- **CM-SIA v2** fuses the two modalities after a shared **frozen Swin-B
  trunk** with:
  1. an **illumination-aware level gate** fed by 6-dim *Pre-GN physical
     statistics* (per-image brightness / contrast / gradient energy of
     both modalities), breaking the brightness blindness of post-GN
     statistics;
  2. a lightweight **per-pixel spatial gate** that yields a **strictly
     convex** combination ($W_{rgb} + W_{tir} = 1$) at every feature
     location — suppressing parallax / glare / noise regions locally;
  3. a **cross-modal residual injected into the SIA MoE router before
     expert top-k**, steering pseudo-text expert selection.
- All new parameters are **zero-initialized**: at step 0 the model is
  bit-exactly equivalent to naive 50/50 averaging, so fine-tuning starts
  from the official PF-RPN checkpoint with zero perturbation.
- **Added parameters: 0.140 M**. Training peak VRAM drops from
  **7.74 GB → 4.44 GB** (frozen trunk), inference 1.04 GB, 350 ms/image
  on an RTX 3090 (batch size 1, 1024×768).

![Architecture Overview](./assets/fig1_architecture.png)

## Results at a Glance

AR@900 (mean over IoU 0.5:0.95, Top-900 proposals, 6-epoch fine-tuning
protocol):

| Scenario | CM-SIA v2 (ours) | avg fusion | best single-modal | A0 zero-shot |
|---|---|---|---|---|
| M3FD val (in-domain) | **0.742** | 0.739 | 0.686 (TIR) | 0.684 |
| LLVIP test (zero-shot) | **0.779** | 0.777 | 0.778 (TIR) | 0.746 |
| FLIR val (in-domain) | **0.696** | 0.672 | 0.702 (TIR) | 0.623 (TIR) |

- **Day → night adaptation (M3FD)**: mean $W_{rgb}$ of the shallowest
  level shifts from **0.583 (day) → 0.303 (night)** — the gate
  autonomously leans on thermal at night.
- **Parallax suppression (FLIR)**: the trained L0 gate settles at
  $W_{rgb} = 0.141$ (std 0.010) — dataset-wide suppression of the
  misaligned visible low-level signal.
- **Component ablation**: removing the spatial gate costs −0.011 AR@900
  and −0.026 small-object AR on M3FD; removing the Pre-GN physical
  statistics saturates the L2 gate at $W_{rgb}=1.000$ (std ≈ 0).

### Qualitative results

![Gate interpretability](./assets/gate_interpretability.png)

*Left: mean per-level $W_{rgb}$ across M3FD day/night, LLVIP night and
FLIR (parallax). Right: removing the Pre-GN statistics degenerates the
L2 gate to a constant.*

![Spatial gate heatmaps](./assets/spatial_gate_heatmaps.png)

*Spatial $W_{tir}$ heatmaps (L0/L2) over representative day, dark-night,
haze, LLVIP-night and FLIR-parallax scenes — warm regions are handled by
thermal.*

![Qualitative proposals](./assets/qualitative_results.png)

*Top-30 proposals: CM-SIA v2 vs avg vs RGB-only zero-shot across M3FD
night, LLVIP night and FLIR scenes. Green: matched, red dashed: missed
GT, faint: other proposals.*

![Failure cases](./assets/failure_cases.png)

*Remaining failure modes (extreme small/far targets, heavy overlap).*

## Environment, Data & Usage

**Environment**: Python 3.10 · PyTorch 2.1 (CUDA 11.8) · mmcv 2.1.0 ·
mmengine 0.10.7 · mmdetection 3.3.0 + PF-RPN (commit `2cc1085`) ·
pycocotools · matplotlib (analysis only) · transformers (Grounding DINO
baseline only).

**Installation**: install the PF-RPN codebase, then copy the four files
under `mmdet/` into the same package paths (they only add new modules).

**Data**: place M3FD, LLVIP and FLIR Aligned under `data/rgbt/`
(see `tools/flir_make_train_oneclass.py` for the FLIR one-class COCO
conversion with alignment / resolution / bounds validation). Datasets
are not distributed in this repository.

**Training (6-epoch protocol, identical for every run)**: seed 42,
batch size 2, FP32, AdamW lr 1e-4, 100-iteration warmup, MultiStepLR
×0.1 at epoch 5, frozen Swin-B + neck, `cmm_*` lr_mult 5.0, hot-started
from the official PF-RPN checkpoint. Configs for every experiment in
the paper live in `configs/pf-rpn/RGBT/` (M3FD baselines, single-modal
runs, FLIR in-domain runs, the four component ablations, and all
zero-shot evaluation configs).

**Evaluation**: `tools/test.py` + `tools/ar_fine_analysis.py`
(fine-grained AR@10/30/100/300/900), `tools/stratified_ar.py` and
`tools/m3fd_daynight_split.py` (day/night stratification),
`tools/rgbt_gate_stats.py` (gate statistics), `tools/bench_efficiency.py`
(efficiency table), `tools/gdino/` (official Grounding DINO zero-shot
baseline). See `tests/` for the pipeline / equivalence / ablation-switch
unit tests.

**Weights**: training checkpoints and the prediction files used in the
paper tables will be released in this repository upon acceptance.

## License

Apache License 2.0. See [LICENSE](./LICENSE).

## Citation

```bibtex
@article{han2026pf_rpn_rgbt,
  title={Prompt-Free All-Weather Universal Region Proposal: Physical
         Illumination-Aware Convex Gating for RGB-Thermal Fusion},
  author={Han, Shitao and Zhang, Qiaosheng},
  journal={TBD},
  year={2026}
}
```
