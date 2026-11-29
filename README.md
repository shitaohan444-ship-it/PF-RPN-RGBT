# Prompt-Free All-Weather Universal Region Proposal: Physical Illumination-Aware Convex Gating for RGB-Thermal Fusion

**Shitao Han, Qiaosheng Zhang** — Jiangsu Ocean University

Official code release. This repository implements **CM-SIA v2**, a
lightweight, interpretable and memory-friendly RGB-Thermal extension of
PF-RPN — a prompt-free universal region proposal network.

## Highlights

- **FLIR Aligned test.** Across three seeds, CM-SIA v2 reaches **0.702±0.006 AR@900**, **+3.35 pp** over same-protocol averaging. At fixed epoch 6 (ep6), the margin is **+3.32 pp** (0.694±0.003 vs. 0.661±0.003), positive for all three seeds without test-set checkpoint selection.
- **Zero-shot transfer to LLVIP.** Training on FLIR yields **0.770±0.004 AR@900** at ep6, **+3.14 pp** over averaging with a gain for every seed. Training on M3FD yields **0.779** at seed 42 and comparable three-seed recall to averaging (0.7786±0.0072 vs. 0.7783±0.0034).
- **M3FD proposals.** At seed 42, AR@900 reaches **0.742** (+20.0 pp, +36.9% relative to zero-shot RGB PF-RPN). Small-object AR<sub>s</sub>@100 reaches **0.449** (+3.7 pp over averaging). The three-seed mean gains are **+1.8 pp** on small objects at 100 proposals and **+0.8 pp** in night-scene AR@900.
- **Training and inference cost.** The adapter adds **0.140 M** parameters, with **28.83 M** trainable across the model. Freezing the shared Swin-B trunk reduces peak training memory from **7.74 GB to 4.44 GB (−42.6%)**. Inference uses **1.04 GB at 2.9 FPS** (batch 1, 1024×768, RTX 3090), with **≈3%** additional forward time over averaging.
- **Interpretable gates.** Six Pre-GN illumination statistics steer the level gates, and per-pixel RGB and thermal weights sum to one. Across all three seeds the shallowest gate assigns RGB a mean weight **above 0.5 by day and below 0.5 at night** on M3FD. Under FLIR parallax, its mean RGB weight falls to **0.114–0.141**.

## Architecture

![Architecture Overview](./assets/fig1_architecture.png)

RGB and thermal images share one frozen Swin-B trunk; CM-SIA v2 fuses
the multi-level features with illumination-aware level gates, per-pixel
spatial convex gates, and a cross-modal residual injected into the SIA
MoE router before expert top-k.

## Results at a Glance

Seed 42 AR@100 / AR@900, mean over IoU 0.5:0.95 (6-epoch fine-tuning protocol;
zero-shot means no fine-tuning on the target dataset):

| Scenario | CM-SIA v2 (ours) | avg fusion | A0 zero-shot (RGB) |
|---|---|---|---|
| M3FD val (in-domain) | **0.727 / 0.742** | 0.716 / 0.739 | 0.512 / 0.542 |
| M3FD night subset | **0.699 / 0.718** | 0.682 / 0.713 | 0.395 / 0.436 |
| M3FD → LLVIP test (zero-shot) | **0.760 / 0.779** | 0.750 / 0.777 | 0.604 / 0.645 |
| FLIR test (in-domain) | **0.678 / 0.696** | 0.648 / 0.672 | 0.451 / 0.486 |

**Three-seed AR@900** (mean ± sample standard deviation). Best uses the checkpoint selected for each run. Fixed ep6 evaluates the final checkpoint for every run. Margins in the highlights use the unrounded results.

| Training → evaluation | Protocol | CM-SIA v2 | Average fusion |
|---|---|---:|---:|
| M3FD → M3FD val | Best | 0.740±0.006 | 0.738±0.003 |
| M3FD → LLVIP test | Best | 0.779±0.007 | 0.778±0.003 |
| FLIR → FLIR test | Best | 0.702±0.006 | 0.669±0.005 |
| FLIR → FLIR test | Fixed ep6 | 0.694±0.003 | 0.661±0.003 |
| FLIR → LLVIP test | Fixed ep6 | 0.770±0.004 | 0.738±0.009 |

Grounding DINO outputs at most 300 proposals per image. At matched budgets **AR@100 / AR@300**, CM-SIA v2 and zero-shot thermal Grounding DINO score **0.727 / 0.739** vs. **0.571 / 0.584** on M3FD and **0.678 / 0.694** vs. **0.570 / 0.597** on FLIR (CM-SIA v2 seed 42).

### Qualitative results

![Gate interpretability](./assets/gate_interpretability.png)

*Mean per-level $W_{rgb}$ across scenarios: the gate spontaneously
shifts toward thermal at night (M3FD 0.583 → 0.303, LLVIP) and under
FLIR parallax (L0 = 0.141), while the full model keeps every level
input-dependent — a property the Pre-GN physical statistics preserve.*

![Spatial gate heatmaps](./assets/spatial_gate_heatmaps.png)

*Spatial $W_{tir}$ heatmaps (L0/L2) on representative day, dark-night,
haze, LLVIP-night and FLIR-parallax scenes: warm thermal targets and
dark regions are handled by thermal, well-lit textured regions by
visible.*

![Qualitative proposals](./assets/qualitative_results.png)

*Top-30 proposals of CM-SIA v2 vs. the averaging baseline vs. the
zero-shot RGB model on M3FD night, LLVIP night and FLIR scenes. Green:
matched proposals; red dashed: missed GT; faint: remaining proposals —
ours recovers small and low-light targets both baselines miss.*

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

## Training & Reproducibility

The M3FD split uses official scene frame ranges from `scenario.json`. Run `python tools/prepare_m3fd_oneclass.py --help` for the annotation and metadata inputs. Exact relative filenames are in [splits/m3fd](splits/m3fd) (3,355 train and 845 validation). Use `splits/m3fd/val_day.txt` or `splits/m3fd/val_night.txt` as the subset file for stratified evaluation. The split seed stays at 42 across training runs. Day/night evaluation uses official scenario labels (332 night and 513 day validation images). The optional luminance-threshold tool is a fallback for unlabeled images.

**Training (6 epochs)** uses seeds **42 / 100 / 2024** for the multi-seed comparison,
batch size 2, FP32, AdamW lr 1e-4, 100-iteration warmup, MultiStepLR
×0.1 at epoch 5, frozen Swin-B + neck, `cmm_*` lr_mult 5.0, hot-started
from the A0 baseline reproduced with the official PF-RPN configuration. Configs for every experiment in
the paper live in `configs/pf-rpn/RGBT/` (M3FD baselines, single-modal
runs, FLIR in-domain runs, the component ablations, and all zero-shot
evaluation configs).

**Evaluation**: `tools/test.py` + `tools/ar_fine_analysis.py`
(fine-grained AR@10/30/100/300/900), `tools/stratified_ar.py` (official day/night subset evaluation),
`tools/rgbt_gate_stats.py` (gate statistics), `tools/bench_efficiency.py`
(efficiency table), `tools/gdino/` (official Grounding DINO zero-shot
baseline). See `tests/` for the pipeline / equivalence / ablation-switch
unit tests.

**Multi-seed evaluation.** Evaluate both the best checkpoint and the fixed epoch-6 checkpoint for each training seed. Generate one metric JSON per run with `tools/ar_summary.py` (e.g. `ar_v242_flir_ep6_llvip.json`), then run `python tools/summarize_multiseed.py --results-dir work_dirs/multiseed_results` to aggregate recall and paired differences.

**Weights**: training checkpoints and the complete prediction files
used in the paper tables will be released in this repository upon
acceptance.

## License

Apache License 2.0. See [LICENSE](./LICENSE).

## Citation

```bibtex
@article{han2026pf_rpn_rgbt,
  title={Prompt-Free All-Weather Universal Region Proposal: Physical
         Illumination-Aware Convex Gating for RGB-Thermal Fusion},
  author={Han, Shitao and Zhang, Qiaosheng},
  journal={Under review},
  year={2026}
}
```
