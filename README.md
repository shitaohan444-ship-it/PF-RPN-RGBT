# Prompt-Free All-Weather Universal Region Proposal: Physical Illumination-Aware Convex Gating for RGB-Thermal Fusion

**Shitao Han, Qiaosheng Zhang** — Jiangsu Ocean University

Official code release. This repository implements **CM-SIA v2**, a
lightweight, interpretable and memory-friendly RGB-Thermal extension of
PF-RPN — a prompt-free universal region proposal network.

## Highlights

- **Prompt-free, all-weather universal proposals.** No class prompts,
  no language models, no extra datasets: category-agnostic proposals for
  any downstream detector. On M3FD, AR@900 reaches **0.742** — **+20.0
  pp** over the zero-shot RGB PF-RPN (0.542) — and **0.718** on the
  night subset; zero-shot on the purely nocturnal LLVIP benchmark
  reaches **0.779** AR@900; in-domain on FLIR Aligned reaches **0.696**
  AR@900 (**+2.4 pp** over the same-protocol averaging baseline, 0.672).
- **Extremely lightweight and memory-friendly.** The shared Swin-B
  backbone and neck stay frozen; only **0.140 M** new parameters are
  added, all zero-initialized so that step 0 is *bit-exactly* the
  naive 50/50 averaging. Training peak VRAM drops from **7.74 GB to
  4.44 GB** (**−42.6%**); inference needs **1.04 GB** and runs at
  **2.9 FPS** (batch size 1, 1024×768, RTX 3090), with the adapter
  adding only **≈3%** forward time over the averaging baseline.
- **Physically grounded, strictly convex and interpretable gating.**
  The illumination-aware level gate consumes 6-dim *Pre-GN* physical
  statistics (per-image brightness, contrast and gradient energy of
  both modalities), avoiding the illumination information loss and gate
  saturation that post-GN statistics suffer from. The per-pixel spatial
  gate keeps a **strictly convex** combination
  ($W_{rgb} + W_{tir} = 1$) inside the feature convex hull, boosting
  small-object recall to **AR_s@100 = 0.449** (**+3.7 pp** over the
  averaging baseline). The gate adapts autonomously: mean $W_{rgb}$ of
  the shallowest level drops from **0.583 (day)** to **0.303 (night)**
  on M3FD, settles at **0.141** (std **0.010**) under FLIR parallax,
  and assigns **74.0%** weight to thermal at the mid level on
  LLVIP night scenes.

## Architecture

![Architecture Overview](./assets/fig1_architecture.png)

RGB and thermal images share one frozen Swin-B trunk; CM-SIA v2 fuses
the multi-level features with illumination-aware level gates, per-pixel
spatial convex gates, and a cross-modal residual injected into the SIA
MoE router before expert top-k.

## Results at a Glance

AR@900, mean over IoU 0.5:0.95 (Top-900 proposals, 6-epoch fine-tuning
protocol; zero-shot means no fine-tuning on the target dataset):

| Scenario | CM-SIA v2 (ours) | avg fusion | A0 zero-shot (RGB) |
|---|---|---|---|
| M3FD val (in-domain) | **0.742** | 0.739 | 0.542 |
| M3FD night subset | **0.718** | 0.713 | 0.436 |
| LLVIP test (zero-shot) | **0.779** | 0.777 | 0.645 |
| FLIR val (in-domain) | **0.696** | 0.672 | 0.486 |

The CM-SIA v2 also surpasses the official Grounding DINO Swin-B
zero-shot baseline on every benchmark (M3FD 0.742 vs. 0.509 RGB / 0.584
TIR; LLVIP 0.779 vs. 0.591 RGB / 0.708 TIR; FLIR 0.696 vs. 0.453 RGB /
0.597 TIR).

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

![Failure cases](./assets/failure_cases.png)

*Diagnostic failure-case study (extreme small/far or heavily overlapped
targets), included for a complete view of proposal behaviour.*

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
runs, FLIR in-domain runs, the component ablations, and all zero-shot
evaluation configs).

**Evaluation**: `tools/test.py` + `tools/ar_fine_analysis.py`
(fine-grained AR@10/30/100/300/900), `tools/stratified_ar.py` and
`tools/m3fd_daynight_split.py` (day/night stratification),
`tools/rgbt_gate_stats.py` (gate statistics), `tools/bench_efficiency.py`
(efficiency table), `tools/gdino/` (official Grounding DINO zero-shot
baseline). See `tests/` for the pipeline / equivalence / ablation-switch
unit tests.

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
  journal={TBD},
  year={2026}
}
```
