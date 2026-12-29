# Repeated-seed full-validation results

**Run:** [GitHub Actions research-validation #52563366126](https://github.com/sharanyasharma8/Surface-Intelligence/actions/runs/52563366126)  
**Result artifact:** [surface-intelligence-repeated-seed-research](https://github.com/sharanyasharma8/Surface-Intelligence/actions/runs/52563366126)  
**Date:** December 29, 2026

## Study design

The repeated-seed workflow completed three training seeds (21, 42 and 84). Each seed trained all six architecture/augmentation combinations and each of those 18 checkpoints was evaluated on the complete 2,000-image labelled ADE20K validation partition.

| Setting | Value |
|---|---:|
| Training images per run | 64 |
| Internal model-selection images | 24 |
| Held-out evaluation images per checkpoint | 2,000 |
| Training epochs | 2 |
| Input resolution | 96 × 96 |
| Batch size | 4 |
| Pretrained encoders | No |
| Seeds | 21, 42, 84 |
| Device | CPU, 2 PyTorch threads |
| Total checkpoint evaluations | 18 |
| Per-image bootstrap iterations | 10,000 |

The 24-image model-selection subset was drawn from the training partition. The full official ADE20K validation partition was kept held out for evaluation. The fixed 32-image pilot subset was also evaluated across seeds for paired diagnostics. Checkpoints were selected only by internal validation foreground macro IoU.

## Full held-out results

Values are means across the three training seeds. Standard deviations are across seeds. IoU and Dice are computed from the full 2,000-image evaluation confusion matrix for each run.

| Architecture | Augmentation | Foreground mIoU | Foreground Dice | Wall IoU | Floor IoU | Mean CPU latency | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|
| U-Net / ResNet34 | Baseline | 0.2316 ± 0.0194 | 0.3754 | 0.2522 ± 0.0197 | 0.2110 ± 0.0192 | 18.74 ± 0.21 ms | 53.36 img/s |
| U-Net / ResNet34 | Photometric | 0.2164 ± 0.0449 | 0.3526 | 0.2524 ± 0.0323 | 0.1804 ± 0.0577 | 18.76 ± 0.62 ms | 53.34 img/s |
| U-Net / ResNet34 | Robust | **0.2347 ± 0.0162** | **0.3792** | **0.2598 ± 0.0273** | 0.2096 ± 0.0087 | 19.02 ± 0.37 ms | 52.59 img/s |
| DeepLabV3+ / ResNet50 | Baseline | 0.1424 ± 0.0711 | 0.2407 | 0.1422 ± 0.1235 | 0.1426 ± 0.0525 | 25.82 ± 0.32 ms | 38.74 img/s |
| DeepLabV3+ / ResNet50 | Photometric | 0.1470 ± 0.0405 | 0.2471 | 0.1435 ± 0.1312 | 0.1505 ± 0.0501 | 25.65 ± 0.37 ms | 38.99 img/s |
| DeepLabV3+ / ResNet50 | Robust | 0.1084 ± 0.1014 | 0.1852 | 0.1018 ± 0.1072 | 0.1150 ± 0.0967 | 26.28 ± 1.61 ms | 38.16 img/s |

Across this run, U-Net had the strongest average foreground mIoU and lower CPU forward latency. Its robust and baseline settings were close. DeepLabV3+ showed much higher between-seed variability, including one seed with near-zero wall performance in several configurations.

### Per-class precision and recall

| Architecture | Augmentation | Wall precision | Wall recall | Floor precision | Floor recall |
|---|---|---:|---:|---:|---:|
| U-Net | Baseline | 0.3518 | 0.4883 | 0.2498 | 0.5798 |
| U-Net | Photometric | 0.3609 | 0.4701 | 0.2145 | 0.5967 |
| U-Net | Robust | 0.3692 | 0.4827 | 0.2339 | 0.6716 |
| DeepLabV3+ | Baseline | 0.1793 | 0.3969 | 0.2780 | 0.3495 |
| DeepLabV3+ | Photometric | 0.2579 | 0.2396 | 0.2810 | 0.3292 |
| DeepLabV3+ | Robust | 0.2292 | 0.2815 | 0.2777 | 0.3044 |

## Paired per-image analysis

The hierarchical bootstrap resamples the three training seeds and the same held-out images (10,000 iterations). The intervals below are for differences in mean per-image foreground IoU, not differences between the pooled confusion-matrix mIoU values in the preceding table.

| Contrast | Mean difference | 95% bootstrap interval |
|---|---:|---:|
| U-Net: photometric − baseline | −0.0091 | [−0.0162, +0.0015] |
| U-Net: robust − baseline | +0.0053 | [−0.0006, +0.0146] |
| DeepLabV3+: photometric − baseline | −0.0103 | [−0.0615, +0.0425] |
| DeepLabV3+: robust − baseline | −0.0237 | [−0.0401, +0.0056] |
| U-Net − DeepLabV3+: baseline | +0.0474 | [−0.0218, +0.0888] |
| U-Net − DeepLabV3+: photometric | +0.0486 | [+0.0254, +0.0881] |
| U-Net − DeepLabV3+: robust | +0.0763 | [−0.0269, +0.1412] |

The intervals for the augmentation changes include zero. Of the three architecture-matched comparisons, the U-Net vs DeepLabV3+ difference under photometric augmentation is the only interval that excludes zero. The other two intervals are wide and include zero. The data therefore support a cautious U-Net preference for this reduced training budget, but they do not establish that every U-Net/augmentation contrast is statistically distinct.

## Validation checkpoint selection

| Seed | Selected model | Augmentation | Validation foreground mIoU |
|---:|---|---|---:|
| 21 | U-Net / ResNet34 | Photometric | 0.2120 |
| 42 | U-Net / ResNet34 | Robust | 0.1920 |
| 84 | U-Net / ResNet34 | Baseline | 0.2515 |

All three seeds selected U-Net, but selected different augmentation policies. This is why selection is reported per seed and is not inferred from the held-out ranking.

## Condition-tagged failure analysis

Condition summaries use a manually reviewed, fixed 32-image sample embedded in the 2,000-image validation partition. Tags are non-exclusive. The following values are the three-seed mean per-image foreground mIoU for U-Net with robust augmentation.

| Condition | Tagged images | Mean foreground mIoU ± SD across seeds |
|---|---:|---:|
| Indoor scene | 14 | 0.3296 ± 0.0289 |
| Outdoor scene | 13 | 0.0076 ± 0.0014 |
| Furniture occlusion | 8 | 0.3271 ± 0.0435 |
| High perspective | 8 | 0.2504 ± 0.0170 |
| Clutter | 7 | 0.1292 ± 0.0051 |
| Low light | 3 | 0.3401 ± 0.0384 |
| Reflective floor | 3 | 0.3914 ± 0.0205 |
| Strong shadow | 2 | 0.0000 ± 0.0000 |

These are small, hand-tagged groups, not stable population estimates. The very low outdoor score also needs care: some outdoor images may not contain a wall or floor target at all, and the metric implementation assigns zero when a class has no union. It should not be interpreted as a clean measure of outdoor boundary quality without checking class support per image. The per-run condition JSON and failure panels are in the result artifact.

## Material visualization comparison

The same held-out image (`ADE_val_00001909.jpg`) was rendered three times using the validation-selected checkpoint from each seed. The geometry was fixed to a quadrilateral derived from the ground-truth floor mask, and the same synthetic ceramic tile texture and blending settings were used. Only the predicted surface mask changed.

| Seed | Floor mask IoU | Floor mask Dice | Predicted floor pixels |
|---:|---:|---:|---:|
| 21 | 0.1312 | 0.2320 | 41,642 |
| 42 | 0.2223 | 0.3637 | 54,801 |
| 84 | 0.3602 | 0.5297 | 41,109 |

Mean mask IoU was 0.2379 (SD 0.1153) and mean Dice was 0.3751 (SD 0.1492) across the three checkpoints. This one-image controlled test shows how mask variation changes material placement; it is not a photorealism or user-preference study. The texture is procedural and synthetic.

## Conclusions

1. U-Net / ResNet34 outperformed DeepLabV3+ / ResNet50 on average full-validation foreground mIoU for this reduced CPU training budget, and its forward pass was faster.
2. U-Net robust had the highest mean foreground mIoU (0.2347), but its paired per-image advantage over U-Net baseline was not clearly separated from zero by the 95% interval.
3. DeepLabV3+ was less stable across seeds in this setup, particularly for the robust augmentation condition.
4. The 32-image manually tagged subset shows large differences between indoor and outdoor groups, but class-absent images and small group counts limit interpretation.
5. The controlled material comparison confirms that downstream texture placement is sensitive to the predicted surface mask.

## Limitations and pending full-scale work

- Training used only 64 images, with 24 model-selection images, 2 epochs, 96-pixel inputs and no pretrained encoders.
- The full 2,000-image ADE20K labelled validation partition was evaluated, but full-data training was not performed.
- All benchmarks were CPU-only; no GPU or GPU-memory measurement was made.
- Only three seeds were run. The bootstrap intervals do not account for dataset-source uncertainty.
- ADE20K includes outdoor scenes and is not an indoor-only benchmark.
- The NYU Depth V2 indoor-only confirmatory protocol is documented separately but has not been executed.
- The material comparison used one image, one ground-truth-derived quadrilateral and a synthetic texture.

The full-scale study remains defined in [docs/full-scale-protocol.md](full-scale-protocol.md) and [notebooks/full_scale_research.ipynb](../notebooks/full_scale_research.ipynb): full ADE20K training data, 512-pixel inputs, 30 epochs, pretrained encoders, three seeds and an available CUDA device. Do not present the CPU repeated-seed results as the full-scale study.

The full result artifact is retained for 30 days: [GitHub Actions run #52563366126](https://github.com/sharanyasharma8/Surface-Intelligence/actions/runs/52563366126). It includes per-image metrics, condition summaries, failure panels, selected checkpoints and the three material comparison images.
