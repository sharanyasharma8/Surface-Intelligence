# Surface Intelligence: CPU pilot results

**Run date:** December 29, 2026  
**GitHub Actions run:** [52551648167](https://github.com/sharanyasharma8/Surface-Intelligence/actions/runs/52551648167)  
**Dataset:** ADE20K Scene Parsing

## Purpose

This pilot verifies the complete research pipeline: dataset loading, paired augmentation, two segmentation architectures, validation checkpoint selection, held-out evaluation, failure analysis, CPU timing and downstream material visualization.

It is not the full planned benchmark.

## Run configuration

| Setting | Value |
|---|---|
| Training sample | 64 images |
| Internal model-selection sample | 24 images |
| Held-out evaluation sample | 32 images |
| Epochs | 2 |
| Input size | 96 × 96 |
| Batch size | 4 |
| Optimizer | AdamW |
| Initial learning rate | 0.0003 |
| Encoder pretraining | Disabled |
| Random seed | 42 |
| Device | CPU |
| PyTorch CPU threads | 2 |
| Benchmark | 2 warm-up, 5 timed forward passes |

The 24 model-selection images were sampled from the training partition. The 32 evaluation images were sampled separately from the official ADE20K validation partition. Held-out scores were not used for checkpoint selection.

## Comparative results

All values below are from this run and this 32-image sample.

| Architecture | Augmentation | Wall IoU | Floor IoU | Foreground mIoU | Foreground Dice | Mean latency |
|---|---|---:|---:|---:|---:|---:|
| U-Net / ResNet34 | Baseline | 0.2413 | 0.2402 | 0.2408 | 0.3881 | 26.93 ms |
| U-Net / ResNet34 | Photometric | 0.2354 | 0.2306 | 0.2330 | 0.3779 | 26.95 ms |
| U-Net / ResNet34 | Robust | 0.2442 | 0.2355 | 0.2398 | 0.3868 | 27.17 ms |
| DeepLabV3+ / ResNet50 | Baseline | 0.2185 | 0.1087 | 0.1636 | 0.2773 | 39.24 ms |
| DeepLabV3+ / ResNet50 | Photometric | 0.1879 | 0.1384 | 0.1632 | 0.2798 | 39.30 ms |
| DeepLabV3+ / ResNet50 | Robust | 0.1149 | 0.1304 | 0.1226 | 0.2184 | 39.78 ms |

The average foreground mIoU across the three U-Net runs was 0.2379, compared with 0.1498 for DeepLabV3+. On this small pilot, U-Net was also faster.

### Validation checkpoint

The final demo checkpoint was selected using the internal validation metric, not held-out scores:

- Model: U-Net / ResNet34
- Augmentation: Robust
- Validation foreground macro IoU: 0.1973

U-Net baseline happened to have the highest held-out mIoU (0.2408). This descriptive difference does not change the validation-selected checkpoint.

## Augmentation observations

The held-out mIoU differences relative to baseline were:

| Architecture | Photometric delta | Robust delta |
|---|---:|---:|
| U-Net / ResNet34 | -0.0078 | -0.0010 |
| DeepLabV3+ / ResNet50 | -0.0004 | -0.0409 |

No augmentation strategy improved the aggregate score consistently in this short run. These results do not establish that augmentation is ineffective; two epochs and 64 training examples are insufficient for that conclusion.

## Failure analysis

The held-out set was manually tagged using contact sheets. Tags are non-exclusive visual descriptors, not additional segmentation ground truth.

For the validation-selected U-Net robust model:

| Condition | Images | Foreground mIoU |
|---|---:|---:|
| Indoor scene | 14 | 0.3555 |
| Outdoor scene | 13 | 0.0081 |
| Furniture occlusion | 8 | 0.3673 |
| High perspective | 8 | 0.2672 |
| Clutter | 7 | 0.1329 |
| Low light | 3 | 0.3863 |
| Reflective floor | 3 | 0.4038 |
| Strong shadow | 2 | 0.0000 |

The indoor/outdoor difference is a notable dataset-domain issue. ADE20K contains many outdoor scenes, while the target application concerns indoor surfaces. The small groups, especially conditions represented by one to three images, should not be treated as stable estimates.

The report artifact includes per-image CSV files and visual failure panels for the lowest-scoring examples.

## CPU performance

The benchmark timed only the model forward pass at 96 × 96, batch size one. It excluded image decoding, resizing, normalization, postprocessing and rendering.

| Model | Mean latency across runs | Mean throughput across runs |
|---|---:|---:|
| U-Net / ResNet34 | 27.01 ms | 37.0 images/s |
| DeepLabV3+ / ResNet50 | 39.44 ms | 25.4 images/s |

These are CPU measurements from a hosted AMD EPYC runner. No GPU timing or GPU memory measurement was available.

## Material visualization comparison

The pilot rendered the same held-out image twice using the same texture, blending settings and ground-truth-derived quadrilateral. Only the surface mask changed.

- Image: ADE_val_00001909.jpg
- Surface: floor
- Ground-truth floor pixels: 37,926
- Predicted floor pixels: 57,238
- Ground-truth/predicted mask IoU: **0.2337**
- Ground-truth/predicted mask Dice: **0.3789**
- Texture: synthetic procedural ceramic tile

The comparison shows that mask over-segmentation leads to material being placed on incorrect areas. The predicted mask contained about 1.51 times as many floor pixels as the ground-truth mask. This is a single-image pipeline demonstration, not a perceptual quality metric or a claim of photorealistic rendering.

The workflow artifact contains material-mask-comparison.png and its JSON metadata.

## Conclusions

1. Both architectures train, evaluate and produce usable checkpoints through the same pipeline.
2. U-Net outperformed DeepLabV3+ on this small CPU pilot in foreground mIoU and forward latency.
3. The augmentation results were mixed. Robust augmentation was best for U-Net on the internal validation split, but did not improve its held-out mIoU over baseline.
4. The small held-out sample shows a pronounced domain gap between indoor and outdoor scenes.
5. Mask quality materially affects where the texture is placed. The single-image mask IoU of 0.2337 highlights why downstream visual inspection matters.

These are preliminary findings only.

## Limitations and remaining full-study work

- Only 64 training images, 24 model-selection images and 32 held-out images were used.
- Both models trained for only two epochs at 96 × 96 resolution.
- ImageNet-pretrained encoders were disabled.
- Only one random seed was used.
- ADE20K is a general scene-parsing dataset rather than a specialist wall/floor material dataset.
- The test sample includes outdoor scenes and is not a representative indoor-only benchmark.
- Condition annotations were manually assigned to a small sample.
- The material comparison used one image, one synthetic tile texture and a quadrilateral derived from the ground-truth mask.
- The benchmark was CPU-only and measured forward-pass latency, not end-to-end application latency.

The full experiment remains to be run on the complete training and held-out splits, at the intended resolution and epoch budget, with pretrained encoders and a suitable GPU. This pilot should be presented as evidence that the pipeline runs end to end, not as final model performance.

## Reproduction

Run the full experiment matrix on a machine with adequate compute:

    python scripts/run_experiments.py

The smaller hosted CPU smoke run is defined in .github/workflows/research-pilot.yml.

The selected checkpoint and detailed run outputs are available in the GitHub Actions artifact linked above, retained for 30 days.
