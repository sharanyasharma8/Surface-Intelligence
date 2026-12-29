# Experiment protocol

## Research questions

1. Does the segmentation architecture affect wall and floor accuracy in indoor and general scene imagery?
2. Do photometric and geometric augmentations improve foreground segmentation metrics over the baseline augmentation policy?
3. Do segmentation errors that appear small in aggregate metrics materially affect the projected material visualization?
4. What are the latency and memory trade-offs between the two architectures?

## Dataset and label mapping

The primary source is the ADE20K A-150 Scene Parsing release. An independent indoor-only confirmatory benchmark using NYU Depth V2 is specified in docs/nyu-indoor-confirmatory.md, but is not part of the current ADE20K results. The archive provides 20,210 annotated training images and 2,000 annotated validation images. The official test annotations are not included in the public archive.

The project remaps the indexed ADE20K mask labels to three classes and an ignore label:

| Raw source label | Source category | Project label |
|---:|---|---:|
| 0 | void / unlabeled | 255 (ignored) |
| 1 | wall | 1 |
| 4 | floor | 2 |
| All other annotated IDs | all remaining scene classes | 0 |

The loss and metrics exclude pixels with label 255. Other annotated classes are collapsed into the background class for this focused wall/floor task. This is not a 150-class model.

ADE20K images are restricted to non-commercial research and educational use. The repository code has a separate MIT license. The image-use terms remain applicable to the images and derived training/evaluation use.

Nirwana's official Roboflow workspace also publishes a Room Segmentation instance-segmentation dataset with 1,329 images and one class, room (CC BY 4.0). Because it does not label wall and floor separately, it cannot serve as pixel-level ground truth for this experiment. It is deliberately not merged into the ADE20K wall/floor benchmark. A separate room-boundary task would require a separate binary/instance-segmentation experiment and must not be compared as if it were wall/floor segmentation.

## Split protocol

- Keep the official ADE20K training and validation partitions separate.
- Generate the internal model-selection split only from the 20,210-image training partition.
- Use a deterministic 90%/10% split with seed 42 unless the experiment config explicitly changes it.
- Use the full 2,000-image official validation partition as the held-out final evaluation set.
- Do not use held-out metrics to tune hyperparameters or select checkpoints.
- Record exact split counts from the dataset inspection output.
- Keep a dataset version and download date with the experiment outputs.

The official validation partition is the held-out evaluation set in this project. It is not called the official test set because ADE20K does not publish test labels in this archive.

## Compared models

### U-Net with ResNet34 encoder

A ResNet34 ImageNet encoder supplies multi-scale features. Four decoder stages use skip connections to recover spatial detail.

### DeepLabV3+ with ResNet50 encoder

A ResNet50 encoder uses a dilated final stage. An atrous spatial pyramid pooling block adds multi-scale context; the low-level feature projection and decoder recover surface boundaries.

Both models predict three logits per pixel: background, wall and floor. ADE20K void pixels are masked out of the loss and confusion matrix.

## Augmentation conditions

All transformations are paired: geometric changes applied to the input image must also be applied to its semantic mask. Masks use nearest-neighbour interpolation. The fill value for newly exposed mask pixels during perspective augmentation is the dataset's void label.

| Name | Policy |
|---|---|
| baseline | horizontal flip |
| photometric | baseline plus brightness, contrast, colour and gamma changes |
| robust | photometric plus mild perspective changes, blur and noise |

The robust policy tests whether augmentation improves tolerance to selected visual perturbations. It does not establish that the training data contains sufficient examples of every condition.

## Controlled training settings

The two architectures and all augmentation runs use the same:

- Dataset and split indices.
- Random seed.
- Input resolution.
- Batch size.
- Epoch budget.
- AdamW optimizer and weight decay.
- Cosine learning-rate schedule.
- Cross-entropy plus soft Dice loss with void pixels ignored.
- Validation metric used for checkpoint selection.

Settings are read from configs/experiment.yaml. Any changed setting must be recorded with the corresponding result.

## Metrics

The evaluator produces a confusion matrix and class-wise intersection-over-union (IoU), Dice, precision, recall and support. ADE20K void pixels (source label 0, remapped to 255) are excluded from both the loss and confusion matrix.

The primary segmentation comparison is foreground macro IoU, the arithmetic mean of wall IoU and floor IoU. Foreground macro Dice is a secondary overlap metric. Background-inclusive macro metrics and pixel accuracy are also reported for context, not used as the sole selection metric.

A class absent from the ground truth can have an undefined IoU in isolation. The current metrics implementation assigns zero when the union is zero; per-class support is included so such cases can be identified when reviewing results.

## Failure analysis

The evaluator stores per-image wall/floor metrics and renders input, target and predicted masks for the lowest-scoring examples.

For the pilot, the repository exports contact sheets from the deterministic held-out sample. The current 32-image pilot has manually reviewed tags committed at configs/condition_tags.csv. These are coarse visual descriptors, not additional pixel-level ground truth; extend them only after inspecting the exact held-out images.

Condition-based summaries require a reviewed CSV at configs/condition_tags.csv. Use the exact relative filename from the held-out split and semicolon-separated tags. Suggested tags include:

- low_light
- strong_shadow
- high_perspective
- furniture_occlusion
- reflective_floor
- clutter
- blur

Do not infer condition-specific results from the augmentation policy alone. Tags must be assigned by inspecting the held-out images. Report the number of images in each condition group with each condition summary.

## Material visualization

The renderer uses a single planar homography to project a repeated texture into the chosen surface quadrilateral. It clips edits to the predicted surface mask and applies simple luminance modulation from the input photograph.

Use the same image and texture when comparing segmentation architectures. Inspect the projected quadrilateral and output for mask leakage, missing surface regions, distorted boundaries, texture scale, rotation and preserved occlusions.

The renderer is not a physically based lighting model or full 3D scene reconstruction.

## Performance benchmark

Benchmark a batch of one at the configured image resolution. Warm up before measurement and synchronize CUDA before and after timed forward passes. Record:

- Device name and device type.
- CPU model, logical core count and PyTorch thread count.
- Input tensor shape and batch size.
- Warm-up and measured iteration counts.
- Mean, median and 90th percentile latency.
- Throughput.
- Peak CUDA memory.
- PyTorch version, operating system and timing scope.

The current benchmark times model forward-pass execution only. It excludes image decoding, resizing, normalization, mask refinement, homography and rendering. Do not compare these values with end-to-end application latency without measuring the full pipeline separately.

## Reporting

The experiment runner writes a summary CSV and JSON, per-run epoch history, test metrics, per-image metrics, failure panels and benchmark output.

The research report should include:

1. Dataset version, license and split counts.
2. Exact model and augmentation configuration.
3. Training hardware and runtime.
4. Class-wise and foreground metrics.
5. Benchmark details and timing scope.
6. Representative success and failure cases.
7. Limitations and any deviations from this protocol.

No numerical conclusion should be written until results are generated by running the experiments. Dataset publisher metrics must remain separate from this project's own measurements.
