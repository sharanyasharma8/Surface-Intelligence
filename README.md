# Surface Intelligence

Research and evaluation for indoor wall and floor segmentation and material visualization.

## Research question

How do segmentation architecture and image augmentation affect wall and floor mask quality under changes in lighting, perspective, blur and partial occlusion, and how do those errors affect downstream material mapping?

This repository separates model training, evaluation, geometry and rendering so each stage can be tested independently.

## Current implementation

The first release provides:

- A COCO polygon instance-segmentation adapter that converts wall and floor instances into a three-class semantic mask.
- Two comparable segmentation architectures: U-Net with a ResNet34 encoder and Torchvision DeepLabV3 with a ResNet50 backbone.
- Three paired augmentation policies: baseline, photometric and perspective/blur/noise.
- Cross-entropy plus soft Dice training loss.
- Per-class IoU, Dice, precision and recall, confusion matrices and experiment JSON.
- CPU/GPU inference benchmarking with warm-up, CUDA synchronization and peak-memory reporting.
- Assisted and automatic quadrilateral estimation plus projective texture mapping.
- Unit tests for metrics, dataset conversion, geometry and rendering.

The repository does not include dataset images, trained weights or measured model results. Those must be produced by running the documented experiments. No benchmark values are claimed here.

## Dataset

The primary experiment uses the [wall-floor dataset by wallpart1 on Roboflow Universe](https://universe.roboflow.com/wallpart1/wall-floor-pli4x). The published page describes 9,747 images, instance-segmentation annotations, the classes `wall`, `background` and `floor`, and a CC BY 4.0 license (checked 2026-12-29).

Download a COCO instance-segmentation export from that dataset. Keep the downloaded dataset outside version control. The expected layout is:

```text
data/
  wall-floor/
    train/
      images/
      annotations.json
    valid/
      images/
      annotations.json
    test/
      images/
      annotations.json
```

The loader reads COCO polygon segmentations. It maps the source `wall` and `floor` categories to classes 1 and 2; background and all other categories remain class 0. If the export contains RLE masks rather than polygon lists, convert them to polygons or extend the adapter with pycocotools before training. The adapter fails clearly on unsupported annotation shapes.

ADE20K is a possible external evaluation source, but access requires accepting its terms. It is not silently mixed into the primary training split. Nirwana's room-segmentation dataset is a separate domain reference and must not be described as wall/floor pixel ground truth unless its annotations support that claim.

## Installation

Python 3.10-3.12 is recommended. Install PyTorch and Torchvision matching your hardware from the [official PyTorch selector](https://pytorch.org/get-started/locally/), then install this project:

```bash
pip install -e ".[dev]"
```

For CPU-only smoke tests, the default Torch installation is sufficient. GPU training is optional.

## Configure and run

Copy the example config and update paths if your dataset layout differs:

```bash
cp configs/experiment.yaml configs/local.yaml
```

Train one experiment:

```bash
python scripts/train.py --config configs/local.yaml --model unet --augmentation baseline
```

Train the second architecture with the same split and augmentation:

```bash
python scripts/train.py --config configs/local.yaml --model deeplabv3 --augmentation baseline
```

Evaluate a checkpoint:

```bash
python scripts/evaluate.py --config configs/local.yaml --checkpoint results/unet-baseline/best.pt --split test
```

Benchmark inference:

```bash
python scripts/benchmark.py --checkpoint results/unet-baseline/best.pt --image path/to/room.jpg
```

Run tests:

```bash
pytest
```

Training outputs are written under `results/<experiment-name>/`. Checkpoints include their model name, class mapping and configuration.

## Texture visualization

The renderer takes an original room image, a binary surface mask, a tile or marble texture and four surface corners. It uses a homography to project a repeated texture onto the selected quadrilateral, then blends using the original image luminance. The mask limits the edit to the selected surface and preserves pixels outside it.

Manual corner selection is the reliable assisted path. Automatic quadrilateral estimation is a best-effort helper and can fail on fragmented, heavily occluded or non-planar regions. A single homography models one planar surface; it is not a full 3D room reconstruction. Inspect the estimated corners before trusting an automatic result.

## Experimental protocol

1. Freeze train, validation and test splits before training.
2. Use identical splits, image size, optimizer, epoch budget and evaluation code for both architectures.
3. Compare baseline, photometric and geometric augmentation independently.
4. Select checkpoints using validation foreground macro IoU.
5. Report test metrics once after model selection.
6. Report class-wise metrics and failure cases, not only one aggregate score.
7. Record hardware, precision mode, batch size, image size, warm-up count and timing method with every benchmark.
8. Keep results from this repository separate from dataset-owner model metrics.

The provided augmentation policies are controlled transformations, not proof that the dataset contains every listed room condition. Condition-specific conclusions require condition labels or a separately annotated evaluation subset.

## Limitations

- The COCO adapter currently expects polygon segmentations.
- Surface selection can be assisted with four manually supplied corners; automatic geometry is heuristic.
- Homography assumes a planar surface.
- Luminance blending is a simple appearance-preservation method, not physically based rendering.
- Furniture occlusion is handled only where the input segmentation mask excludes furniture.
- GPU latency depends on hardware and must be measured on the target machine.

## Citation and attribution

Dataset: wallpart1, *wall-floor Dataset*, Roboflow Universe, CC BY 4.0. See the dataset page for attribution details.

ADE20K is not bundled or automatically downloaded. Follow the official [ADE20K access and terms](https://ade20k.csail.mit.edu/) before using it.

## License

Source-code licensing and third-party dataset licensing are separate. The Roboflow dataset attribution and CC BY 4.0 terms apply to that dataset; they do not automatically determine the license of this repository's code.
