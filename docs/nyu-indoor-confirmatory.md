# Indoor-only confirmatory benchmark: NYU Depth V2

## Purpose

ADE20K is the primary public experiment dataset because it provides a convenient, fully annotated scene-parsing partition with distinct wall and floor classes. It also contains outdoor imagery, so it is not a pure benchmark for an indoor material-visualization task.

NYU Depth V2 is a more targeted independent confirmatory dataset. The official release contains 1,449 densely labelled, aligned RGB-D image pairs from 464 indoor scenes across three cities. Its labelled MATLAB file provides RGB images, depth maps, per-pixel semantic labels, instance masks, class names and scene metadata. Unlabelled pixels are represented by label 0.

The dataset should be run as a separate benchmark. Do not pool NYU scores with ADE20K scores.

## Wall/floor mapping

Use the released class-name and name-to-ID metadata to identify class IDs by name, rather than hard-coding a class number.

- Source wall pixels map to project class 1.
- Source floor pixels map to project class 2.
- Other labelled semantic classes map to project background class 0.
- Source label 0 maps to ignore index 255 and is excluded from loss and metrics.

This uses the same three-class task definition as the ADE20K adapter. Keep the full 40-class labels intact in the converted data so additional analyses can distinguish furniture and other objects later.

## Split strategy

Use a documented benchmark split if using a standard preprocessed export. If deriving a split from the official labelled MATLAB file, split by scene ID rather than randomly by image. Images from one video scene must not appear in both training and evaluation. Save the exact scene and image lists with the experiment configuration.

Do not use the ADE20K-selected checkpoint to select or tune against NYU labels. The NYU evaluation should be an independent cross-dataset generalization test.

## Modality

The confirmatory wall/floor segmentation run should use RGB inputs to remain comparable with the current Surface Intelligence model. Depth may be explored in a separately labelled RGB-D model, but its results must not be mixed with RGB-only results.

## Evaluation

Report separately:

- Wall IoU and Dice.
- Floor IoU and Dice.
- Foreground macro IoU and Dice.
- Precision and recall.
- Per-image and per-scene summaries.
- Failure cases across room types, lighting, occlusion and reflective surfaces where labels permit.

The NYU benchmark is indoor-only at the dataset level, but condition groups must still be assigned by inspecting the selected image/scene sample. Do not infer specific conditions solely from scene-type metadata.

## Data access and terms

The official NYU Depth V2 page (https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html) provides the labelled dataset download and describes the MATLAB variables. The page does not state a simple blanket redistribution license. Verify and follow the dataset authors' current use conditions before downloading, redistributing or publishing derived images. Do not add the dataset or its images to this repository.

The dataset paper is Silberman et al., Indoor Segmentation and Support Inference from RGBD Images, ECCV 2012. Cite it in any research report that uses these data.

## Current status

This is an independently specified confirmatory benchmark. It has not been executed in the current CPU validation workflow. The primary repeated-seed run evaluates the complete ADE20K labelled validation partition. The NYU benchmark requires a separate data conversion and scene-aware split, and should only be reported after its use terms and data access are confirmed.
