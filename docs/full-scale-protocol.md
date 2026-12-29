# Full-scale research protocol

This protocol defines the full experiment beyond the completed CPU pilot and repeated-seed validation. It is intended for a CUDA-enabled machine with sufficient memory and runtime.

## Experiment design

- Dataset: ADE20K Scene Parsing, 20,210 annotated training images and 2,000 labelled validation images.
- Training/model-selection split: deterministic 90%/10% split of the official training partition, independently generated for each seed.
- Held-out evaluation: all 2,000 labelled official validation images.
- Architectures: U-Net / ResNet34 and DeepLabV3+ / ResNet50.
- Augmentations: baseline, photometric and robust.
- Seeds: 21, 42 and 84.
- Training: 30 epochs, 512 × 512 inputs, batch size 4, pretrained encoders enabled.
- Optimizer and loss: settings in configs/experiment.yaml.
- Checkpoint selection: validation foreground macro IoU only.
- Final reporting: mean and standard deviation across seeds, paired hierarchical bootstrap intervals over per-image scores, per-class metrics and CPU/GPU forward latency.

The official ADE20K validation partition is called the held-out validation set, not the official test set. The public archive does not provide labelled official test annotations.

## Hardware checks

Use a CUDA-enabled PyTorch environment. Before starting, verify:

    python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No CUDA device')"

Use the GPU explicitly so the run fails rather than silently falling back to CPU:

    --device cuda

The benchmark records device name, latency, throughput and peak CUDA memory. It measures model forward execution only, not end-to-end photo preprocessing or material rendering.

## Run all 18 experiments

Download ADE20K and install the project first. Then run:

    python scripts/download_ade20k.py
    pip install -e ".[dev]"
    python scripts/inspect_dataset.py --config configs/experiment.yaml

    for seed in 21 42 84; do
      python scripts/run_experiments.py \
        --output "results/full-scale/seed-$seed" \
        --seed "$seed" \
        --test-seed 3042 \
        --device cuda
      python scripts/select_best_checkpoint.py \
        --results "results/full-scale/seed-$seed"
      python scripts/build_research_report.py \
        --results "results/full-scale/seed-$seed"
    done

The runner uses the full available ADE20K training and validation partitions because no sample limits are supplied. It evaluates all six architecture/augmentation combinations on all 2,000 labelled validation images for each seed.

## Aggregate repeated seeds

The repeated-seed aggregator accepts both the compact validation-workflow layout and the full-scale experiment layout. For full-scale runs:

    python scripts/aggregate_research.py \
      --results results/full-scale \
      --seeds 21 42 84 \
      --iterations 10000
    python scripts/build_repeated_seed_report.py \
      --results results/full-scale

## Interpretation rules

- Never select a checkpoint using held-out validation scores.
- Report the exact dataset split counts, training settings, seeds and hardware.
- Do not describe CPU timings as GPU timings.
- Do not describe forward-only latency as end-to-end application latency.
- Keep the ADE20K image-use terms in force. The archive is restricted to non-commercial research and educational use; the repository MIT code license does not override dataset terms.
- Do not combine any separate room-boundary dataset metrics with wall/floor segmentation metrics.

## Current status

The repository has completed a reduced CPU pilot and is running a repeated-seed CPU validation experiment. This protocol is the remaining full-scale GPU study; no full-scale result should be reported until the above runs are completed on a CUDA device.
