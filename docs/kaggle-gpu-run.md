# Kaggle GPU run

Use the Kaggle notebook at `notebooks/kaggle_gpu_research.ipynb`.

## One-time setup

1. Sign in to Kaggle and open **Create → New Notebook**.
2. From **File → Import Notebook**, import `notebooks/kaggle_gpu_research.ipynb` from this repository.
3. In **Settings → Accelerator**, select an available GPU. Enable Internet.
4. Run the setup cells in order. Confirm that the CUDA check prints a GPU name before downloading ADE20K or training.

The current experiment code uses one CUDA device (`cuda:0`). It does not use distributed training across both devices on a T4x2 machine.

## Run plan

The full plan contains 18 experiments: three seeds (21, 42, 84), two architectures (U-Net and DeepLabV3+) and three augmentation policies (baseline, photometric and robust).

Run one combination at a time by setting `SEED`, `MODEL` and `AUGMENTATION` in the notebook. The runner writes its checkpoint after each epoch and supports `--resume`; the notebook restores previous seed folders from earlier Kaggle notebook outputs when those outputs have been attached as an Input.

After all six combinations for a seed finish, run the checkpoint-selection cell. Once all three seeds are complete, run the aggregation cell.

## Saving between sessions

After completing one or more experiments, use Kaggle **Save Version** so files in `/kaggle/working` are captured as notebook outputs. For a later session, add that version's output as an Input. The notebook's restore cell copies prior experiment folders back into `results/full-scale`.

Do not assume an experiment completed merely because its notebook cell started. Confirm the final summary row, test metrics and checkpoint exist.

## Resource limits

Kaggle GPU availability and weekly quota vary. Its notebook documentation currently describes GPU sessions of up to 12 hours and roughly 30 GPU hours per week, with quota subject to availability. The complete 18-experiment plan may need to be spread across several quota periods. Save outputs at completed experiment boundaries.

## Dataset terms

ADE20K is restricted to non-commercial research and educational use. These terms continue to apply to downloaded images and derived visualizations.
