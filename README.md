# EEG Dual-Representation Classification

This repository contains the latest executed notebook (`EEG_Final_Executed.ipynb`) and its exported Python source (`eeg_fusion.py`). The original datasets are not merged or distributed here.

## Setup
Attach `yamim007/eeg-new-dataset` to a Kaggle notebook, enable GPU, open the notebook and run all cells with `SMOKE=False`. The Python export follows the same cell order; install dependencies with `pip install -r requirements.txt` (use the appropriate PyTorch CUDA build for your environment).

## Saved experimental results
Three seeds (42, 123, 2026), fixed recording-group split. Mean accuracy ± sample SD, percentage points:

| Model | Segment accuracy | Recording accuracy |
|---|---:|---:|
| Signal only | 73.87 ± 2.14 | 72.89 ± 2.78 |
| STFT only | 76.99 ± 0.38 | 76.00 ± 0.00 |
| Concatenation only | 77.62 ± 1.53 | 77.33 ± 1.33 |
| Cross-attention | 79.67 ± 3.40 | 81.78 ± 6.71 |
| Original 2D CNN (separate exploratory dataset) | 83.21 ± 0.52 | 88.71 ± 1.61 |

Exact recording-level McNemar (seed 42): signal vs fusion p=0.035156; concat vs fusion p=0.065430 (exploratory). The original 2D result is not directly comparable to the primary models.

## Limitations
CSV recording IDs are structurally reconstructed, not independently documented. Original image groups are filename-derived and unverified. Original two-dataset fusion is BLOCKED pending genuine one-to-one correspondence, documented provenance and label mapping. No random/class-only pairing is used. Similarity screening is not proof of complete leakage absence or patient independence. The source folder label Tumor is not assumed equivalent to epileptogenic zone.

See [README_Detailed.md](README_Detailed.md) for the cell guide.
