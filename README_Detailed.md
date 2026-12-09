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

## Cell-by-cell guide

### Cell 1 — Research scope and recording protocol
# EEG dual-representation classification — recording-group protocol
Recording IDs reconstructed from CSV identifiers; verify provenance before publication. Fixed recording split, repeated training seeds, training-only STFT scaling and recording-level McNemar.

### Cell 2 — Imports, paths, flags, seeds, device, epochs and output status
Key definitions: `mark`.
See cell 2 in the notebook and the corresponding `# %% Cell 2` section in the Python export.

### Cell 3 — CSV loading, reconstructed IDs, similarity components and split
Key definitions: `resolve_input`, `parse_identifier`, `UnionGroups`, `__init__`, `find`, `union`, `similarity_components`, `component_split`, `grouped_partition`.
See cell 3 in the notebook and the corresponding `# %% Cell 3` section in the Python export.

### Cell 4 — EDA methodology
## 1. EDA on CSV — distribution, histogram, waveform, spectrogram

The STFT uses a **relative sample-frequency scale** (`fs=1`). Without a verified sampling frequency, do not label the axis in Hz.

### Cell 5 — STFT overlap 60, train-only global scaling and plots
Key definitions: `raw_spec`, `signal_to_image`.
See cell 5 in the notebook and the corresponding `# %% Cell 5` section in the Python export.

### Cell 6 — Matched raw signal/STFT dataset and loaders
Key definitions: `PairedEEG`, `__init__`, `__len__`, `__getitem__`, `loader`.
See cell 6 in the notebook and the corresponding `# %% Cell 6` section in the Python export.

### Cell 7 — Independent encoder methodology
## 2. Neural network: independently pretrain two encoders then fuse

Signal branch: 1D CNN → BiLSTM → multi-head self-attention. Spectrogram branch: 2D CNN → spatial image tokens. The fusion model uses **cross-attention from image tokens to signal tokens**, concatenates pooled outputs, then applies adapter + classification head. The adapter here is a trainable residual bottleneck (not evidence of PEFT on a pretrained foundation model).

### Cell 8 — 1D CNN/BiLSTM/self-attention, 2D CNN and fusion architectures
Key definitions: `SignalEncoder`, `__init__`, `forward`, `ImageEncoder`, `SignalBaseline`, `ImageBaseline`, `ResidualAdapter`, `FusionNetwork`, `ConcatFusion`.
See cell 8 in the notebook and the corresponding `# %% Cell 8` section in the Python export.

### Cell 9 — Validation-only training methodology
## 3. Training utilities — validation-only model selection

The test split is **not** used for scheduling, checkpoint selection, early stopping, class weighting or tuning. Report final results after all choices are made.

### Cell 10 — Training, scoring, early stopping and checkpoints
Key definitions: `train_one_epoch`, `score`, `fit`, `show_history`.
See cell 10 in the notebook and the corresponding `# %% Cell 10` section in the Python export.

### Cell 11 — Independent baseline and fusion training per seed
Key definitions: `train_seed`.
See cell 11 in the notebook and the corresponding `# %% Cell 11` section in the Python export.

### Cell 12 — Repeated experiments, recording-level aggregation and McNemar
Key definitions: `mcnemar_exact`.
See cell 12 in the notebook and the corresponding `# %% Cell 12` section in the Python export.

### Cell 13 — Repeated-seed reporting methodology
## 4. Repeated-seed results and McNemar
Fixed held-out recording split across three training seeds. Mean and sample SD measure training randomness, not split uncertainty. Exact McNemar on recording-averaged probabilities for prespecified seed 42.

### Cell 14 — Mean and sample SD, statistical results and plots
See cell 14 in the notebook and the corresponding `# %% Cell 14` section in the Python export.

### Cell 15 — Saliency interpretation caveats
## 5. Explainable AI (input-gradient saliency)

Saliency reflects local sensitivity, **not** validated clinical causality. For stronger claims, add integrated gradients, ablation and stability tests.

### Cell 16 — Input-gradient saliency with cuDNN disabled
See cell 16 in the notebook and the corresponding `# %% Cell 16` section in the Python export.

### Cell 17 — Original-folder exploratory methodology
## 6. Original finaldata_3class independent benchmark
Filename-grouped exploratory training is enabled by default; source verification is required for confirmed recording independence. Original source labels are retained.


### Cell 18 — Original folder availability
See cell 18 in the notebook and the corresponding `# %% Cell 18` section in the Python export.

### Cell 19 — Original file selection, dimensional validation and recording groups
Key definitions: `extract_rec_id`, `load_matrix_or_signal`, `original_image`.
See cell 19 in the notebook and the corresponding `# %% Cell 19` section in the Python export.

### Cell 20 — Independent 2D normalization, similarity screening, three-seed training
Key definitions: `assert_disjoint`, `ArrayPairDS`, `__init__`, `__len__`, `__getitem__`, `seed_all`, `metrics_for`, `task_context`.
See cell 20 in the notebook and the corresponding `# %% Cell 20` section in the Python export.

### Cell 21 — Verified pairing methodology
## 7. Verified original two-dataset fusion (conditional)
The original image folder and CSV are not assumed to describe identical observations. A verified manifest is required. No random pairing, class-based pairing, or transfer of weights from separate splits. The new split is constructed jointly from both sources' recording and duplicate components. Original image labels and CSV labels must have documented compatible meanings; the default manifest excludes any assumed equivalence. Previous held-out data have already been inspected, so revised results are retrospective, not a fresh confirmatory study. Independent external validation remains necessary.


### Cell 22 — Conditional original two-dataset fusion; blocked without evidence
See cell 22 in the notebook and the corresponding `# %% Cell 22` section in the Python export.

### Cell 23 — Final verification methodology
## 8. Final execution checklist
A successful code path does not establish complete absence of leakage or statistical superiority. Results from different tasks are not pooled.

### Cell 24 — Saved execution status and limitations
See cell 24 in the notebook and the corresponding `# %% Cell 24` section in the Python export.
