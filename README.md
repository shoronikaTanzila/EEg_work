# EEG Dual-Representation Classification

This repository contains the notebook `EEG_Final_CV.ipynb` and its exported Python source `eeg_fusion.py` (identical code, same cell order). The original datasets are not merged or distributed here.

## Setup
Attach `yamim007/eeg-new-dataset` to a Kaggle notebook, enable GPU, open `EEG_Final_CV.ipynb` and run all cells.

The Python export follows the same cell order; install dependencies with `pip install -r requirements.txt` (use the PyTorch build that matches your hardware).

## Evaluation protocol
1. **Recording IDs.** Rebuilt from the CSV `Unnamed` column: 500 recordings, each 23 consecutive 178-sample segments with one label.
2. **Twin screening.** Different recordings can be near-copies of the same EEG (most likely neighbouring electrodes recorded at the same time). For every pair of recordings the maximum absolute normalised cross-correlation over all time lags is computed; pairs at or above `TWIN_XCORR_THRESHOLD = 0.7` are linked, together with near-identical segment pairs (row correlation ≥ 0.995). Linked recordings form one twin group: 411 twin pairs, 297 groups, largest group 17 recordings.
3. **Grouped 5-fold cross-validation.** `StratifiedGroupKFold` over twin groups, stratified by the five original labels. Each fold tests 100 recordings (20 per original label); its other recordings are split into training (320) and validation (80). Every recording is tested exactly once, and a twin group never crosses training, validation and test.
4. **No information from test data.** The scaler, the spectrogram range, class weights, early stopping and checkpoint selection use only the fold's own training and validation recordings.
5. **Reporting.** Mean ± SD over folds; pooled out-of-fold metrics over all 500 recordings; exact McNemar tests of cross-attention fusion against the STFT-only, signal-only and concatenation-only models on pooled out-of-fold recording predictions, Holm-adjusted for three comparisons.

`TRAIN_SEEDS = [42]` by default (one training run per fold). Adding seeds, e.g. `[42, 123, 2026]`, measures seed variability but multiplies run time.

## 1D + 2D fusion (Sections 6–7)
The 2D folder `finaldata_3class` holds the **same 500 Bonn recordings** as the CSV: Healthy = sets Z, O, N; Seizure = S; Tumor = F (the epileptogenic zone, not a tumour). Each recording is cut into 512-sample segments with 50% overlap, saved as a CWT image (PNG) and/or the filtered signal (TXT).

6. **2D → CSV recording map.** The TXT signals are correlated with the CSV recordings at the known sample offset, and a one-to-one assignment links each 2D recording to its CSV recording. A match is verified when it is strong (mean r ≥ `MAP_MIN_CORR = 0.8`) and any near-tie (within `MAP_TIE_MARGIN = 0.05`) is a twin; verified matches must agree with the CSV labels (Z→5, O→4, N→3, F→2, S→1). Recordings without TXT, or without a verified match, are excluded and listed (the run stops if more than 5% of matches fail). On the local copy all 500 recordings match (min r = 0.98, all labels agree).
7. **Shared split and pairing.** Each 2D recording inherits the twin group and the cross-validation folds of its CSV recording, so **both channels use one split**: a recording and its twins are never on both sides, in either channel. Each PNG is paired one-to-one with the CSV row (178 samples) at the centre of its 512-sample window, i.e. the same EEG at the same moment (`pair_manifest.csv`). Identical or near-identical images must lie inside one twin group (checked).
8. **Paired training.** Same protocol as Section 3 (`train_seed`): signal-only, image-only (CWT), cross-attention fusion and concatenation-only, per fold and seed; the scaler and the image intensity range are fitted on each fold's training pairs only. Reported as in step 5, with fusion compared against image-only, signal-only and concatenation-only.

## Results
**Pending a full run of the cross-validation protocol (both the CSV models and the paired 1D + 2D fusion).**

Previous results (single fixed recording split, three seeds, `new-one (5).ipynb`) are **superseded**: under that split 37 of the 75 test recordings had a twin in training or validation, so those numbers are optimistic. They are kept here for reference only. The previous image-only benchmark on the 2D folder (single filename-grouped split) is superseded for the same reason.

| Model (previous protocol, superseded) | Segment accuracy | Recording accuracy |
|---|---:|---:|
| Signal only | 73.87 ± 2.14 | 72.89 ± 2.78 |
| STFT only | 76.99 ± 0.38 | 76.00 ± 0.00 |
| Concatenation only | 77.62 ± 1.53 | 77.33 ± 1.33 |
| Cross-attention | 79.67 ± 3.40 | 81.78 ± 6.71 |

## Main outputs
`recording_twin_pairs.csv`, `recording_groups.csv`, `cv_folds.csv`, `cv_fold_report.csv`, `split_audit.json`, `per_fold_metrics.csv`, `cv_mean_std_metrics.csv`, `pooled_out_of_fold_metrics.csv`, `out_of_fold_recording_predictions.csv`, `out_of_fold_segment_predictions.csv`, `mcnemar.csv`, `cv_fold_accuracy.png`, and per-fold folders `fold_k/seed_s/` with checkpoints, histories, predictions, classification reports and confusion matrices.

1D + 2D fusion: `recording_map_2d_to_csv.csv`, `unverified_2d_recordings.csv`, `invalid_2d_files.csv`, `pair_manifest.csv`, `image_similarity_flags.csv`, `paired_fold_report.csv`, `paired_per_fold_metrics.csv`, `paired_cv_mean_std_metrics.csv`, `paired_pooled_out_of_fold_metrics.csv`, `paired_out_of_fold_recording_predictions.csv`, `paired_out_of_fold_segment_predictions.csv`, `paired_mcnemar.csv`, and `paired_1d_2d/fold_k/seed_s/`.

## Limitations
- CSV recording IDs are structurally reconstructed, not independently documented.
- The source data contain no patient IDs, and the seizure-related classes come from only five patients, so patient-independent testing is not possible. Report results as **recording-independent**, not patient-independent.
- Twin screening uses a fixed threshold; it reduces, but does not prove the absence of, shared-source leakage.
- The 2D → CSV map is established from the signals themselves (correlation), not from external documentation. Among twins the match may pick a near-copy instead of the exact electrode; both are in the same twin group, so this cannot leak across the split.
- The 2D folder names are misleading: "Healthy" includes set N (epilepsy patients, opposite hemisphere) and "Tumor" is set F (epileptogenic zone). Do not call the classes healthy or tumour in reports.
- Healthy volunteers were recorded on the scalp and patients with intracranial electrodes, so part of the "Other" class can be separated by recording method rather than disease.

See [README_Detailed.md](README_Detailed.md) for the cell guide.
