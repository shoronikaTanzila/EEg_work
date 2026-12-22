# EEG Dual-Representation Classification — cell guide

Setup, evaluation protocol, results and limitations are in [README.md](README.md). This file explains each cell of `EEG_Final_CV.ipynb`; `eeg_fusion.py` contains the same code, marked `# %% Cell N`.

## Cell-by-cell guide

### Cell 1 — Research scope (Markdown)
Describes the twin-grouped cross-validation protocol, the provenance caveat for reconstructed recording IDs, and that the 2D folder holds the same recordings, so the 1D + 2D fusion shares the twin groups and folds.

### Cell 2 — Imports, paths, flags, seeds, device, epochs and output status
Key settings: `TRAIN_SEEDS` (seeds per fold, default `[42]`), `N_FOLDS = 5`, `INNER_VAL_SPLITS = 5`, `TWIN_XCORR_THRESHOLD = 0.7`, `RUN_2D_FUSION` (Sections 6–7), `MAP_MIN_CORR = 0.8` and `MAP_TIE_MARGIN = 0.05` (2D → CSV matching), epoch limits and patience. Defines `mark()` for `run_status.json`.

### Cell 3 — CSV loading, recording IDs, twin screening and grouped folds
- Loads `X1…X178` and `y`; maps labels 1→1, 2→2, 3/4/5→0.
- `parse_identifier` rebuilds recording IDs from `Unnamed`; asserts 500 recordings × 23 segments with one label each and 100 recordings per original label.
- Rejects exact duplicate rows.
- `similarity_components` flags near-identical segment pairs across recordings (|r| ≥ 0.995).
- `recording_xcorr` rebuilds each recording (segments in order) and computes the maximum absolute normalised cross-correlation over all lags for every recording pair.
- `UnionGroups` links pairs ≥ `TWIN_XCORR_THRESHOLD` plus the flagged segment pairs into twin groups (`recording_twin_pairs.csv`, `recording_groups.csv`).
- `grouped_cv_folds` builds `StratifiedGroupKFold` folds over twin groups (stratified by the five original labels), then splits each fold's development recordings into training and validation. It takes the first class-complete candidate; no performance-based choice.
- Asserts every recording is tested exactly once and that recording IDs, twin groups and row hashes never cross partitions. Saves `cv_folds.csv`, `cv_fold_report.csv`, `split_audit.json`.
- `FOLD_ROWS` holds the row indices `(train, validation, test)` of each fold.
- Also resolves the 2D folder; if it is missing, Sections 6–7 are skipped. `assert_disjoint` is reused in Cell 20.

### Cell 4 — EDA methodology (Markdown)
STFT uses a relative frequency scale (`fs=1`). EDA uses fold 0's training rows only.

### Cell 5 — STFT definition and training-only EDA
`raw_spec` computes a log-magnitude STFT of the raw EEG (`nperseg=64`, `noverlap=60`, real resolution 33×29). `spec_range` fits one global min/max on training rows; `signal_to_image(sig, lo, hi)` normalises with that range and resizes to 64×64. Plots the overlap comparison and the fold 0 training EDA.

### Cell 6 — Matched datasets and per-fold preparation
`PairedEEG` returns `(standardised signal, STFT image, label)` built from the same row. `prepare_fold` fits the `StandardScaler` and spectrogram range on the fold's training rows only, saves them with the fold's split indices, reports spectrogram clipping on validation/test, and builds the three datasets. No augmentation.

### Cell 7 — Encoder methodology (Markdown)
Signal branch: 1D CNN → BiLSTM → self-attention. Spectrogram branch: 2D CNN → 16 spatial tokens. Fusion: cross-attention from image tokens to signal tokens, pooled concatenation, residual adapter, classifier.

### Cell 8 — Model definitions
`SignalEncoder`, `ImageEncoder`, `SignalBaseline`, `ImageBaseline`, `ResidualAdapter`, `FusionNetwork`, `ConcatFusion` (fusion without cross-attention).

### Cell 9 — Validation-only training methodology (Markdown)
Inside each fold, test recordings are never used for scheduling, checkpoint selection, early stopping, class weighting or tuning.

### Cell 10 — Training utilities
`train_one_epoch` (keeps frozen BatchNorm statistics fixed), `score`, `seed_all`, `weighted_criterion` (class weights from training labels), `fit` (AdamW, ReduceLROnPlateau, early stopping on validation loss, best checkpoint). `fit` takes the task's training labels (`train_labels`) and checkpoint folder (`out_dir`) explicitly. `show_history` plots training curves.

### Cell 11 — Training for one fold and seed
`train_seed(seed, data, out_dir)`: Stage A trains the signal and image baselines (the image is the CSV STFT in Cell 12 and the CWT PNG in Cell 22); Stage B trains the fusion head with frozen encoders; Stage C fine-tunes jointly; validation loss chooses between B and C. The concatenation-only model follows the same stages. Returns the four models.

### Cell 12 — Cross-validation loop
For each fold: `prepare_fold`, then `train_seed` for every seed, then test-set predictions for the four models. Saves per-model predictions, classification reports and confusion matrices under `fold_k/seed_s/`, and after every fold `per_fold_metrics.csv`, `out_of_fold_recording_predictions.csv` and `out_of_fold_segment_predictions.csv`. Recording predictions average the segment probabilities of each recording.

### Cell 13 — Reporting methodology (Markdown)
Fold mean ± SD, pooled out-of-fold metrics and Holm-adjusted McNemar tests.

### Cell 14 — Results, statistics and plot
`cv_mean_std_metrics.csv` (seeds averaged within a fold, then mean ± SD over folds), `pooled_out_of_fold_metrics.csv` (all recordings, per seed), `mcnemar.csv` (fusion vs STFT-only, signal-only and concatenation-only on pooled recording predictions of the first seed, with `p_holm`), and `cv_fold_accuracy.png`.

### Cell 15 — Saliency caveats (Markdown)
Saliency is local sensitivity, not clinical causality.

### Cell 16 — Input-gradient saliency
Uses the fold 0, first-seed fusion model and one of that fold's test segments. cuDNN is disabled for the LSTM backward pass in eval mode.

### Cell 17 — 2D folder methodology (Markdown)
The 2D folder holds the same 500 Bonn recordings (Healthy = Z, O, N; Seizure = S; Tumor = F) as 512-sample segments with 50% overlap. Explains the 2D → CSV recording map, the shared split and the centre-row pairing.

### Cell 18 — 2D folder path
Prints the resolved folder (or `None`).

### Cell 19 — 2D checks, recording map and pair manifest
- Indexes PNG/TXT files with a strict Bonn file-name pattern; a set letter in the wrong folder stops the run, unexpected names are skipped and listed in `invalid_2d_files.csv`.
- Loads the TXT signals (512 values each) and checks that consecutive segments share 256 identical samples.
- Correlates every TXT segment with every CSV recording at the same sample offset, averages per 2D recording and solves a one-to-one assignment. A match is verified when mean r ≥ `MAP_MIN_CORR` and every near-tie is a twin; verified matches must agree with the CSV labels. Saves `recording_map_2d_to_csv.csv`. Recordings with images but no verified match are excluded (`unverified_2d_recordings.csv`); more than 5% failures stop the run.
- Loads the PNGs as grayscale (64×64 copies for training, 16×16 for the duplicate audit).
- Pairs each PNG with the CSV row at the centre of its window, one-to-one, and checks the folder label against the CSV label. Saves `pair_manifest.csv`.
- Identical or near-identical images (16×16 correlation ≥ `IMAGE_SIM_THRESHOLD`) must belong to one twin group (`image_similarity_flags.csv`).

### Cell 20 — Shared folds for the pairs
`PAIR_FOLDS`: in every fold each pair takes the partition (train/validation/test) of its CSV recording from Cell 3. Asserts that recordings, twin groups, image hashes and CSV row hashes never cross partitions, that the paired split matches the CSV split, that every partition has all three classes and that every pair is tested exactly once (`paired_fold_report.csv`). `prepare_pair_fold` fits the CSV scaler and the image intensity range on the fold's training pairs only.

### Cell 21 — Paired fusion methodology (Markdown)
Inputs, training protocol and reporting of the 1D + 2D fusion.

### Cell 22 — Paired 1D + 2D fusion
For each fold and seed: `train_seed` on the pairs (signal-only, image-only on CWT, cross-attention fusion, concatenation-only), test predictions and confusion matrices under `paired_1d_2d/fold_k/seed_s/`. Then `paired_cv_mean_std_metrics.csv`, `paired_pooled_out_of_fold_metrics.csv` and `paired_mcnemar.csv` (fusion vs image-only, signal-only and concatenation-only, Holm-adjusted).

### Cell 23 — Final checklist (Markdown)

### Cell 24 — Run status
Prints `run_status.json` (stages `csv_audit`, `primary_training`, `saliency`, `data_2d`, `paired_fusion`), the output folder and the remaining caveats.
