# EEG dual-representation classification

## Scope and architecture
This project revises the supplied `notebookcf87ccfd03 (4).ipynb`.
The primary experiment uses a single EEG source represented in two ways: a 1D CSV waveform and its corresponding 2D STFT. The original `finaldata_3class` is a separate benchmark. No cross-dataset pairing is assumed.

| Requirement | Implementation |
|---|---|
| Independent processing | Separate Conv1d/BiLSTM/self-attention and Conv2d pipelines |
| Preserve dimensions | Signal [B,1,L]; image [B,1,H,W]; 2D spatial features retained until tokenization |
| No raw dataset merging | Matched views are passed as separate tensors; original folder is independent |
| Weight sharing | Not used; pretrained encoder weights initialize fusion and ablation copies, not tied across branches |
| Independent feature extraction | Signal tokens and image tokens meet only in fusion |
| Cross-attention and concatenation | Image queries, signal keys/values, residual normalization, pooled concatenation, residual adapter, classifier |

The matched 2D STFT is derived from the CSV, **not** from the original folder. Direct fusion of the two original datasets would require verified sample/recording correspondence and compatible labels. Never randomly pair samples by class.

## Dataset
Kaggle: https://www.kaggle.com/datasets/shoronika/new-dataset-for-eeg

- 1D: `/kaggle/input/datasets/shoronika/new-dataset-for-eeg/EEG_DATASET/Epileptic Seizure Recognition.csv`
- Original 2D: `/kaggle/input/datasets/shoronika/new-dataset-for-eeg/EEG_DATASET/finaldata_3class`

The code supports alternate Kaggle mount paths. Data is not redistributed.
CSV labels: 1 → Seizure EEG (class 1); 2 → Tumor-region EEG (class 2); 3/4/5 → Other EEG groups (class 0). These are EEG group labels, not validated clinical diagnoses. Folder labels are a separate task.

## Run procedure
1. Import `EEG_Final.ipynb` into a fresh Kaggle notebook.
2. Add the linked dataset as an input and select a GPU.
3. Review configuration. Default `ALLOW_EXPLORATORY_ROW_SPLIT=True` permits exploratory execution; for confirmatory research supply verified `GROUP_COLUMN` and set it False.
4. Run All from the top. Do not replace evaluation with EDA or run downstream cells before their dependencies.
5. Outputs are saved under `/kaggle/working`.

For a local environment install `pip install -r requirements.txt`, set input paths and run `python eeg_fusion.py` (GPU recommended).

## Code walkthrough
- Configuration/imports: seed 42, 64x64 image size, batch 64, device and file paths.
- Input/split: numerical EEG columns, label mapping, exact waveform hashes, 70/15/15 approximate split (group-based when metadata supplied), train-only StandardScaler and split audit.
- EDA: train-only class counts, histograms and waveforms; STFT uses normalized sample-frequency units (`fs=1`), not verified Hz.
- PairedEEG: separate signal/image tensors. Train augmentation regenerates STFT from the augmented waveform to preserve correspondence.
- SignalEncoder: 1D convolutions, BiLSTM, multihead self-attention, residual layer normalization.
- ImageEncoder: 2D convolutions and 4x4 adaptive pooling; flatten spatial grid only at tokenization.
- Baselines: separately trained signal and derived STFT classifiers.
- FusionNetwork: cross-attention (image queries, signal keys/values), pooled concatenation (256 dimensions), residual adapter and three-class classification head.
- ConcatFusion: no cross-attention, matched training protocol for ablation.
- Training: weighted cross-entropy from training labels, AdamW, validation-loss scheduling and checkpoint selection. Pretrain, freeze encoders including batch normalization, then low-LR fine-tune. Choose stage on validation only.
- Evaluation: same CSV test set for four models; accuracy, macro F1, class metrics, confusion matrices, ROC-AUC, confidence and CSV exports.
- Explainability: input gradients for both views, eval mode with cuDNN temporarily disabled for LSTM backward. Local sensitivity is not clinical causality.
- Original folder: independent image classifier, own class weights and group partitions. Images and companion files with the same stem are counted once. Native 2D matrices/images only; reject 1D files rather than silently transform them.
- Original grouping: supply `ORIGINAL_GROUP_MANIFEST` (CSV columns `relative_path,group_id`, paths relative to `finaldata_3class`) with verified patient/recording IDs, or verify filename provenance before setting `VERIFY_FOLDER_RECORDING_IDS=True`. Otherwise benchmark is skipped. Prefer patient IDs when available. A recording split is not proof of patient independence.

## Detailed notebook walkthrough — every cell

Cell numbers below are **physical notebook positions starting at 1**, including Markdown cells, in `EEG_Final.ipynb`. They are not Kaggle execution counters. There are 21 cells: 8 Markdown and 13 code cells. Run them in order; Markdown cells provide interpretation and do not create Python variables.

| Cell | Type | Main responsibility | Depends on |
|---|---|---|---|
| 1 | Markdown | Project scope and execution instructions | — |
| 2 | Code | Imports, paths and configuration | — |
| 3 | Code | Dataset discovery, labels, leakage checks, split and scaling | 2 |
| 4 | Markdown | EDA and frequency-axis caveat | — |
| 5 | Code | STFT conversion and training-only EDA | 2–3 |
| 6 | Code | Paired data objects and loaders | 2–3, 5 |
| 7 | Markdown | Architecture rationale | — |
| 8 | Code | Encoder, baseline, adapter and fusion definitions | 2 |
| 9 | Markdown | Validation-only training protocol | — |
| 10 | Code | Training, scoring, checkpointing utilities | 2–3 |
| 11 | Code | Independent baseline pretraining | 6, 8, 10 |
| 12 | Code | Fusion training and concatenation ablation | 6, 8, 10–11 |
| 13 | Markdown | Held-out evaluation protocol | — |
| 14 | Code | Four-model evaluation and exports | 3, 6, 10–12 |
| 15 | Markdown | Saliency interpretation | — |
| 16 | Code | Input-gradient explainability | 6, 12 |
| 17 | Markdown | Separate original-folder benchmark scope | — |
| 18 | Code | Print original-folder location | 3 |
| 19 | Code | Original-folder discovery and provenance checks | 2–3 |
| 20 | Code | Independent 2D benchmark training and evaluation | 3, 6, 8, 10, 19 |
| 21 | Markdown | Reporting constraints and deployment notes | — |

### Cell 1 — Project introduction (Markdown)
Defines the two-representation single-source primary experiment and the separate original-folder benchmark. Explains why verified grouping is needed and why the exploratory CSV run is not a patient-independent experiment. No Python variables are created.

### Cell 2 — Imports and experiment configuration
Imports NumPy/Pandas for numerical data, SciPy STFT and Pillow for images, Matplotlib for plots, scikit-learn for splitting/scaling/metrics, PyTorch for training, and joblib for scaler persistence. Seeds Python, NumPy and PyTorch with 42 and chooses CUDA when available, otherwise CPU. It does not guarantee bitwise deterministic GPU execution.

| Setting | Default | Purpose |
|---|---|---|
| `SEED` | 42 | Reproducible random initialization and splitting |
| `IMG_SIZE` | 64 | Square image resolution |
| `BATCH` | 64 | Samples per batch |
| `NUM_WORKERS` | 0 | Single-process data loading |
| `BASELINE_EPOCHS` | 25 | Maximum epochs per baseline |
| `FUSION_HEAD_EPOCHS` | 12 | Maximum frozen-encoder stage epochs |
| `FUSION_FINETUNE_EPOCHS` | 30 | Maximum joint fine-tuning epochs |
| `ORIGINAL_EPOCHS` | 15 | Maximum separate benchmark epochs |
| `PATIENCE` | 8 | Early stopping patience |
| `GROUP_COLUMN` | None | Verified CSV grouping column when available |
| `ALLOW_EXPLORATORY_ROW_SPLIT` | True | Allows non-grouped exploratory split |
| `RUN_ORIGINAL_FOLDER_BENCHMARK` | True | Requests independent benchmark, subject to checks |
| `ORIGINAL_GROUP_MANIFEST` | None | Optional verified file-to-group CSV |
| `VERIFY_FOLDER_RECORDING_IDS` | False | Do not trust filename-derived IDs by default |

Outputs: `device`, `CLASS_NAMES`, `WORK`, both input paths and configuration constants. `WORK` points to `/kaggle/working` when present. Run this cell first to avoid `IMG_SIZE` or `CLASS_NAMES` NameError.

### Cell 3 — Dataset loading, label mapping, splitting and normalization
1. `resolve_input()` checks the configured paths; if unavailable, searches the input root by exact filename/directory name. Multiple matches are rejected rather than guessed. Both inputs must exist even if the original benchmark is later skipped.
2. Reads CSV using `pd.read_csv()`, selects columns matching `X` followed by digits, sorts numerically and converts features to float32. Checks finite values and allowed labels. It does not enforce exactly 178 columns; inspect the printed shape.
3. Maps original labels 1→1, 2→2, 3/4/5→0. This is the study's three-class grouping, not a clinical diagnosis.
4. Hashes each raw waveform with SHA-256. Any exact duplicate causes an error for manual provenance review; duplicates are not silently removed.
5. If a verified `GROUP_COLUMN` is supplied, `grouped_partition()` tries up to 200 group-based partitions to find train/validation/test splits containing all classes. Rejects missing, blank or all-unique group IDs. Otherwise uses stratified row splits only with explicit exploratory permission. Target ratios are approximately 70/15/15; group sizes may cause deviations.
6. Checks row disjointness, group disjointness (when applicable), class coverage and exact hash disjointness.
7. Fits `StandardScaler` **only on training rows**, then transforms validation and test with that fitted scaler. The scaler standardizes each CSV feature column; STFT later uses these standardized waveforms.

Inputs: configuration from Cell 2. Outputs: `csv_path`, `original_root`, `X_raw`, `y`, `tr`, `va`, `te`, `Xtr`, `Xva`, `Xte`, `ytr`, `yva`, `yte`, `scaler`, `hashes`, `grouped_partition()`. Saved artifacts: `split_indices.npz`, `split_audit.json` (including CSV checksum, split sizes and exploratory flag), `csv_train_only_scaler.joblib`. These arrays must exist before EDA or training. Do not create a new split after training and reuse old checkpoints.

### Cell 4 — EDA interpretation (Markdown)
Documents that `fs=1` is a relative sample-frequency convention, not a verified sampling rate in Hz. No executable statements.

### Cell 5 — STFT conversion and exploratory analysis
`signal_to_image()` flattens the individual 1D waveform into a vector, validates length, sets `nperseg=min(64,L)` and 50% overlap, then computes STFT with `boundary=None`. It takes `log1p(abs(Z))`, min-max normalizes the individual spectrogram with epsilon `1e-8`, converts to uint8 and resizes to 64×64 with bilinear interpolation. This is a derived 2D view of the same CSV row, **not an image loaded from finaldata_3class**.

The four EDA panels show training class distribution, class amplitude histograms (up to 80 signals per class), one example waveform per class and one matching STFT image. Only training samples are visualized here. Outputs: `signal_to_image()` and four displayed plots. No model training occurs.

### Cell 6 — Dataset objects and DataLoaders
`PairedEEG` stores signals and labels and caches matching spectrograms as uint8. Each sample returns `(signal, image, label)`, with signal shape `[1,L]`, image `[1,64,64]` scaled to [0,1], and integer class label. Batching produces `[B,1,L]`, `[B,1,64,64]`, `[B]`.

Training augmentation has 50% probability of applying amplitude multiplication in [0.95,1.05] and Gaussian noise with standard deviation 0.005; it recomputes STFT from the augmented signal so views remain aligned. Validation/test and `train_eval_ds` have no augmentation. Only `train_dl` shuffles; non-shuffled test ordering aligns exported predictions with `te`. Pin memory is enabled for CUDA. Outputs: `train_ds`, `train_eval_ds`, `val_ds`, `test_ds`, corresponding loaders and the `loader()` helper. A paired tuple is a transport format, not a merge of the two original datasets.

### Cell 7 — Neural architecture explanation (Markdown)
Describes independent 1D/2D extraction, followed by image-to-signal cross-attention and concatenation. The residual adapter is a trainable bottleneck, not evidence of foundation-model parameter-efficient fine-tuning.

### Cell 8 — All model classes
**SignalEncoder:** Conv1d 1→32 (kernel 7, padding 3), BatchNorm, GELU, max pooling 2; Conv1d 32→64 (kernel 5, padding 2), BatchNorm, GELU, max pooling 2. Transpose to sequence-first features within each batch, then bidirectional LSTM with 64 hidden units per direction, producing 128 features per token. Four-head self-attention works only on signal tokens; residual addition and LayerNorm return the signal representation. For an example input of 178 samples, the two pools give 44 temporal tokens, shape `[B,44,128]`.

**ImageEncoder:** Conv2d layers 1→32→64→128, kernel 3/padding 1, BatchNorm2d and GELU; two max-pooling layers halve spatial dimensions. Adaptive average pooling produces `[B,128,4,4]`. Spatial dimensions remain two-dimensional throughout CNN extraction. Only at the encoder output is the 4×4 grid flattened into 16 tokens, `[B,16,128]`.

**SignalBaseline / ImageBaseline:** Each uses only its own encoder. Mean pooling over tokens gives `[B,128]`, followed by dropout 0.2 and a linear three-class classifier. The unused argument is present only to share the training interface.

**FusionNetwork:** Separately computes `s=signal(sig)` and `im=image(img)`. Four-head cross-attention uses image tokens as queries and signal tokens as keys/values. Adds cross-attention output to image tokens and applies LayerNorm. Mean-pools each branch and concatenates to `[B,256]`. `ResidualAdapter` applies 256→32→256 with GELU and residual addition; its up projection starts at zero. The classifier applies LayerNorm, Linear 256→128, GELU, dropout 0.3 and Linear 128→3. Outputs are logits, not probabilities. With attention requested, also returns per-head weights `[B,4,16,44]` for a 178-sample signal.

**ConcatFusion:** Removes cross-attention and its normalization; independently mean-pools both encoder outputs, concatenates, then uses the same adapter/head structure. It is an ablation of the cross-attention block (not a parameter-count-matched model).

Outputs: six model classes plus `ResidualAdapter`. No weights are fitted in this cell. Weight sharing across the branches is not implemented; initialization from each branch's own pretrained weights later is weight transfer, not cross-branch parameter tying.

### Cell 9 — Training protocol (Markdown)
Specifies that held-out test data must not drive checkpoint selection, scheduling, early stopping, class weighting or tuning. The validation set is used for those selection decisions.

### Cell 10 — Reusable training and evaluation utilities
- `train_one_epoch()` enables training, puts modules with fully frozen parameters in eval mode (protecting their BatchNorm statistics), moves batches to device, clears gradients, computes cross-entropy, backpropagates, clips gradient norm at 1.0 and updates the optimizer. Returns sample-weighted mean loss and accuracy.
- `score()` uses `@torch.no_grad()` and `model.eval()`; applies softmax, calculates accuracy and mean per-class F1, optionally loss and full arrays of labels, predictions and probabilities. No optimizer updates occur.
- `fit()` computes weights from training counts as `sqrt(N/(3*max(count,1)))`, uses weighted cross-entropy, AdamW (weight decay 1e-4) and ReduceLROnPlateau (factor 0.5, patience 3). Saves best validation-loss checkpoint (minimum improvement 1e-4), early-stops after patience and reloads best weights. Returns epoch history with train/validation losses and accuracy, and validation macro F1.
- `show_history()` displays three plots: loss, accuracy and validation macro F1 by epoch.

Outputs: functions, and checkpoint files when `fit()` is called. This cell defines utilities but does not create trained models.

### Cell 11 — Stage A: independent baseline pretraining
Creates `signal_model` and `image_model` and calls `fit()` independently for up to 25 epochs each at learning rate 3e-4. Displays training history and validation summaries. The image baseline uses the CSV-derived STFT rather than the original image folder. Saves `csv_signal_baseline_best.pt` and `csv_stft_baseline_best.pt`. Outputs include `signal_hist` and `image_hist`. Both trained encoders are required by Cell 12; skipping this cell causes the evaluation `signal_model is not defined` error.

### Cell 12 — Stages B and C: fusion and ablation training
1. Creates `fusion=FusionNetwork()` and loads each baseline encoder's own learned weights into its corresponding branch.
2. Freezes both encoders, trains fusion components for up to 12 epochs at 3e-4. The frozen modules' running statistics remain fixed via Cell 10.
3. Unfreezes all parameters and jointly fine-tunes for up to 30 epochs at 7e-5. Joint optimization does not tie encoder weights.
4. Compares head-only and jointly fine-tuned checkpoints on validation weighted loss, reloads the better stage, saves `FINAL_CSV_FUSION_model.pt`.
5. Creates `concat=ConcatFusion()` with the same baseline initialization, runs matched frozen and fine-tuning stages, selects via validation loss and saves `FINAL_CONCAT_model.pt`.
6. Saves six history CSVs (`signal`, `image`, `fusion_head`, `fusion_ft`, `concat_head`, `concat_ft`, each with suffix `_history.csv`) plus intermediate best checkpoints.

Outputs: trained `fusion` and `concat`, six histories and selected model weights. Do not inspect the test results to choose between these stages.

### Cell 13 — Final test evaluation protocol (Markdown)
All four primary models must use the same untouched CSV test partition. The original-folder benchmark is not part of this shared test comparison.

### Cell 14 — Performance evaluation and result exports
`report_result()` calls `score(...,full=True)` and prints accuracy and macro F1, a per-class classification report, confusion matrix, precision/recall/F1 bar chart and maximum-softmax confidence histogram. Computes macro one-vs-rest ROC-AUC; handles unavailable AUC. Confidence scores are not calibrated probabilities of clinical correctness.

Evaluates `signal_model`, `image_model`, `fusion`, and `concat` on `test_dl`; exports `signal_predictions.csv`, `stft_predictions.csv`, `cross_attention_predictions.csv`, `concat_only_predictions.csv`. Each export includes original row index `te`, true/predicted class and probabilities `p0,p1,p2`. `test_metrics.csv` includes model name, accuracy, macro F1 and macro OvR AUC. All four training stages must have completed before this cell; do not replace it with EDA or silently skip missing trained models.

### Cell 15 — Explainability caveat (Markdown)
Saliency is local model sensitivity, not clinical causal evidence. Integrated gradients and stability testing are suggested follow-up experiments, not implemented here.

### Cell 16 — Gradient-based saliency and cuDNN fix
Selects the first held-out sample `test_ds[0]`, keeps `fusion.eval()`, creates detached leaf tensors requiring gradients for both inputs and clears previous gradients. Temporarily disables cuDNN for **both** forward and backward computation using `torch.backends.cudnn.flags(enabled=False)` and enables autograd. Computes the predicted class logit gradients with respect to the signal and the image using `torch.autograd.grad()` rather than switching the entire model to training mode. This addresses the cuDNN LSTM eval-mode backward error without updating weights or BatchNorm statistics. Restores backend flags upon leaving the context.

Plots the waveform with relative absolute-gradient saliency, matching STFT, and normalized STFT gradient overlay; prints true/predicted labels and attention tensor shape. The two derivatives treat views as separate input tensors; the signal gradient is not a total derivative through the STFT transformation. This is a single example, not an aggregate explainability validation. Outputs: displayed plots and attention shape, no saved checkpoint or training updates.

### Cell 17 — Original-folder benchmark description (Markdown)
Explains why `finaldata_3class` is independently evaluated and why recording grouping is necessary. **Documentation discrepancy:** this Markdown cell mentions converting 1D text files to spectrograms, but the actual Cell 19 implementation rejects one-dimensional arrays. Follow the executable code, which enforces native 2D input. The folder labels are separate from the CSV mapping.

### Cell 18 — Original dataset path check
Prints `original_root`, resolved in Cell 3. No image extraction or training occurs here.

### Cell 19 — Original 2D data discovery, reading and grouping
`extract_rec_id()` removes a trailing `_segment_1`-style suffix (case-insensitive) to propose a recording ID. This is only a heuristic until verified against the source data. `load_matrix_or_signal()` reads numeric TXT/CSV/NPY or grayscale PNG/JPG/JPEG/BMP, checks finite nonempty data and requires a 2D array; 1D and other incompatible arrays are rejected. Performs individual-image min-max scaling, uint8 conversion and resizing to 64×64.

Searches the three expected folders `Healthy`, `Seizure`, `Tumor` case-insensitively; assigns them labels 0,1,2 for this separate task. Recursively scans supported files, choosing one file per relative stem within each class with image formats preferred over companion numeric files. This is stem-based selection, not proof of unique patients or recordings.

If `ORIGINAL_GROUP_MANIFEST` is set, reads `relative_path,group_id`, rejects duplicate paths/missing or blank IDs and requires coverage for every selected file. Otherwise filename-derived groups need explicit verification. If any group cannot be inferred, fewer than 10 groups exist, or provenance is not verified, the benchmark flag is set to False and training is skipped. Outputs: `paths`, `labels`, `groups`, helper functions and the updated benchmark flag. No random pairing with CSV rows occurs.

Example manifest format (illustrative placeholders, not verified dataset metadata):

```csv
relative_path,group_id
Healthy/example_segment_1.png,verified_patient_A
Healthy/example_segment_2.png,verified_patient_A
Seizure/example_segment_1.png,verified_patient_B
```

Every selected image must have a real verified ID; this small example is not sufficient to enable training. Prefer patient-level IDs across recordings when available.

### Cell 20 — Independent original 2D benchmark
Runs only if the benchmark flag remains True. Uses `grouped_partition()` for its own three-way split; checks group disjointness, all-class coverage and SHA-256 intersections of processed images. Saves `original_split_manifest.csv` with paths, groups, labels and partitions. `OriginalImageDS` returns an image, label and a dummy 1D tensor; `ImageBaseline` ignores the dummy tensor entirely.

Creates a new image classifier `orig_model` (not the trained CSV STFT model). `fit_original()` computes weights from original training labels only, uses AdamW (3e-4, weight decay 1e-4) and early stopping on validation loss up to 15 epochs; unlike the primary `fit()`, it does not use a learning-rate scheduler. Loads `original_folder_independent_best.pt`, saves `original_history.csv`, evaluates the independent test set, saves `original_predictions.csv`, prints a class report and plots the confusion matrix. When skipped, no benchmark metrics or trained original-folder model are produced. It never passes original-folder features into the primary fusion model.

### Cell 21 — Reporting and deployment notes (Markdown)
Summarizes experiment boundaries, leakage limitations, comparable primary ablations and checkpoint restoration requirements. For inference restore the exact trained architecture, scaler and STFT transformation; a checkpoint alone is insufficient. The concatenation-only ablation is already implemented in Cells 12/14; the text's suggestion to add a no-cross-attention ablation is therefore redundant. Adapter-removal and multiple-seed studies remain future work.

## Troubleshooting by cell

| Error / symptom | What to check | Correct action |
|---|---|---|
| `IMG_SIZE` or `CLASS_NAMES` not defined | Cell 2 | Run configuration first |
| `Xtr`, `ytr` missing | Cell 3 | Fix first loading/splitting error; rerun preprocessing |
| Dataset not found / multiple matches | Cell 3 | Attach Kaggle dataset and set exact paths |
| Verified group IDs required | Cell 3 | Supply verified grouping or explicitly use exploratory mode |
| Exact duplicate signals detected | Cell 3 | Investigate duplicates and labels before splitting; do not bypass audit |
| `signal_model` not defined | Cell 11 | Complete baseline training before Cells 12/14 |
| `fusion` or `concat` missing | Cell 12 | Complete fusion and ablation training |
| cuDNN RNN backward in eval mode | Cell 16 | Keep cuDNN disabled within both gradient forward/backward operations |
| Original benchmark skipped | Cell 19 | Supply verified full manifest / verified filename provenance and sufficient groups |
| Original input is 1D | Cell 19/20 | Use genuine 2D files; do not silently reinterpret them |

After a kernel restart, use Run All or restore all required artifacts consistently. Do not evaluate randomly initialized replacement models as trained models. Resolve the earliest error before proceeding to downstream cells.

## Leakage audit
Implemented: row/group disjointness, exact duplicate rejection for CSV, processed-image hash intersection check for original data, train-only scaling/augmentation/class weights, validation-only selection, frozen encoder batch-normalization state. No guarantee of absence of leakage: original source metadata, overlapping windows, near duplicates and patient overlap remain unverified. Do not tune on the held-out test. Exploratory metrics are not patient-independent results. Actual Kaggle data and GPU execution were not available for this revision.

## Outputs
`split_indices.npz`, `split_audit.json`, `csv_train_only_scaler.joblib`, `*_best.pt`, `FINAL_CSV_FUSION_model.pt`, `FINAL_CONCAT_model.pt`, training histories, predictions and `test_metrics.csv`. If original benchmark runs: `original_split_manifest.csv`, `original_history.csv`, `original_predictions.csv`, original checkpoint.

## GitHub
Create a private repository (recommended for unpublished research) at https://github.com/new.
From the extracted project directory:
```bash
git init
git add .
git commit -m "Add EEG dual-representation research pipeline"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/EEG-Cross-Attention-Fusion.git
git push -u origin main
```
Use the actual repository URL. Do not commit raw medical data or generated checkpoints unless authorized.

## Validation
All notebook code cells and exported Python script compiled successfully. This is syntax validation, not evidence of full training success. The actual dataset contents and group IDs are not available in this runtime. 
