# 📖 Methods overview

[Repository](../README.md) · [Benchmark guide](benchmark_protocol.md)

<a id="input-and-evaluation-definitions"></a>

## Prediction tasks

The workflow uses training-set normalization and the GTEx/TCGA source/status condition. Tissue/project labels support grouped splitting and stratification. Compatible caches and prediction exports are prepared by the scripts in the [main workflow](../README.md#data-and-training).

| Task | Prediction target |
| --- | --- |
| Expression → editing | Editing ratios |
| Editing → expression | Standardized expression profiles |
| Masked reconstruction | Reconstructed molecular profiles |

All models are evaluated on the same eligible test entries. Editing logits use `log((G + 1e-6) / (A + 1e-6))`, clipped to [−12, 12].

## Reference models

Reference models are fitted separately for each direction on training targets. Editing fits use targets with coverage ≥5; validation and test scoring use coverage ≥10.

| Model | Definition |
| --- | --- |
| **GlobalMean** | Feature-wise training means; no test-sample predictors |
| **CondMean** | Feature-wise training means within the cached GTEx/TCGA condition, with global feature-mean fallback |
| **Tree16+Cond** | Per-target decision trees on 16 scores and condition; depth selected from {2, 4}, minimum 20 samples per leaf |
| **PCR16+Cond** | Ridge regression on 16 scores and condition; α selected from {0.01, 0.1, 1, 10, 100, 1000} |
| **BiCEI** | Selected Phase 4 checkpoint, evaluated using its directional prediction export |

The 16 scores are the leading columns of a training-fitted 128-component SVD. Each input block is first centered and scaled using training data; condition indicators are appended after dimensionality reduction. Reference hyperparameters are selected by validation RMSE. BiCEI retains its original weighted training losses and phase-specific validation-correlation checkpoint selection. See the [benchmark guide](benchmark_protocol.md) for fitting procedures and metric definitions.

## Downstream definitions

Perturbations change one standardized expression feature at a time while holding the remaining model inputs fixed. Zero refers to the training normalization mean; KO-like −10 is a model-input clamp. β summarizes changes in model-predicted editing. EDK annotations describe disease-associated editing changes and provide literature context.

The tissue partition has two TCGA and three GTEx clusters, giving 2×2 and 3×3 block matrices. Diagonal blocks are TCGA 1/4 and GTEx 1/5/9. Centroids average available tissue β-z-scores within clusters; correlations use pairwise-complete shared genes. Gene-wise centering and complementary membership induce correlation dependence, particularly for two clusters.

| Enrichment | Target-gene ranking |
| --- | --- |
| TCGA–GTEx comparison | Signed β of the retained site with maximum absolute β |
| Block-associated drivers | Signed mean β across retained sites in global KO-like profiles |

Block enrichment assigns each driver's global enrichment through a supplied driver table. TCGA–GTEx ΔNES describes differences between the two source cohorts. Block NES uses blue-positive/red-negative colors; cohort ΔNES uses red-positive/blue-negative colors.

## Data and run records

This source package includes model, evaluation and downstream analysis code, with links to released checkpoints. Cohort matrices and analysis outputs are supplied separately. Each benchmark run writes its outputs to the directory specified by `--out_dir`.

| Analysis | Required inputs |
| --- | --- |
| Training and inference | Cohort matrices, feature maps/order, normalization and split |
| Directional evaluation | Cache, split, sample metadata and Phase 4 prediction export |
| Reconstruction and ablations | Checkpoint-specific exports and evaluation masks |
| Perturbation and tissue analysis | Selected genes, sample scope, β/z-score matrices and memberships |
| Enrichment | Driver table, ranked inputs and annotation versions |

`--row_split` selects samples; `--group_mode all` pools the selected samples. Enrichment records an optional `sample_split` column as an input declaration. Record commands, sample counts, feature order, normalization and software/database versions with each run.
