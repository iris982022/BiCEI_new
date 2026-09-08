# 📊 Directional benchmark

[Repository](../README.md) · [Methods overview](methods.md)

## Run

The benchmark compares **GlobalMean**, **CondMean**, **Tree16+Cond**, **PCR16+Cond** and **BiCEI** in both prediction directions. Reference models are fitted using training data and evaluated alongside the existing Phase 4 BiCEI prediction export.

```bash
python benchmark_bi_v4.py \
  --run-root /path/to/original_run \
  --jobs 2 \
  --out_dir /path/to/new_directional_benchmark
```

Use a new output directory. For a custom file layout, replace `--run-root` with `--cache_dir`, `--split_dir`, `--export_npz` and `--test_meta`; see `python benchmark_bi_v4.py --help`.

The study uses 15,767 training, 913 validation and 3,010 test samples, with 12,000 expression genes and 6,470 editing sites. The [methods overview](methods.md#input-and-evaluation-definitions) summarizes the prediction tasks.

## Models and fitting

| Model | Method |
| --- | --- |
| **GlobalMean** | Feature-wise means over eligible training targets |
| **CondMean** | Feature-wise training means within the GTEx/TCGA condition, with global feature-mean fallback |
| **Tree16+Cond** | Separate regression tree per target; 16 SVD scores and condition indicators; minimum 20 samples per leaf; seed 42 |
| **PCR16+Cond** | Target-specific ridge regression on training-standardized SVD scores and condition indicators, with unpenalized intercepts |
| **BiCEI** | Existing selected Phase 4 checkpoint and its directional prediction export |

For the feature-based references, each predictor block is centered by its training feature mean and divided by its training root mean squared row norm. A 128-component truncated SVD is fitted on training rows (seed 42), and the first 16 scores are retained. Training-fitted one-hot condition indicators are appended afterward.

**Validation selection:** PCR16+Cond uses α ∈ {0.01, 0.1, 1, 10, 100, 1000}; Tree16+Cond uses maximum depth ∈ {2, 4}. Pooled validation RMSE selects the settings, with ties resolved by grid order. Transformations and regressors use training rows only and are not refitted on validation data. Editing reference predictions are clipped to [0, 1]; expression predictions are not clipped.

## Performance evaluation

| Summary | Definition |
| --- | --- |
| Pooled metrics | Pearson, Spearman, R², MAE and RMSE over the same eligible test entries for every model |
| Per-sample correlation | Pearson correlation across eligible features within each sample |
| Per-feature error | RMSE across eligible samples for each editing site or expression gene |

Per-sample correlations and per-feature RMSE require at least three eligible observations; undefined correlations remain missing. Editing evaluation uses the shared observation mask, and expression evaluation uses all entries, as defined in [Methods](methods.md#reference-models).

Paired bootstrap intervals use 2,000 test-sample resamples (seed 42) and the 2.5th/97.5th percentiles of baseline-minus-BiCEI RMSE differences. Positive differences favor BiCEI; intervals condition on the fitted models and resample individual samples.

## Output and plotting

Each completed run writes pooled metrics, sample/feature distributions, predictions and validation-selection records to the chosen output directory. To plot that run:

```bash
python plot_directional_benchmark.py \
  --results /path/to/new_directional_benchmark \
  --out_dir /path/to/new_plots
```

The plot reads saved metrics and distributions. Default focused RMSE axes annotate points above the displayed limits; `--full-range` shows all finite observations. Statistics and medians use the full eligible data.

## Numerical reproduction

Use [requirements-benchmark.txt](../requirements-benchmark.txt) for benchmark dependencies. [requirements-benchmark-reproduction.txt](../requirements-benchmark-reproduction.txt) records the numerical versions used with Python 3.9.13. Neural training dependencies are in [requirements.txt](../requirements.txt).

Running the benchmark requires the compatible cache, feature order, split, condition IDs, sample metadata and Phase 4 export.
