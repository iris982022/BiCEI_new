<h1 align="center">🧬 BiCEI</h1>

<h3 align="center">Context-Aware Transcriptome-to-Editome Coupling<br>across Cancer and Normal Tissues</h3>

<p align="center">
  <strong>Bidirectional Conditional Expression–Inosine Model</strong><br>
  <sub>Paired molecular profiles · Bidirectional prediction · In silico perturbation</sub>
</p>

<p align="center">
  <code>🐍 Python</code> &nbsp; <code>🔥 PyTorch</code> &nbsp; <code>🧫 GTEx + TCGA</code>
</p>

<p align="center">
  <a href="#study-overview">🧭 Overview</a> &nbsp;·&nbsp;
  <a href="#installation">🚀 Get started</a> &nbsp;·&nbsp;
  <a href="#directional-benchmark">📊 Benchmark</a> &nbsp;·&nbsp;
  <a href="#downstream-analysis">🔬 Analysis</a> &nbsp;·&nbsp;
  <a href="#checkpoints">📦 Weights</a>
</p>

---

**BiCEI** models the relationship between gene expression and A-to-I RNA editing across **GTEx normal tissues** and **TCGA tumors**. Conditional bidirectional cross-attention supports prediction in both directions and model-based expression perturbation.

<p align="center">
  <strong><a href="docs/methods.md">📖 Methods</a></strong> &nbsp;·&nbsp;
  <strong><a href="data/README.md">🗂️ Data preparation</a></strong> &nbsp;·&nbsp;
  <strong><a href="docs/benchmark_protocol.md">📊 Benchmark protocol</a></strong>
</p>

<a id="study-overview"></a>

## 🧭 Study overview

<p align="center">
  <img src="assets/figure1_study_overview.png" alt="BiCEI study overview: paired profiles, modeling and downstream analyses" width="940">
</p>

Paired GTEx and TCGA profiles support model training, cross-modal prediction and downstream coupling analysis.

<a id="model-architecture"></a>

## ⚙️ Model architecture

<p align="center">
  <img src="assets/figure2_bicei_framework.png" alt="BiCEI architecture and four-phase training curriculum" width="900">
</p>

BiCEI combines **modality encoders**, **conditional bidirectional cross-attention** and **prediction heads** in a four-phase training curriculum.

| Phase | Training task |
| :---: | :--- |
| **01** | Balanced masked reconstruction |
| **02** | Editing → expression prediction |
| **03** | Expression → editing prediction |
| **04** | Joint refinement and editing-ratio calibration |

[Model code](model_bi_xattn_v4.py) · [Training code](train_bi_v4.py) · [Methods](docs/methods.md)

<a id="installation"></a>

## 🚀 Get started

### 1 · Install

Use **Python 3.10+** for the main workflow and compatible **PyTorch/CUDA** for GPU training.

```bash
git clone https://github.com/iris982022/BiCEI_new.git
cd BiCEI_new
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

<details>
<summary><strong>📊 Benchmark dependencies</strong></summary>

Install the smaller benchmark dependency set:

```bash
python -m pip install -r requirements-benchmark.txt
```

See the [benchmark guide](docs/benchmark_protocol.md#numerical-reproduction) for the numerical environment.

</details>

<a id="data-and-training"></a>

### 2 · Prepare data and train

Follow the [data guide](data/README.md) to prepare the cohort matrices, metadata and feature maps. Cohort matrices are supplied separately; released weights require the original feature order, preprocessing, normalization and condition encoding.

<details>
<summary><strong>🗂️ Show data configuration and training commands</strong></summary>

```bash
export BICEI_DATA_TSV=/path/to/final_data_index.tsv
export BICEI_MAP_EXPR=/path/to/mapping_features_expr.tsv
export BICEI_MAP_EDIT=/path/to/mapping_features_edit.tsv
export BICEI_CONDITIONS_TSV=/path/to/combined_metadata.lite.tsv
export BICEI_RUN_DIR=/path/to/new_bicei_run
export BICEI_SPLIT_MODE=group_project
export BICEI_REQUIRE_MANUSCRIPT_INPUT_PROFILE=1

python build_split_and_features_v4.py
python build_cache_bi_v4.py
python train_bi_v4.py
python export_test_predictions_bi_v4.py
python export_phase_predictions_bi_v4.py
```

</details>

<a id="directional-benchmark"></a>

## 📊 Directional benchmark

**Five models · Two prediction directions · Shared test samples and scoring rules**

| Model | Basic approach |
| :--- | :--- |
| **GlobalMean** | Feature-wise training means |
| **CondMean** | Feature-wise training means within GTEx/TCGA conditions |
| **Tree16+Cond** | Shallow regression trees using 16 SVD components and condition indicators |
| **PCR16+Cond** | Ridge regression using the same 16 components and condition indicators |
| **BiCEI** | Conditional bidirectional cross-attention; final Phase 4 model |

Reference models are fitted on training data; tunable hyperparameters are selected by validation RMSE. BiCEI is evaluated using its existing Phase 4 prediction export.

<details>
<summary><strong>🔄 Run the directional benchmark</strong></summary>

```bash
python benchmark_bi_v4.py \
  --run-root /path/to/original_bicei_run \
  --jobs 2 \
  --out_dir /path/to/new_directional_benchmark
```

Use a new output directory. See the [benchmark guide](docs/benchmark_protocol.md) for input requirements, preprocessing and metric definitions. Reconstruction and ablation analyses use [benchmark_and_ablation_bi_v4.py](benchmark_and_ablation_bi_v4.py).

</details>

<a id="downstream-analysis"></a>

## 🔬 Downstream analysis

| Analysis | Explore |
| :--- | :--- |
| 🎯 [Expression perturbation](Perturbation-Analysis/README.md) | Editing responses to KO-like, set-to-mean and −1 SD expression changes |
| 🧩 [Tissue profiles](Tissue-Analysis/README.md) | Coupling profiles, clusters and tissue centroids |
| 🧪 [Functional enrichment](Enrichment-Analysis/README.md) | GO-BP and KEGG enrichment from signed-β gene rankings |

<a id="checkpoints"></a>

## 📦 Model weights

Download the **four curriculum checkpoints** from the [v1.0-manuscript release](https://github.com/iris982022/BiCEI_new/releases/tag/v1.0-manuscript) into `Model-Checkpoint/`.

> **Final BiCEI checkpoint:** `phase4_joint_Alight_best.pt`

[Checkpoint guide](Model-Checkpoint/README.md) · [Data requirements](data/README.md)

---

<p align="center">
  <a href="docs/methods.md">📖 Methods</a> &nbsp;·&nbsp;
  <a href="data/README.md">🗂️ Data</a> &nbsp;·&nbsp;
  <a href="docs/benchmark_protocol.md">📊 Benchmark</a> &nbsp;·&nbsp;
  <a href="tests/README.md">✅ Tests</a>
</p>
