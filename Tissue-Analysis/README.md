# 🧩 Tissue and project analysis

[← Repository](../README.md)

`tissue_beta_figures.py` analyzes project-level beta profiles separately for TCGA disease cohorts and GTEx tissue cohorts.

The workflow selects variable expression-gene profiles, calculates Spearman similarities, applies average-linkage hierarchical clustering, and selects the cluster number by silhouette score. The manuscript figure displays two TCGA clusters and three GTEx clusters, forming 2×2 and 3×3 correlation block matrices. TCGA Blocks 1 and 4 and GTEx Blocks 1, 5 and 9 are the diagonal blocks; off-diagonal blocks describe relationships between clusters. The expected-count audit checks cluster membership, not the number of matrix blocks, and does not force clustering to return a particular partition.

The script writes module memberships, project ordering, tested silhouette scores, and figures. Archive these outputs with the original project-level beta table to document a specific displayed partition. Centroid comparisons should be interpreted in the context of gene-wise centering and the cluster definitions.

## Tissue clustering and pair analysis

```bash
python Tissue-Analysis/tissue_beta_figures.py \
  --tcga_all /path/to/tcga_project_all_E_mean_beta.tsv.gz \
  --gtex_all /path/to/gtex_project_all_E_mean_beta.tsv.gz \
  --group_col project \
  --out_dir /path/to/new_tissue_analysis
```

Use `--help` for input and plotting options. The default top-variable-gene selection is MAD, with 1,000 genes and a maximum missing fraction of 0.2. Expected cluster counts audit the supplied dataset; for other datasets, `--expected_tcga_clusters 0 --expected_gtex_clusters 0` disables this check.

## Block-centroid correlations

`block_centroid_correlations.py` consumes tissue-by-gene z-score matrices and membership tables exported above. Membership requires `group_label` and consecutive `cluster_id` values starting at 1. Each matrix tissue must occur exactly once in membership.

```bash
python Tissue-Analysis/block_centroid_correlations.py \
  --tcga_zmat /path/to/TCGA_gene_zscore_topvar1000_input_matrix.tsv.gz \
  --tcga_clusters /path/to/TCGA_auto_beta_pattern_clusters.tsv \
  --gtex_zmat /path/to/GTEx_gene_zscore_topvar1000_input_matrix.tsv.gz \
  --gtex_clusters /path/to/GTEx_auto_beta_pattern_clusters.tsv \
  --out_dir /path/to/new_centroid_analysis
```

Centroids are arithmetic means over available tissue z-scores per gene. Correlations use pairwise-complete shared genes, at least three observations and nonconstant vectors. Outputs include centroids, contributing tissue/gene counts, correlations, a figure and input hashes. Gene-wise centering and complementary cluster membership induce dependence among these correlations, particularly for two clusters.

Reproducing Figure S9A requires its original z-score matrices and memberships. Enrichment additionally requires a supplied driver table and the corresponding driver selection procedure.
