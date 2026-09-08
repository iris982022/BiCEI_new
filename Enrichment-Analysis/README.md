# 🧪 Functional enrichment

[← Repository](../README.md)

The enrichment scripts use signed-beta preranked GSEA with GO Biological Process and KEGG gene sets.

| Script | Analysis | Target-gene score |
| --- | --- | --- |
| `tcga_gtex_preranked_gsea.R` | TCGA-GTEx comparison across three perturbation modes | Signed beta of the maximum-absolute-beta site |
| `block_driver_preranked_gsea.R` | Global KO-like target enrichment assigned to block-associated drivers | Signed mean beta across retained sites |

Required R packages: `tidyverse`, `pheatmap`, `clusterProfiler`, and `org.Hs.eg.db`.

```r
install.packages(c("tidyverse", "pheatmap", "BiocManager"))
BiocManager::install(c("clusterProfiler", "org.Hs.eg.db"))
```

KEGG queries require internet access. Save `sessionInfo.txt` and database/version records with each analysis; rerunning against a different annotation release can change enrichment results.

TCGA–GTEx differences are descriptive cohort comparisons and do not isolate tumor-specific effects from tissue composition or data source. The cohort workflow uses the signed beta of the maximum-absolute-beta site, which differs from the block workflow's signed-mean aggregation.

## TCGA-GTEx analysis

```bash
Rscript Enrichment-Analysis/tcga_gtex_preranked_gsea.R \
  "$BICEI_RUN_DIR/perturbation/merged/source/ratio.source.site.long.tsv.gz" \
  "$BICEI_RUN_DIR/enrichment/tcga_gtex"
```

## Enrichment annotation of block-associated drivers

The driver table requires `source`, `cluster`, and `gene_label` columns. This workflow uses global KO-like beta profiles, performs enrichment for each expression-gene driver, and assigns results to blocks through the driver table. It does not recompute beta within each tissue cluster. With site-level input, target-gene scores are signed means across retained sites; legacy gene-level inputs require their own documented upstream aggregation.

Block NES heatmaps use red for negative values and blue for positive values, matching the displayed scales in manuscript Figure 6B and Supplementary Figures S7–S8. TCGA–GTEx delta-NES heatmaps retain the helper's default blue-negative/red-positive palette. Colors do not change NES values.

```bash
Rscript Enrichment-Analysis/block_driver_preranked_gsea.R \
  /path/to/driver_groups.tsv \
  "$BICEI_RUN_DIR/perturbation/block_drivers/knockout/perturb_ratio_knockout.full.tsv.gz" \
  "$BICEI_RUN_DIR/enrichment/block_drivers"
```

## Output and sample provenance

Each completed run writes enrichment tables, parameters, input checksums and R session information. An optional `sample_split` column may declare `train`, `val`/`validation`, `test` or `all`. A declaration is recorded but not independently verified by the enrichment script. Missing declarations remain `not_recorded_in_input`; pooling labels do not establish the split.

Heatmaps display entries passing the configured adjusted-p threshold. Grey cells are absent or filtered combinations, not zero NES; complete computed GSEA tables are retained separately. Each PDF has a `.matrix.tsv` companion containing its displayed values and order, and a `.display.tsv` file recording clustering. If sparse entries make a row/column distance non-finite, clustering is disabled for that axis and input order is retained. This changes display handling, not β rankings or GSEA scores.

The manuscript driver list and original downstream inputs must be supplied from the actual analysis. See [required analysis inputs](../docs/methods.md#data-and-run-records).
