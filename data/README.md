# 🗂️ Input data

[← Repository](../README.md)

The cohort matrices are not stored in this repository. The manuscript input was prevalence-filtered before splitting; `build_split_and_features_v4.py` selects 12,000 expression features using the training partition.

| File | Required fields |
| --- | --- |
| `final_data_index.tsv` | `sample_id`, `sample_name`, `expr<integer>`, `edi<integer>_A`, and `edi<integer>_B` columns |
| `mapping_features_expr.tsv` | `feature_id`, `gene_name` |
| `mapping_features_edit.tsv` | `feature_id`, `gene_name` |
| `combined_metadata.lite.tsv` | `input_id`, `source`; retained metadata: `project`, `sample_type`, `tissue`, `tumor_or_disease` |

The manuscript condition identifier has two observed source/status values, `GTEx/normal` and `TCGA/tumor`. Supplied project, tissue, and sample-type columns remain available for project-grouped splitting and downstream stratified analyses but do not create additional condition classes.

Validate the metadata schema using the synthetic [`example_context_metadata.tsv`](example_context_metadata.tsv):

```bash
python data/validate_context_metadata.py \
  --metadata_tsv data/example_context_metadata.tsv
```

Validate the processed matrix against [`manuscript_preprocessing_contract.json`](manuscript_preprocessing_contract.json):

```bash
python data/validate_preprocessed_input.py \
  --data_tsv "$BICEI_DATA_TSV" \
  --out_json "$BICEI_RUN_DIR/preprocessing_input_audit.json"
```
