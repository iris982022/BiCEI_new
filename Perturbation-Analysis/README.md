# 🎯 Perturbation analysis

[← Repository](../README.md)

`perturb_ratio_bi_v5.py` predicts editing ratios after perturbing one standardized expression feature at a time. Site-level coupling is calculated as:

```text
beta(g,j) = sum_i M(i,j) * delta_E(i,g) * delta_I(i,j)
            / sum_i M(i,j) * delta_E(i,g)^2
```

| Mode | Operation |
| --- | --- |
| `knockout` | Set the feature to −10 |
| `mean` | Set the feature to 0 |
| `z_shift --z_shift -1` | Subtract one standard deviation |

Perturbation predictions change the selected expression feature while holding the remaining model inputs fixed. Zero and a unit shift refer to the training-set standardization scale.

Use `--row_split test` for held-out analyses. `--row_split` selects samples; `--group_mode` controls how selected samples are summarized. In particular, `--group_mode all` pools the selected split and does not select the whole cohort. Record the actual split, filters and sample counts separately for each figure. Genes may be supplied through `--gene_list` or `--gene_file`. Use `merge_perturb_v5.py` to combine modes and `response_breadth.py` for the pooled 75th-percentile response summary.

See [`../Enrichment-Analysis/README.md`](../Enrichment-Analysis/README.md) for enrichment inputs.
