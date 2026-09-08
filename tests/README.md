# ✅ Tests

[Repository](../README.md)

Run from the repository root:

```bash
python -m unittest discover -s tests -v
Rscript tests/test_enrichment_helpers.R
```

The Python tests cover evaluation masks, sample alignment, finite predictions, metric calculations, directional benchmark fitting and centroid calculations. Benchmark tests use synthetic fixtures and compare outputs with independent numerical calculations. R tests cover enrichment heatmaps, labels and sample-split declarations.

For analysis inputs, see the [methods guide](../docs/methods.md#data-and-run-records).
