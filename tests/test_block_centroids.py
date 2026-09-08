import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

spec = importlib.util.spec_from_file_location(
    "block_centroids", Path(__file__).resolve().parents[1] / "Tissue-Analysis" / "block_centroid_correlations.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class CentroidTests(unittest.TestCase):
    def setUp(self):
        self.zmat = pd.DataFrame([[1, 2, 4], [-1, -2, -4]], index=["A", "B"], columns=["g1", "g2", "g3"])
        self.membership = pd.DataFrame({"group_label": ["B", "A"], "cluster_id": [2, 1]})

    def test_alignment_and_complementary_clusters(self):
        c, n = module.make_centroids(self.zmat, self.membership, "TCGA")
        self.assertEqual(c.index.tolist(), ["TCGA_Block1", "TCGA_Block4"])
        self.assertEqual(n.to_numpy().tolist(), [[1, 1, 1], [1, 1, 1]])
        r, counts = module.compare_centroids(c, c)
        self.assertAlmostEqual(r.iloc[0, 1], -1)
        self.assertEqual(counts.iloc[0, 1], 3)

    def test_shared_genes_and_constants(self):
        c, _ = module.make_centroids(self.zmat, self.membership, "TCGA")
        other = pd.DataFrame([[4, 2, 1, 99], [1, 1, 1, 99]],
                             columns=["g3", "g2", "g1", "extra"], index=["match", "constant"])
        r, n = module.compare_centroids(c, other)
        self.assertAlmostEqual(r.loc["TCGA_Block1", "match"], 1)
        self.assertTrue(np.isnan(r.loc["TCGA_Block1", "constant"]))
        self.assertEqual(n.loc["TCGA_Block1", "match"], 3)
        r, _ = module.compare_centroids(c, other[["g1", "g2"]])
        self.assertTrue(r.isna().all().all())

    def test_missing_values_are_not_zero(self):
        z = pd.DataFrame([[1, np.nan, 3], [3, 8, np.nan], [5, 9, 10]],
                         index=["A", "B", "C"], columns=["g1", "g2", "g3"])
        m = pd.DataFrame({"group_label": ["A", "B", "C"], "cluster_id": [1, 1, 2]})
        c, n = module.make_centroids(z, m, "TCGA")
        self.assertEqual(c.iloc[0].tolist(), [2, 8, 3])
        self.assertEqual(n.iloc[0].tolist(), [2, 1, 1])

    def test_reject_misaligned_or_duplicate_inputs(self):
        with self.assertRaises(ValueError):
            module.make_centroids(self.zmat, self.membership.iloc[:1], "TCGA")
        with self.assertRaises(ValueError):
            module.make_centroids(self.zmat, pd.concat([self.membership, self.membership]), "TCGA")
        with self.assertRaises(ValueError):
            module.make_centroids(self.zmat, self.membership.assign(cluster_id=[4, 1]), "TCGA")


if __name__ == "__main__":
    unittest.main()
