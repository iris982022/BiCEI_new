"""Artificial integration tests; none of these outputs are manuscript results."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from threadpoolctl import threadpool_limits
from benchmark_directional_bi_v4 import (
    METHODS, block_normalize, check_splits, condition_predict,
    evaluate, finish_prediction, fit_representation,
    ridge_grid, standardize,
)
ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_fixture(root):
    cache, split, exports = (root / name for name in ('cache', 'split', 'phase_exports'))
    for path in (cache, split, exports):
        path.mkdir(parents=True)
    rng = np.random.default_rng(19)
    n, ne, ns = 260, 136, 128
    latent = rng.normal(size=(n, 5))
    xe = (latent @ rng.normal(size=(5, ne)) + rng.normal(size=(n, ne)) * .2).astype('float32')
    xa = (latent @ rng.normal(size=(5, ns)) + rng.normal(size=(n, ns)) * .2).astype('float32')
    ya = (1 / (1 + np.exp(-xa))).astype('float32')
    cov = rng.choice([0, 7, 12], size=(n, ns), p=[.1, .1, .8]).astype('float32')
    cov[240:, 0] = 0
    cov[240:242, 0] = 12  # Only two observations: ineligible for feature RMSE.
    arrays = dict(X_expr_z=xe, X_a_logit_z=xa, Y_a_ratio=ya, Y_a_cov=cov,
                  A_valid_train=(cov >= 5).astype('float32'), A_valid_eval=(cov >= 10).astype('float32'))
    for name, array in arrays.items():
        array.tofile(cache / (name + '.dat'))
    (cache / 'cache_info.json').write_text(json.dumps(dict(n=n, n_expr=ne, n_site=ns, n_cond=3)))
    cid = np.arange(n, dtype='int64') % 2
    cid[250:] = 2  # Unseen test condition, excluded from fitted one-hot levels.
    np.save(cache / 'cond_id.npy', cid)
    splits = dict(train=np.arange(220), val=np.arange(220, 240), test=np.arange(240, 260))
    for name, idx in splits.items():
        np.save(split / ('idx_' + name + '.npy'), idx)
    for filename, count in [('expr_keep.txt', ne), ('site_keep.txt', ns)]:
        (split / filename).write_text(''.join('feature_' + str(i) + '\n' for i in range(count)))
    meta = pd.DataFrame(dict(sample_id=['sample_' + str(i) for i in range(n)], cond_id=cid))
    meta.to_csv(split / 'sample_meta.tsv', sep='\t', index=False)
    te = splits['test']
    meta.iloc[te].to_csv(exports / 'eval_cache_test.sample_meta.tsv', sep='\t', index=False)
    np.savez(exports / 'phase4_joint_Alight.eval_cache_test.npz',
             ye_true=xe[te], ya_ratio_true=ya[te], ye_pred_e_from_a=xe[te] * .83,
             ya_ratio_pred_a_from_e=ya[te] * .9 + .05,
             a_valid_eval=(cov[te] >= 10).astype('float32'), idx_test=te,
             cond_id=cid[te], checkpoint_phase=np.asarray('phase4_joint_Alight'))
    return arrays, splits


def command(source, output):
    cmd = [sys.executable, str(ROOT / 'benchmark_bi_v4.py'), '--run-root', str(source),
           '--out_dir', str(output), '--synthetic-check', '--jobs', '2']
    return cmd


class NumericalTests(unittest.TestCase):
    def test_masked_ridge_matches_independent_sklearn(self):
        rng = np.random.default_rng(7)
        z, y = rng.normal(size=(50, 6)), rng.normal(size=(50, 4)) + 10
        mask = rng.random(y.shape) > .35
        mask[:, 2:] = False
        mask[0, 3] = True
        coef, intercept = ridge_grid(z, np.where(mask, y, np.nan), mask, alphas=(.1, 10), jobs=2)
        for aidx, alpha in enumerate([.1, 10]):
            for j in (0, 1, 3):
                good = mask[:, j]
                oracle = Ridge(alpha=alpha).fit(z[good], y[good, j])
                np.testing.assert_allclose(coef[aidx, :, j], oracle.coef_, atol=1e-10)
                np.testing.assert_allclose(intercept[aidx, j], oracle.intercept_, atol=1e-10)
            np.testing.assert_allclose(coef[aidx, :, 2], 0)
            self.assertAlmostEqual(intercept[aidx, 2], y[mask].mean())

    def test_dense_ridge_matches_independent_sklearn(self):
        rng = np.random.default_rng(4)
        z, y = rng.normal(size=(40, 5)), rng.normal(size=(40, 10))
        coef, intercept = ridge_grid(z, y, None, alphas=(1,))
        oracle = Ridge(alpha=1).fit(z, y)
        np.testing.assert_allclose(z @ coef[0] + intercept[0], oracle.predict(z), atol=1e-10)

    def test_invalid_targets_and_unseen_condition_fallbacks(self):
        y = np.array([[1., np.nan], [3., np.nan], [5., 30.]])
        valid = np.isfinite(y)
        np.testing.assert_allclose(condition_predict(y, valid, np.array([0, 0, 1]), np.array([0, 2])), [[2, 30], [3, 30]])

    def test_training_transforms_unchanged_by_test_or_validation(self):
        rng = np.random.default_rng(10)
        blocks = [[rng.normal(size=(160, 136)).astype('float32'),
                   rng.normal(size=(8, 136)).astype('float32'), rng.normal(size=(9, 136)).astype('float32')]]
        changed = [[blocks[0][0], blocks[0][1] * 1000, blocks[0][2] * -999]]
        with threadpool_limits(limits=2):
            z1, svd1 = fit_representation(blocks)
            z2, svd2 = fit_representation(changed)
        np.testing.assert_array_equal(svd1.components_, svd2.components_)
        np.testing.assert_array_equal(z1[0], z2[0])
        for fn in (standardize, block_normalize):
            first, params1 = fn(blocks[0])
            second, params2 = fn(changed[0])
            np.testing.assert_array_equal(first[0], second[0])
            for a, b in zip(params1, params2):
                np.testing.assert_array_equal(a, b)

    def test_overlap_and_nonfinite_predictions_rejected(self):
        with self.assertRaisesRegex(ValueError, 'overlap'):
            check_splits(dict(train=np.array([0, 1]), val=np.array([1, 2]), test=np.array([3])), 4)
        with self.assertRaisesRegex(ValueError, 'Nonfinite'):
            finish_prediction(np.array([np.nan]), True)
        np.testing.assert_array_equal(finish_prediction(np.array([-3., .5, 4.]), True), [0, .5, 1])

    def test_perfect_predictions_and_feature_eligibility(self):
        y = np.arange(16, dtype='float32').reshape(4, 4)
        mask = np.ones(y.shape, dtype=bool)
        mask[:2, 0] = False
        metrics, dist = evaluate(y, y.copy(), mask)
        self.assertEqual((metrics['r2'], metrics['rmse'], metrics['feature_n']), (1, 0, 3))
        self.assertTrue(np.isnan(dist['feature_rmse'][0]))


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temp.name)
        cls.source, cls.output = cls.root / 'source', cls.root / 'result'
        cls.arrays, cls.splits = make_fixture(cls.source)
        cls.hashes = {p: digest(p) for p in cls.source.rglob('*') if p.is_file()}
        cls.cmd = command(cls.source, cls.output)
        result = subprocess.run(cls.cmd, capture_output=True, text=True)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)
        cls.rows = pd.read_csv(cls.output / 'metrics.tsv', sep='\t')

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def test_all_configurations_and_independent_metrics(self):
        self.assertEqual(len(self.rows), 10)
        te = self.splits['test']
        for row in self.rows.to_dict('records'):
            fn = row['task'] + '_' + row['method'].replace('+', '_')
            pred = np.load(self.output / 'predictions' / (fn + '.npy'))
            editing = row['task'] == 'Editing'
            y = self.arrays['Y_a_ratio' if editing else 'X_expr_z'][te]
            mask = self.arrays['Y_a_cov'][te] >= 10 if editing else np.ones(y.shape, bool)
            truth, estimate = y[mask].astype(float), pred[mask].astype(float)
            oracle = dict(pearson=pearsonr(truth, estimate)[0], spearman=spearmanr(truth, estimate)[0],
                          mae=mean_absolute_error(truth, estimate), rmse=np.sqrt(mean_squared_error(truth, estimate)),
                          r2=r2_score(truth, estimate))
            for key, value in oracle.items():
                self.assertAlmostEqual(row[key], value, places=11, msg=fn + ':' + key)
            self.assertEqual(row['evaluation_entries'], int(mask.sum()))
            dist = np.load(self.output / 'distributions' / (fn + '.npz'))
            np.testing.assert_array_equal(dist['sample_index'], te)
            np.testing.assert_array_equal(dist['sample_count'], mask.sum(axis=1))
            np.testing.assert_array_equal(dist['feature_index'], np.arange(y.shape[1]))
            independently_summed = np.sum(np.where(mask, (y.astype(float) - pred.astype(float)) ** 2, 0), axis=1)
            np.testing.assert_allclose(dist['sample_sse'], independently_summed, rtol=1e-13, atol=1e-13)
            sample_r = np.full(len(y), np.nan)
            for i in range(len(y)):
                a, b = y[i, mask[i]].astype(float), pred[i, mask[i]].astype(float)
                if len(a) >= 3 and np.std(a) >= 1e-12 and np.std(b) >= 1e-12:
                    sample_r[i] = pearsonr(a, b)[0]
            np.testing.assert_allclose(dist['sample_r'], sample_r, atol=1e-12, equal_nan=True)
            self.assertEqual(row['sample_n'], np.isfinite(sample_r).sum())
            self.assertAlmostEqual(row['sample_r_median'], np.nanmedian(sample_r), places=11)
            eligible = mask.sum(axis=0) >= 3
            np.testing.assert_array_equal(np.isfinite(dist['feature_rmse']), eligible)
            for j in np.flatnonzero(eligible):
                oracle_rmse = np.sqrt(mean_squared_error(y[mask[:, j], j].astype(float), pred[mask[:, j], j].astype(float)))
                self.assertAlmostEqual(dist['feature_rmse'][j], oracle_rmse, places=11)
            self.assertEqual(row['feature_n'], eligible.sum())
            self.assertAlmostEqual(row['feature_rmse_median'], np.nanmedian(dist['feature_rmse']), places=11)
        completed = json.loads((self.output / 'completed.json').read_text())
        self.assertTrue(completed['synthetic_check'])
        self.assertEqual(completed['row_count'], 10)
        for path, before in self.hashes.items():
            self.assertEqual(digest(path), before)

    def test_paired_bootstrap_independently_recomputed(self):
        table = pd.read_csv(self.output / 'paired_bootstrap.tsv', sep='\t')
        te = self.splits['test']
        draws = np.random.default_rng(42).integers(0, len(te), size=(2000, len(te)))
        for row in table.to_dict('records'):
            task = row['task']
            mask = self.arrays['Y_a_cov'][te] >= 10 if task == 'Editing' else np.ones((len(te), 136), bool)
            y = self.arrays['Y_a_ratio' if task == 'Editing' else 'X_expr_z'][te].astype(float)
            def boot(method):
                p = np.load(self.output / 'predictions' / (task + '_' + method.replace('+', '_') + '.npy')).astype(float)
                sse = np.where(mask, (y - p) ** 2, 0).sum(axis=1)
                return np.sqrt(sse[draws].sum(axis=1) / mask.sum(axis=1)[draws].sum(axis=1))
            delta = boot(row['method']) - boot('BiCEI')
            self.assertAlmostEqual(row['lower_95'], np.quantile(delta, .025), places=11)
            self.assertAlmostEqual(row['upper_95'], np.quantile(delta, .975), places=11)

    def test_explicit_paths_match_run_root_interface(self):
        output = self.root / 'selected'
        cmd = [sys.executable, str(ROOT / 'benchmark_bi_v4.py'), '--cache_dir', str(self.source / 'cache'),
               '--split_dir', str(self.source / 'split'),
               '--export_npz', str(self.source / 'phase_exports/phase4_joint_Alight.eval_cache_test.npz'),
               '--test_meta', str(self.source / 'phase_exports/eval_cache_test.sample_meta.tsv'),
               '--out_dir', str(output), '--synthetic-check', '--jobs', '2']
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = pd.read_csv(output / 'metrics.tsv', sep='\t')
        for task in ('Editing', 'Expression'):
            self.assertEqual(rows[rows.task == task].method.tolist(), list(METHODS))
        for path in (output / 'predictions').glob('*.npy'):
            np.testing.assert_array_equal(np.load(path), np.load(self.output / 'predictions' / path.name))

    def test_existing_output_refused(self):
        before = digest(self.output / 'completed.json')
        result = subprocess.run(self.cmd, capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('already exists', result.stderr)
        self.assertEqual(digest(self.output / 'completed.json'), before)

    def test_alignment_errors_rejected_before_output(self):
        meta = self.source / 'phase_exports/eval_cache_test.sample_meta.tsv'
        cid = self.source / 'cache/cond_id.npy'
        valid = self.source / 'cache/A_valid_eval.dat'
        export = self.source / 'phase_exports/phase4_joint_Alight.eval_cache_test.npz'
        cases = ('metadata_order', 'condition_id', 'coverage_mask', 'export_indices', 'export_condition', 'export_mask', 'checkpoint_phase')
        for case in cases:
            with self.subTest(case=case):
                originals = {p: p.read_bytes() for p in (meta, cid, valid, export)}
                if case == 'metadata_order':
                    pd.read_csv(meta, sep='\t').iloc[::-1].to_csv(meta, sep='\t', index=False)
                elif case == 'condition_id':
                    values = np.load(cid); values[0] = 1 - values[0]; np.save(cid, values)
                elif case == 'coverage_mask':
                    values = np.fromfile(valid, dtype='float32'); values[0] = .5; values.tofile(valid)
                else:
                    with np.load(export) as data:
                        arrays = {key: data[key] for key in data.files}
                    if case == 'export_indices': arrays['idx_test'] = arrays['idx_test'][::-1]
                    if case == 'export_condition': arrays['cond_id'] = arrays['cond_id'][::-1]
                    if case == 'export_mask': arrays['a_valid_eval'][0, 0] = .5
                    if case == 'checkpoint_phase': arrays['checkpoint_phase'] = np.asarray('phase3_AfromE')
                    np.savez(export, **arrays)
                output = self.root / ('bad_' + case)
                result = subprocess.run(command(self.source, output), capture_output=True, text=True)
                for path, content in originals.items():
                    path.write_bytes(content)
                self.assertNotEqual(result.returncode, 0, result.stdout)
                self.assertFalse(output.exists(), result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main(verbosity=2)
