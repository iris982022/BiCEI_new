#!/usr/bin/env python3
"""Directional cross-modal benchmark.

Compare GlobalMean, CondMean, Tree16+Cond, PCR16+Cond and BiCEI using
existing cache, splits and prediction exports. Reference models are fitted
on training data; BiCEI is evaluated from the supplied Phase 4 export.
See docs/benchmark_protocol.md for the workflow.
"""
import argparse
import gc
import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.linalg import eigh
from scipy.stats import spearmanr
from sklearn.decomposition import TruncatedSVD
from sklearn.tree import DecisionTreeRegressor
from threadpoolctl import threadpool_limits
from joblib import Parallel, delayed

ALPHAS = (0.01, 0.1, 1., 10., 100., 1000.)
METHODS = ('GlobalMean', 'CondMean', 'Tree16+Cond', 'PCR16+Cond', 'BiCEI')



def log(*items):
    print(time.strftime('%Y-%m-%d %H:%M:%S'), *items, flush=True)


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    return value


def save_json(path, value):
    with Path(path).open('x') as f:
        json.dump(clean(value), f, indent=2, allow_nan=False)
        f.write('\n')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def global_mean(y, valid):
    if valid is None:
        require(np.isfinite(y).all(), 'Nonfinite unmasked training target')
        return y.mean(axis=0, dtype=np.float64)
    require(valid.shape == y.shape and valid.any() and np.isfinite(y[valid]).all(),
            'Invalid training target mask or nonfinite observed training target')
    total = np.where(valid, y, 0.).sum(axis=0, dtype=np.float64)
    count = valid.sum(axis=0)
    overall = total.sum() / count.sum()
    return np.divide(total, count, out=np.full(y.shape[1], overall), where=count > 0)


def condition_predict(y, valid, ctrain, ctest):
    mean = global_mean(y, valid)
    pred = np.broadcast_to(mean, (len(ctest), len(mean))).copy()
    for c in np.unique(ctrain):
        ix = ctrain == c
        if valid is None:
            cm = y[ix].mean(axis=0, dtype=np.float64)
        else:
            v = valid[ix]
            count = v.sum(axis=0)
            total = np.where(v, y[ix], 0.).sum(axis=0, dtype=np.float64)
            cm = np.divide(total, count, out=mean.copy(), where=count > 0)
        pred[ctest == c] = cm
    return pred.astype(np.float32)


def finish_prediction(p, editing):
    require(np.isfinite(p).all(), 'Nonfinite prediction; never drop entries per method.')
    return np.clip(p, 0., 1.) if editing else p


def mse(y, p, valid=None):
    if valid is None:
        return float(np.mean((y.astype(float) - p.astype(float)) ** 2))
    require(valid.any(), 'No valid evaluation targets')
    return float(np.mean((y[valid].astype(float) - p[valid].astype(float)) ** 2))


def correlation(y, p):
    if len(y) < 3 or np.std(y) < 1e-12 or np.std(p) < 1e-12:
        return np.nan
    return float(np.corrcoef(y, p)[0, 1])


def evaluate(y, p, mask):
    require(y.shape == p.shape == mask.shape, 'Target, prediction and mask shape mismatch')
    require(np.isfinite(y[mask]).all() and np.isfinite(p).all(), 'Nonfinite evaluation value')
    a, b = y[mask].astype(float), p[mask].astype(float)
    err = a - b
    var, ms = float(np.var(a)), float(np.mean(err ** 2))
    require(var > 0, 'Pooled R2 requires nonconstant observed targets')
    pooled = dict(pearson=correlation(a, b), spearman=float(spearmanr(a, b).correlation),
                  mae=float(np.abs(err).mean()), rmse=float(np.sqrt(ms)), r2=1-ms/var,
                  target_variance=var, evaluation_entries=int(mask.sum()))
    require(np.isclose(ms, (1-pooled['r2']) * var), 'RMSE/R2 consistency check failed')
    sr = np.full(len(y), np.nan)
    fr = np.full(y.shape[1], np.nan)
    fe = np.full(y.shape[1], np.nan)
    sse, counts = np.zeros(len(y)), mask.sum(axis=1)
    for i in range(len(y)):
        aa, bb = y[i, mask[i]].astype(float), p[i, mask[i]].astype(float)
        sr[i] = correlation(aa, bb)
        sse[i] = np.sum((aa-bb) ** 2)
    # Fixed feature eligibility; predicted constants are undefined correlations.
    sy2 = sp2 = syp = centered_sse = 0.
    for j in range(y.shape[1]):
        good = mask[:, j]
        if good.sum() < 3:
            continue
        aa, bb = y[good, j].astype(float), p[good, j].astype(float)
        fe[j] = np.sqrt(np.mean((aa-bb) ** 2))
        fr[j] = correlation(aa, bb)
        ac, bc = aa-aa.mean(), bb-bb.mean()
        sy2 += ac @ ac
        sp2 += bc @ bc
        syp += ac @ bc
        centered_sse += np.sum((ac-bc) ** 2)
    pooled.update(sample_r_median=float(np.nanmedian(sr)) if np.isfinite(sr).any() else np.nan,
                  sample_n=int(np.isfinite(sr).sum()),
                  feature_rmse_median=float(np.nanmedian(fe)) if np.isfinite(fe).any() else np.nan,
                  feature_n=int(np.isfinite(fe).sum()),
                  feature_r_median=float(np.nanmedian(fr)) if np.isfinite(fr).any() else np.nan,
                  feature_r_n=int(np.isfinite(fr).sum()),
                  within_feature_centered_pearson=syp/np.sqrt(sy2*sp2) if sy2*sp2 > 1e-20 else np.nan,
                  within_feature_centered_r2=1-centered_sse/sy2 if sy2 > 0 else np.nan)
    return pooled, dict(sample_r=sr, feature_rmse=fe, feature_r=fr,
                        sample_sse=sse, sample_count=counts)


def ridge_grid(z, y, valid, alphas=ALPHAS, jobs=4):
    """Observed-target ridge; eigendecomposition reused for the alpha grid."""
    z = np.asarray(z, dtype=np.float64)
    alpha = np.asarray(alphas, dtype=float)
    p, q = z.shape[1], y.shape[1]
    fallback = global_mean(y, valid)
    if valid is None:
        zm, ym = z.mean(axis=0), y.mean(axis=0, dtype=np.float64)
        zc = z-zm
        vals, vecs = eigh(zc.T @ zc, check_finite=False)
        vals = np.maximum(vals, 0.)
        rhs = vecs.T @ (zc.T @ y.astype(float))
        coefs = np.stack([vecs @ (rhs/(vals+a)[:, None]) for a in alpha])
        intercepts = np.stack([ym-zm @ c for c in coefs])
        return coefs, intercepts

    def one(j):
        good = valid[:, j]
        if good.sum() == 0:
            return np.zeros((len(alpha), p)), np.full(len(alpha), fallback[j])
        zj, yj = z[good], y[good, j].astype(float)
        zm, ym = zj.mean(axis=0), yj.mean()
        zc = zj-zm
        vals, vecs = eigh(zc.T @ zc, check_finite=False)
        vals = np.maximum(vals, 0.)
        rhs = vecs.T @ (zc.T @ (yj-ym))
        coef = ((rhs[None, :] / (vals[None, :]+alpha[:, None])) @ vecs.T)
        return coef, ym - coef @ zm
    with threadpool_limits(limits=1):
        fitted = Parallel(n_jobs=jobs, prefer='threads')(delayed(one)(j) for j in range(q))
    return (np.stack([v[0] for v in fitted], axis=2),
            np.stack([v[1] for v in fitted], axis=1))


def standardize(arrays):
    mean = arrays[0].mean(axis=0, dtype=np.float64)
    scale = arrays[0].std(axis=0, dtype=np.float64)
    scale[scale < 1e-10] = 1.
    return [(x-mean)/scale for x in arrays], (mean, scale)


def block_normalize(arrays):
    mean = arrays[0].mean(axis=0, dtype=np.float64).astype(np.float32)
    centered = [np.asarray(x, dtype=np.float32)-mean for x in arrays]
    scale = np.sqrt(np.sum(centered[0].astype(float) ** 2)/len(centered[0]))
    if scale < 1e-10:
        scale = 1.
    return [(x/scale).astype(np.float32) for x in centered], (mean, float(scale))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_splits(splits, n):
    for name, ix in splits.items():
        require(ix.ndim == 1 and ix.dtype.kind in 'iu' and len(ix) > 0,
                name + ': split must be a nonempty integer vector')
        require(len(np.unique(ix)) == len(ix) and ix.min() >= 0 and ix.max() < n,
                name + ': duplicate or out-of-range sample index')
    for a, b in [('train', 'val'), ('train', 'test'), ('val', 'test')]:
        require(not np.intersect1d(splits[a], splits[b]).size, a + ' and ' + b + ' splits overlap')


def fit_representation(blocks):
    """Train-center and block-normalize, then fit the same 128-PC basis for all prefixes."""
    norm = [block_normalize(block)[0] for block in blocks]
    x = [np.concatenate([block[i] for block in norm], axis=1) for i in range(3)]
    require(min(x[0].shape) >= 128, 'The locked SVD128 protocol requires at least 128 training samples and input features')
    svd = TruncatedSVD(n_components=128, random_state=42)
    z = [svd.fit_transform(x[0]), svd.transform(x[1]), svd.transform(x[2])]
    require(z[0].shape[1] == 128, 'SVD128 was unexpectedly truncated')
    return z, svd


def resolve_paths(args):
    root = Path(args.run_root).resolve() if args.run_root else None
    defaults = dict(cache_dir='cache', split_dir='split',
                    export_npz='phase_exports/phase4_joint_Alight.eval_cache_test.npz',
                    test_meta='phase_exports/eval_cache_test.sample_meta.tsv')
    paths = {}
    for key, default in defaults.items():
        explicit = getattr(args, key, None)
        require(bool(explicit) or root is not None, 'Supply --run-root or --' + key)
        paths[key] = Path(explicit).resolve() if explicit else root / default
        require(paths[key].exists(), 'Missing input: ' + str(paths[key]))
    out = Path(args.out_dir).resolve()
    protected = [paths['cache_dir'], paths['split_dir'], paths['export_npz'].parent,
                 paths['test_meta'].parent]
    if root is not None:
        protected.append(root)
    require(not any(out == p or p in out.parents for p in protected),
            'Use a separate output directory outside the source run, cache, splits and exports')
    require(not out.exists(), 'Output directory already exists; refusing to overwrite earlier results')
    return paths, out


def run(args):
    paths, out = resolve_paths(args)
    cache, split = paths['cache_dir'], paths['split_dir']
    methods = METHODS
    script = Path(__file__).read_bytes()
    ci = json.loads((cache/'cache_info.json').read_text())
    n, ne, ns = (int(ci[k]) for k in ['n', 'n_expr', 'n_site'])
    if not args.synthetic_check:
        require((n, ne, ns) == (19690, 12000, 6470), 'Unexpected manuscript cache dimensions: ' + str((n, ne, ns)))
    input_files = [cache/'cache_info.json', cache/'cond_id.npy', split/'sample_meta.tsv',
                   paths['test_meta'],
                   paths['export_npz']]
    def mm(name, width):
        path = cache/(name+'.dat')
        require(path.stat().st_size == n*width*4, 'Unexpected float32 cache size: ' + str(path))
        input_files.append(path)
        return np.memmap(path, dtype='float32', mode='r', shape=(n, width))
    xe, xa = mm('X_expr_z', ne), mm('X_a_logit_z', ns)
    ya, atr, aev, cov = (mm(k, ns) for k in ['Y_a_ratio', 'A_valid_train', 'A_valid_eval', 'Y_a_cov'])
    splits = {k: np.load(split/('idx_'+k+'.npy'), allow_pickle=False) for k in ['train', 'val', 'test']}
    input_files += [split/('idx_'+k+'.npy') for k in splits]
    for filename, width in [('expr_keep.txt', ne), ('site_keep.txt', ns)]:
        path = split/filename
        ids = pd.read_csv(path, header=None)[0]
        require(len(ids) == width and ids.notna().all() and not ids.duplicated().any(), 'Invalid feature IDs: ' + filename)
        input_files.append(path)
    check_splits(splits, n)
    tr, va, te = [splits[k] for k in ['train', 'val', 'test']]
    if not args.synthetic_check:
        require((len(tr), len(va), len(te)) == (15767, 913, 3010), 'Unexpected manuscript split counts')
    require(len(tr) >= 128, 'Too few training rows for the locked SVD128 protocol')
    for ix in splits.values():
        require(np.isfinite(cov[ix]).all() and np.all(cov[ix] >= 0), 'Nonfinite or negative coverage')
        require(np.array_equal(atr[ix], (cov[ix] >= 5).astype(np.float32)), 'Training validity must equal coverage >= 5')
        require(np.array_equal(aev[ix], (cov[ix] >= 10).astype(np.float32)), 'Evaluation validity must equal coverage >= 10')
    meta = pd.read_csv(split/'sample_meta.tsv', sep='\t')
    test_meta = pd.read_csv(paths['test_meta'], sep='\t')
    require(len(meta) == n and len(test_meta) == len(te), 'Metadata row count mismatch')
    idcols = [k for k in ['sample_id', 'sample_name'] if k in meta and k in test_meta]
    require(bool(idcols), 'Missing common sample identifier column')
    for k in idcols:
        require(meta[k].notna().all() and not meta[k].astype(str).duplicated().any(), 'Missing or duplicated sample IDs')
        require(np.array_equal(meta.iloc[te][k].astype(str), test_meta[k].astype(str)), 'Test metadata order mismatch: ' + k)
    cid = np.load(cache/'cond_id.npy', allow_pickle=False)
    require(cid.shape == (n,) and cid.dtype.kind in 'iu', 'Condition IDs must be an integer vector matching the cache')
    require(cid.min() >= 0 and cid.max() < int(ci['n_cond']), 'Condition ID out of bounds')
    if 'cond_id' in meta:
        require(np.array_equal(cid, meta.cond_id.to_numpy()), 'Cached and metadata condition IDs differ')
    if 'cond_id' in test_meta:
        require(np.array_equal(cid[te], test_meta.cond_id.to_numpy()), 'Test metadata condition IDs differ')
    levels = np.unique(cid[tr])
    cond = [(cid[ix, None] == levels).astype(np.float32) for ix in [tr, va, te]]
    audit = dict(cache_info=ci, split_counts={k: len(v) for k, v in splits.items()},
                 condition_counts={k: dict(zip(*np.unique(cid[v], return_counts=True))) for k, v in splits.items()},
                 test_sample_ids=test_meta[idcols[0]].astype(str).tolist(),
                 input_sha256={}, versions=dict(python=platform.python_version(), numpy=np.__version__,
                     scipy=scipy.__version__, sklearn=sklearn.__version__, pandas=pd.__version__))
    log('Hashing read-only input files')
    for path in input_files:
        audit['input_sha256'][str(path)] = sha(path)
    stat_before = {str(p): (p.stat().st_size, p.stat().st_mtime_ns) for p in input_files}
    exported = np.load(paths['export_npz'], allow_pickle=False)
    required_keys = ('ya_ratio_true', 'ya_ratio_pred_a_from_e', 'a_valid_eval',
                     'ye_true', 'ye_pred_e_from_a')
    require(all(k in exported for k in required_keys), 'Directional BiCEI export is missing required arrays')
    for key, truth in [('ya_ratio_true', ya[te]), ('ye_true', xe[te])]:
        require(np.array_equal(exported[key], truth), 'Exported target/order mismatch: ' + key)
    require(np.array_equal(exported['a_valid_eval'], aev[te]), 'Exported editing validity mismatch')
    if 'idx_test' in exported:
        require(np.array_equal(exported['idx_test'], te), 'Exported test indices mismatch')
    if 'cond_id' in exported:
        require(np.array_equal(exported['cond_id'], cid[te]), 'Exported condition IDs mismatch')
    phases = {}
    for key in ('checkpoint_phase', 'final_ckpt_phase'):
        if key in exported:
            phase = str(np.asarray(exported[key]).item())
            require(phase in ('phase4_joint_Alight', 'phase4_joint_Alight.pt'),
                    'Expected Phase 4 directional export, found ' + phase)
            phases[key] = phase
    for key, shape in [('ya_ratio_pred_a_from_e', (len(te), ns)),
                       ('ye_pred_e_from_a', (len(te), ne))]:
        p = exported[key]
        require(p.shape == shape and np.isfinite(p).all(), 'Invalid prediction shape or nonfinite entries: ' + key)
        if key == 'ya_ratio_pred_a_from_e':
            require(np.all((p >= 0) & (p <= 1)), 'BiCEI editing predictions must be probabilities in [0, 1]')
    audit['export_alignment'] = dict(exact_targets=True, exact_validity=True,
        index_field_present='idx_test' in exported, condition_field_present='cond_id' in exported,
        phase_fields=phases, phase_field_present=bool(phases))
    audit['protocol'] = dict(editing_input='expression plus binary validity; condition ID',
        expression_input='standardized editing only; condition ID; no extra validity vector',
        means='training target means, optionally grouped by cached condition ID; no sample validity predictor',
        training_validity_threshold=5, evaluation_validity_threshold=10,
        svd_components=128, condition_levels_fit_on='training only', bootstrap_draws=2000)
    out.mkdir(parents=True, exist_ok=False)
    for folder in ('predictions', 'selections', 'distributions'):
        (out / folder).mkdir()
    (out / 'runner_snapshot.py').write_bytes(script)
    for filename in ('expr_keep.txt', 'site_keep.txt'):
        (out / filename).write_bytes((split / filename).read_bytes())
    save_json(out/'run_started.json', dict(time=time.strftime('%Y-%m-%dT%H:%M:%S'),
        script_sha256=hashlib.sha256(script).hexdigest(), main_methods=methods,
        alphas=ALPHAS, tree_depths=(2, 4), tree_min_samples_leaf=20, svd_components=128,
        seed=42, cpu_jobs=args.jobs, synthetic_check=args.synthetic_check))
    save_json(out/'audit_before.json', audit)
    all_rows, bootstrap = [], []

    for editing, task in [(True, 'Editing'), (False, 'Expression')]:
        log('START', task)
        if editing:
            yall, vtr, vv, mask = ya, atr[tr] > 0, aev[va] > 0, aev[te] > 0
            blocks = [[xe[ix] for ix in [tr, va, te]], [atr[tr], aev[va], aev[te]]]
            truth_key, pred_key = 'ya_ratio_true', 'ya_ratio_pred_a_from_e'
            require(np.array_equal(mask, exported['a_valid_eval'] > 0), 'Editing evaluation mask mismatch')
            if not args.synthetic_check:
                require(int(mask.sum()) == 1654777, 'Unexpected manuscript editing evaluation count')
        else:
            yall, vtr, vv, mask = xe, None, None, np.ones((len(te), ne), dtype=bool)
            blocks = [[xa[ix] for ix in [tr, va, te]]]
            truth_key, pred_key = 'ye_true', 'ye_pred_e_from_a'
        ytr, yv, yt = [np.asarray(yall[ix]) for ix in [tr, va, te]]
        require(np.array_equal(yt, exported[truth_key]), 'Exported target/order mismatch: ' + truth_key)
        require(all(np.isfinite(x).all() for block in blocks for x in block), 'Nonfinite predictor input')
        task_rows, task_dist = [], {}

        def record(name, prediction, group='main'):
            p = finish_prediction(prediction, editing) if name != 'BiCEI' else prediction
            p = np.asarray(p, dtype=np.float32)
            metrics, dist = evaluate(yt, p, mask)
            fn = name.replace('+', '_').replace('/', '_')
            np.save(out/'predictions'/(task+'_'+fn+'.npy'), p.astype(np.float32), allow_pickle=False)
            np.savez_compressed(out/'distributions'/(task+'_'+fn+'.npz'), **dist,
                                sample_index=te, feature_index=np.arange(yt.shape[1]))
            row = dict(task=task, method=name, group=group, **metrics)
            task_rows.append(row)
            task_dist[name] = dist
            log('TEST_RESULT', json.dumps(clean(row), allow_nan=False))
            # Individual immutable result permits recovery from later failures.
            save_json(out/(task+'_'+fn+'.json'), row)

        record('GlobalMean', np.broadcast_to(global_mean(ytr, vtr), yt.shape))
        record('CondMean', condition_predict(ytr, vtr, cid[tr], cid[te]))

        def learn(block_list):
            group = 'main'
            log('Fit training-only SVD128', task)
            z, svd = fit_representation(block_list)

            def select_ridge(name, features, extra_candidates=None):
                candidates = []
                best = None
                for description, f in (extra_candidates if extra_candidates is not None else [({}, features)]):
                    fs, _ = standardize(f)
                    coefs, intercepts = ridge_grid(fs[0], ytr, vtr, jobs=args.jobs)
                    for ai, alpha in enumerate(ALPHAS):
                        pval = finish_prediction(fs[1] @ coefs[ai] + intercepts[ai], editing)
                        score = np.sqrt(mse(yv, pval, vv))
                        cand = dict(**description, alpha=alpha, validation_rmse=float(score))
                        candidates.append(cand)
                        if best is None or score < best[0]:
                            best = (score, cand, fs[2], coefs[ai].copy(), intercepts[ai].copy())
                        del pval
                    del coefs, intercepts
                log('LOCKED', task, name, best[1])
                save_json(out/'selections'/(task+'_'+name+'.json'), dict(selected=best[1], candidates=candidates))
                prediction = best[2] @ best[3] + best[4]
                record(name, prediction, group)

            features = [np.concatenate([zz[:, :16], cc], axis=1) for zz, cc in zip(z, cond)]
            select_ridge('PCR16+Cond', features)

            features = [np.concatenate([zz[:, :16], cc], axis=1) for zz, cc in zip(z, cond)]
            fallback = global_mean(ytr, vtr)
            def fit_one(j, depth):
                good = np.ones(len(ytr), dtype=bool) if vtr is None else vtr[:, j]
                if good.sum() < 2: return float(fallback[j])
                return DecisionTreeRegressor(max_depth=depth, min_samples_leaf=20, random_state=42).fit(features[0][good], ytr[good, j])
            def predict(models, x):
                return np.column_stack([np.full(len(x), m) if isinstance(m, float) else m.predict(x) for m in models]).astype(np.float32)
            best, candidates = None, []
            for depth in [2, 4]:
                log('TREE_FIT', task, depth)
                models = Parallel(n_jobs=args.jobs, prefer='threads')(delayed(fit_one)(j, depth) for j in range(ytr.shape[1]))
                pv = finish_prediction(predict(models, features[1]), editing)
                score = float(np.sqrt(mse(yv, pv, vv)))
                cand = dict(depth=depth, min_samples_leaf=20, input_pcs=16, validation_rmse=score)
                candidates.append(cand)
                if best is None or score < best[0]: best = (score, cand, models)
                log('TREE_VALIDATION', task, cand)
            name = 'Tree16+Cond'
            save_json(out/'selections'/(task+'_'+name+'.json'), dict(selected=best[1], candidates=candidates))
            record(name, predict(best[2], features[2]), group)
            del z, svd, models, best, features
            gc.collect()

        learn(blocks)
        record('BiCEI', exported[pred_key])
        task_rows.sort(key=lambda row: methods.index(row['method']))
        # Same bootstrap sample draws for every method; intervals describe this test set.
        rng = np.random.default_rng(42)
        draws = rng.integers(0, len(te), size=(2000, len(te)))
        full = task_dist['BiCEI']
        denom = full['sample_count'][draws].sum(axis=1)
        full_rmse = np.sqrt(full['sample_sse'][draws].sum(axis=1)/denom)
        for row in task_rows:
            name = row['method']
            require(np.array_equal(task_dist[name]['sample_count'], full['sample_count']), 'Methods have different evaluation counts')
            br = np.sqrt(task_dist[name]['sample_sse'][draws].sum(axis=1)/denom)
            delta = br-full_rmse
            bootstrap.append(dict(task=task, method=name,
                 baseline_minus_BiCEI_rmse=row['rmse']-next(r['rmse'] for r in task_rows if r['method']=='BiCEI'),
                 lower_95=float(np.quantile(delta, .025)), upper_95=float(np.quantile(delta, .975))))
        save_json(out/(task+'_completed.json'), task_rows)
        all_rows.extend(task_rows)
        del ytr, yv, yt, vtr, vv, mask, blocks, task_dist, draws
        gc.collect()
    exported.close()
    for p in input_files:
        require(stat_before[str(p)] == (p.stat().st_size, p.stat().st_mtime_ns) and sha(p) == audit['input_sha256'][str(p)], 'Input changed during run: ' + str(p))
    pd.DataFrame(all_rows).to_csv(out/'metrics.tsv', sep='\t', index=False)
    pd.DataFrame(bootstrap).to_csv(out/'paired_bootstrap.tsv', sep='\t', index=False)
    save_json(out/'results.json', all_rows)
    save_json(out/'completed.json', dict(status='complete', original_inputs_unchanged=True,
              runner_sha256=hashlib.sha256(script).hexdigest(), methods=methods, row_count=len(all_rows), synthetic_check=args.synthetic_check))
    log('FAIR_BENCHMARK_COMPLETE', out)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-root', '--root', dest='run_root', help='Original run containing cache/, split/ and phase_exports/')
    for name in ('cache_dir', 'split_dir', 'export_npz', 'test_meta'):
        parser.add_argument('--' + name, help='Explicit input path, overriding --run-root defaults')
    parser.add_argument('--out_dir', '--out', dest='out_dir', required=True, help='New output directory outside all source directories')
    parser.add_argument('--jobs', type=int, default=2, help='CPU threads/workers (1-16; default 2)')
    parser.add_argument('--synthetic-check', action='store_true', help='Artificial-data integration test only; marks all outputs as synthetic and relaxes manuscript dataset size checks')
    args = parser.parse_args(argv)
    if not 1 <= args.jobs <= 16:
        parser.error('--jobs must be between 1 and 16')
    with threadpool_limits(limits=args.jobs):
        run(args)


if __name__ == '__main__':
    main()
