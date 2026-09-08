"""Training-only SVD and uniform kNN regression for directional prediction.

No metadata predictors are added. Editing-to-expression callers concatenate
editing logits and training-coverage validity indicators before fitting SVD.
"""
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors

DEFAULT_K_GRID = (5, 10, 20, 50, 100, 200)


def binary_mask(values, shape, name="mask"):
    values = np.asarray(values)
    if values.shape != shape or not np.isfinite(values).all() or not np.isin(values, [0, 1]).all():
        raise ValueError(f"{name} must be a finite binary array with shape {shape}.")
    return values > 0


def predict_neighbor_means(indices, k, targets, valid=None, chunk_size=512):
    """Average observed neighbor targets, with feature/global training fallback.

    Returns float32 predictions and the number of fallback predictions across
    ALL query/target positions, including positions ineligible for evaluation.
    """
    targets = np.asarray(targets)
    indices = np.asarray(indices)
    if targets.ndim != 2 or not targets.size:
        raise ValueError("Training targets must be a nonempty two-dimensional matrix.")
    if indices.ndim != 2 or indices.dtype.kind not in "iu" or not indices.size:
        raise ValueError("Neighbor indices must be a nonempty integer matrix.")
    if not isinstance(k, (int, np.integer)) or not 1 <= k <= indices.shape[1] or chunk_size < 1:
        raise ValueError("Invalid neighbor count or target chunk size.")
    used = indices[:, :k]
    if used.min() < 0 or used.max() >= len(targets):
        raise ValueError("Neighbor index outside training rows.")
    if np.any(np.diff(np.sort(used, axis=1), axis=1) == 0):
        raise ValueError("Repeated training neighbor within a query row.")
    if valid is not None:
        valid = binary_mask(valid, targets.shape, "training validity")
        if not valid.any() or not np.isfinite(targets[valid]).all():
            raise ValueError("Observed training targets must be finite and nonempty.")
    elif not np.isfinite(targets).all():
        raise ValueError("Unmasked training targets must be finite.")
    nq, nt = len(indices), targets.shape[1]
    weights = csr_matrix((np.ones(nq * k), used.ravel(), np.arange(nq + 1) * k),
                         shape=(nq, len(targets)))
    output = np.empty((nq, nt), dtype=np.float32)
    fallbacks = 0
    for lo in range(0, nt, chunk_size):
        hi = min(lo + chunk_size, nt)
        yy = targets[:, lo:hi].astype(float)
        if valid is None:
            output[:, lo:hi] = (weights @ yy) / k
        else:
            good = valid[:, lo:hi]
            yy = np.where(good, yy, 0.)
            count, total = good.sum(axis=0), yy.sum(axis=0)
            fallback_all = float(targets[valid].astype(float).mean()) if np.any(count == 0) else 0.
            fallback = np.divide(total, count, out=np.full(hi - lo, fallback_all), where=count > 0)
            den, num = weights @ good.astype(float), weights @ yy
            fallbacks += int((den == 0).sum())
            output[:, lo:hi] = np.divide(num, den,
                out=np.broadcast_to(fallback, num.shape).copy(), where=den > 0)
    if not np.isfinite(output).all():
        raise ValueError("kNN produced a non-finite prediction.")
    return output, fallbacks


class SVDKNNRegressor:
    """Fit representation on training rows; choose k using validation RMSE only."""
    def __init__(self, n_components=64, k_grid=DEFAULT_K_GRID, random_state=42):
        self.n_components = n_components
        self.k_grid = tuple(sorted(set(k_grid)))
        self.random_state = random_state

    def fit(self, x_train, y_train, valid_train=None):
        x_train = np.asarray(x_train, dtype=np.float32)
        y_train = np.asarray(y_train, dtype=np.float32)
        if x_train.ndim != 2 or not np.isfinite(x_train).all():
            raise ValueError("SVD inputs must be a finite two-dimensional matrix.")
        if y_train.ndim != 2 or len(y_train) != len(x_train) or not y_train.size:
            raise ValueError("Training inputs and targets must have matching nonempty rows.")
        if not isinstance(self.n_components, int) or not 1 <= self.n_components <= min(x_train.shape):
            raise ValueError("SVD component count exceeds training matrix dimensions.")
        if not self.k_grid or any(not isinstance(k, (int, np.integer)) or k < 1 for k in self.k_grid):
            raise ValueError("k grid must contain positive integers.")
        if max(self.k_grid) > len(x_train):
            raise ValueError("k grid exceeds the number of training samples; do not silently truncate it.")
        self.valid_ = None if valid_train is None else binary_mask(valid_train, y_train.shape, "training validity")
        selected = y_train if self.valid_ is None else y_train[self.valid_]
        if not selected.size or not np.isfinite(selected).all():
            raise ValueError("Observed training targets must be finite and nonempty.")
        self.y_ = y_train
        self.svd_ = TruncatedSVD(n_components=self.n_components, random_state=self.random_state)
        z_train = self.svd_.fit_transform(x_train).astype(np.float32)
        self.nn_ = NearestNeighbors(n_neighbors=max(self.k_grid), algorithm="brute",
                                   metric="euclidean", n_jobs=1).fit(z_train)
        self.k_ = None
        return self

    def _transform(self, x):
        x = np.asarray(x, dtype=np.float32)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError("Query inputs must be finite two-dimensional arrays.")
        return self.svd_.transform(x).astype(np.float32)

    def select_k(self, x_validation, y_validation, valid_validation=None):
        """No test targets are accepted by this method. Ascending k breaks ties."""
        y_validation = np.asarray(y_validation)
        shape = (len(x_validation), self.y_.shape[1])
        if y_validation.shape != shape:
            raise ValueError("Validation inputs and targets have incompatible shapes.")
        mask = np.ones(shape, dtype=bool) if valid_validation is None else binary_mask(valid_validation, shape)
        if not mask.any() or not np.isfinite(y_validation[mask]).all():
            raise ValueError("Eligible validation targets must be finite and nonempty.")
        neighbors = self.nn_.kneighbors(self._transform(x_validation), return_distance=False)
        self.validation_scores_ = []
        best = None
        for k in self.k_grid:
            prediction, _ = predict_neighbor_means(neighbors, k, self.y_, self.valid_)
            errors = y_validation[mask].astype(float) - prediction[mask].astype(float)
            rmse = float(np.sqrt(np.mean(errors ** 2)))
            self.validation_scores_.append({"k": int(k), "validation_rmse": rmse})
            if best is None or rmse < best[0]:
                best = (rmse, k)
        self.validation_rmse_, self.k_ = best
        return self

    def predict(self, x):
        if self.k_ is None:
            raise ValueError("Select k on the validation set before predicting test targets.")
        neighbors = self.nn_.kneighbors(self._transform(x), n_neighbors=self.k_, return_distance=False)
        prediction, self.fallback_predictions_all_entries_ = predict_neighbor_means(
            neighbors, self.k_, self.y_, self.valid_)
        return prediction

    def selection_record(self):
        if self.k_ is None:
            raise ValueError("k has not been selected.")
        return {"svd_components": self.n_components, "random_state": self.random_state,
                "k_grid": list(self.k_grid), "selection": "validation_global_RMSE",
                "metric": "euclidean", "weights": "uniform", "algorithm": "brute",
                "k": int(self.k_), "validation_rmse": self.validation_rmse_,
                "validation_scores": self.validation_scores_}
