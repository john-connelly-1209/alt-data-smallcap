"""Linear model wrappers with self-contained inner time-series CV (Session 2).

Each wrapper exposes the README interface:
    .fit(X_train, y_train, months=...)   -> tunes its hyperparameter(s) via an
                                            inner expanding-window CV, then refits
                                            on the full training window
    .predict(X_test)                     -> predicted ranks (continuous)

The optional ``months`` argument to ``fit`` is an integer month id per training
row. It is what makes the inner CV *time-series* aware: folds are split by month
with a purge gap, and the tuning objective is the mean per-month rank IC on the
held-out validation months (the metric we ultimately care about), not MSE.

Inner CV protocol (README): 3 expanding sub-folds inside the training window,
each with a 1-month purge between train and validation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import ElasticNet, Lasso, Ridge

INNER_FOLDS = 3
INNER_VAL_LEN = 3   # months per inner validation fold
INNER_PURGE = 1     # months dropped between inner train and validation


def _ic(pred: np.ndarray, y: np.ndarray, months: np.ndarray) -> float:
    """Mean per-month Spearman rank IC between predictions and targets."""
    ics = []
    for m in np.unique(months):
        mask = months == m
        if mask.sum() < 5:
            continue
        c = spearmanr(pred[mask], y[mask]).correlation
        if not np.isnan(c):
            ics.append(c)
    return float(np.mean(ics)) if ics else np.nan


def _inner_fold_months(months: np.ndarray):
    """Yield (train_months, val_months) for the 3 expanding purged inner folds.

    Shared by the linear inner CV and the LightGBM tuner so both use an identical
    validation protocol.
    """
    umonths = np.array(sorted(np.unique(months)))
    n = len(umonths)
    need = INNER_FOLDS * INNER_VAL_LEN + INNER_PURGE + 1
    if n < need:
        yield umonths[: -(INNER_VAL_LEN + INNER_PURGE)], umonths[-INNER_VAL_LEN:]
        return
    for k in range(INNER_FOLDS):
        val_start = n - (INNER_FOLDS - k) * INNER_VAL_LEN
        yield umonths[: val_start - INNER_PURGE], umonths[val_start : val_start + INNER_VAL_LEN]


def _inner_cv_ic(
    factory, params: dict, X: np.ndarray, y: np.ndarray, months: np.ndarray
) -> float:
    """Average validation IC of ``factory(**params)`` over the expanding folds."""
    scores = []
    for tr_months, val_months in _inner_fold_months(months):
        s = _fit_score(factory, params, X, y, months, tr_months, val_months)
        if not np.isnan(s):
            scores.append(s)
    return float(np.mean(scores)) if scores else np.nan


def _fit_score(factory, params, X, y, months, tr_months, val_months) -> float:
    tr = np.isin(months, tr_months)
    va = np.isin(months, val_months)
    if tr.sum() < 50 or va.sum() < 5:
        return np.nan
    model = factory(**params)
    model.fit(X[tr], y[tr])
    pred = model.predict(X[va])
    return _ic(pred, y[va], months[va])


class _LinearWrapper:
    """Shared fit/predict + inner-CV tuning for the three linear baselines."""

    name = "linear"

    def __init__(self, factory, grid: list[dict]):
        self._factory = factory
        self._grid = grid
        self.model = None
        self.best_params_: dict | None = None
        self.feature_names_: list[str] | None = None

    def fit(self, X, y, months=None, retune=True):
        # linear fits are cheap, so they always re-tune; ``retune`` is accepted
        # only to share the walk-forward engine's call signature with LightGBM.
        Xa, ya, self.feature_names_ = _as_arrays(X, y)
        if months is None:
            # no month grouping -> cannot do time-series CV; use the first grid point
            self.best_params_ = self._grid[0]
        else:
            months = np.asarray(months)
            best, best_ic = self._grid[0], -np.inf
            for params in self._grid:
                ic = _inner_cv_ic(self._factory, params, Xa, ya, months)
                if not np.isnan(ic) and ic > best_ic:
                    best, best_ic = params, ic
            self.best_params_ = best
            self.best_inner_ic_ = best_ic
        self.model = self._factory(**self.best_params_)
        self.model.fit(Xa, ya)
        return self

    def predict(self, X) -> np.ndarray:
        Xa, _, _ = _as_arrays(X, None)
        return self.model.predict(Xa)

    @property
    def coef_(self) -> pd.Series:
        return pd.Series(self.model.coef_, index=self.feature_names_)

    def zeroed_features(self, tol: float = 1e-8) -> list[str]:
        return [f for f, c in self.coef_.items() if abs(c) <= tol]

    def surviving_features(self, tol: float = 1e-8) -> list[str]:
        return [f for f, c in self.coef_.items() if abs(c) > tol]


def _as_arrays(X, y):
    names = None
    if isinstance(X, pd.DataFrame):
        names = list(X.columns)
        X = X.to_numpy()
    X = np.asarray(X, dtype=float)
    if y is not None:
        y = np.asarray(y, dtype=float)
    return X, y, names


# --------------------------------------------------------------------------- #
# Concrete models with the README-specified hyperparameter grids.
# --------------------------------------------------------------------------- #
class RidgeModel(_LinearWrapper):
    name = "Ridge"

    def __init__(self):
        grid = [{"alpha": a} for a in (0.1, 1.0, 10.0, 100.0)]
        super().__init__(
            lambda **p: Ridge(alpha=p["alpha"], random_state=0), grid
        )


class LassoModel(_LinearWrapper):
    name = "Lasso"

    def __init__(self):
        grid = [{"alpha": a} for a in (0.0001, 0.001, 0.01, 0.1)]
        super().__init__(
            lambda **p: Lasso(alpha=p["alpha"], max_iter=20000, random_state=0), grid
        )


class ElasticNetModel(_LinearWrapper):
    name = "ElasticNet"

    def __init__(self):
        grid = [
            {"alpha": a, "l1_ratio": r}
            for a in (0.001, 0.01, 0.1)
            for r in (0.25, 0.5, 0.75)
        ]
        super().__init__(
            lambda **p: ElasticNet(
                alpha=p["alpha"], l1_ratio=p["l1_ratio"], max_iter=20000, random_state=0
            ),
            grid,
        )


class LightGBMModel:
    """Gradient-boosted trees with a pre-committed 162-point grid (Session 3).

    Grid (do NOT expand): max_depth {4,6,8} x num_leaves {31,63,127} x
    learning_rate {0.01,0.05,0.1} x min_child_samples {20,50,100} x
    reg_lambda {1.0,10.0} = 162 combinations. Tuning maximises mean per-month
    rank IC over the 3 expanding purged inner folds, with 50-round early stopping
    (n_estimators capped at 500) on each fold. The winning config's median
    best_iteration is reused to refit the final model on the full training window.

    Efficiency choice (disclosed): a full 162-combo search at *every* one of the
    ~83 walk-forward steps is ~40k fits / multiple hours. Because adjacent
    training windows share >97% of their rows, hyperparameters are re-tuned only
    every ``retune_every`` steps (annual by default); the final model is still
    refit and predictions/SHAP are still produced at every step. Tuning selection
    uses training-window data only, so walk-forward validity is preserved.
    """

    name = "LightGBM"

    def __init__(self, n_jobs: int = 10):
        self.grid = [
            {"max_depth": md, "num_leaves": nl, "learning_rate": lr,
             "min_child_samples": mcs, "reg_lambda": rl}
            for md in (4, 6, 8)
            for nl in (31, 63, 127)
            for lr in (0.01, 0.05, 0.1)
            for mcs in (20, 50, 100)
            for rl in (1.0, 10.0)
        ]
        self.n_jobs = n_jobs
        self.best_params_: dict | None = None
        self.best_n_estimators_: int | None = None
        self.best_inner_ic_: float | None = None
        self.feature_names_: list[str] | None = None
        self.model = None

    def _estimator(self, n_estimators, n_jobs, **params):
        import lightgbm as lgb
        return lgb.LGBMRegressor(
            objective="regression", n_estimators=n_estimators, n_jobs=n_jobs,
            verbose=-1, random_state=0, **params,
        )

    def _score_config(self, params, X, y, folds):
        import lightgbm as lgb
        ics, iters = [], []
        for tr, va, vam in folds:
            if tr.sum() < 100 or va.sum() < 5:
                continue
            m = self._estimator(500, 1, **params)
            m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="l2",
                  callbacks=[lgb.early_stopping(50, verbose=False)])
            best_it = m.best_iteration_ or 500
            pred = m.predict(X[va], num_iteration=best_it)
            ic = _ic(pred, y[va], vam)
            if not np.isnan(ic):
                ics.append(ic)
                iters.append(best_it)
        if not ics:
            return np.nan, 100
        return float(np.mean(ics)), int(np.median(iters))

    def _tune(self, X, y, months):
        from joblib import Parallel, delayed
        # materialise fold masks once
        folds = []
        for tr_months, val_months in _inner_fold_months(months):
            folds.append((np.isin(months, tr_months), np.isin(months, val_months),
                          months[np.isin(months, val_months)]))
        results = Parallel(n_jobs=self.n_jobs, prefer="threads")(
            delayed(self._score_config)(p, X, y, folds) for p in self.grid
        )
        ics = np.array([r[0] for r in results], dtype=float)
        if np.all(np.isnan(ics)):
            return self.grid[0], 100, np.nan
        best = int(np.nanargmax(ics))
        n_est = int(np.clip(results[best][1], 50, 500))
        return self.grid[best], n_est, float(ics[best])

    def fit(self, X, y, months=None, retune=True):
        Xa, ya, self.feature_names_ = _as_arrays(X, y)
        months = np.asarray(months)
        if retune or self.best_params_ is None:
            self.best_params_, self.best_n_estimators_, self.best_inner_ic_ = self._tune(Xa, ya, months)
        self.model = self._estimator(self.best_n_estimators_, -1, **self.best_params_)
        self.model.fit(Xa, ya)
        return self

    def predict(self, X) -> np.ndarray:
        Xa, _, _ = _as_arrays(X, None)
        return self.model.predict(Xa)

    def shap_importance(self, X) -> pd.Series:
        """Mean |SHAP value| per feature on the given rows (TreeExplainer)."""
        import shap
        Xa, _, _ = _as_arrays(X, None)
        expl = shap.TreeExplainer(self.model)
        sv = expl.shap_values(Xa)
        return pd.Series(np.abs(sv).mean(axis=0), index=self.feature_names_)


MODELS = {
    "Ridge": RidgeModel, "Lasso": LassoModel,
    "ElasticNet": ElasticNetModel, "LightGBM": LightGBMModel,
}
