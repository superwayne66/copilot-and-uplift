"""Causal Inference & Uplift Modeling Suite:
- Baseline: Naive Propensity Model (proves targeting high-propensity Sure Things hurts iROI)
- S-Learner (LightGBM with treatment interaction)
- T-Learner (Separate outcome models per arm)
- X-Learner (Künzel et al. 2019 two-stage imputed effects + propensity weighting)
- DR-Learner (5-fold cross-fitted AIPW Doubly Robust pseudo-outcome regression)
- Causal Forest (Honest CausalForestDML via EconML with pointwise 95% confidence intervals)
- Multi-Treatment Uplift Wrapper (Track A: Mens/Womens E-Mail; Track B: 5/10/20 RMB Coupons)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def _make_propensity_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, C=1.0))


def _make_lgb_regressor(seed: int = 42, min_child_samples: int = 80) -> lgb.LGBMRegressor:
    return lgb.LGBMRegressor(
        n_estimators=160,
        learning_rate=0.035,
        num_leaves=15,
        max_depth=5,
        min_child_samples=min_child_samples,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        verbose=-1,
    )


def _make_lgb_classifier(seed: int = 42, min_child_samples: int = 80) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=160,
        learning_rate=0.035,
        num_leaves=15,
        max_depth=5,
        min_child_samples=min_child_samples,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_alpha=1.0,
        reg_lambda=5.0,
        random_state=seed,
        verbose=-1,
    )


class NaivePropensityModel:
    """Traditional response model predicting E[Y | X] ignoring treatment causality."""

    def __init__(self, is_binary: bool = True, seed: int = 42):
        self.is_binary = is_binary
        self.model = _make_lgb_classifier(seed) if is_binary else _make_lgb_regressor(seed)

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> "NaivePropensityModel":
        self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.is_binary:
            return self.model.predict_proba(X)[:, 1]
        return self.model.predict(X)


class SLearner:
    """Single-model S-Learner with explicit treatment column and interaction features."""

    def __init__(self, is_binary: bool = True, seed: int = 42):
        self.is_binary = is_binary
        self.model = _make_lgb_classifier(seed) if is_binary else _make_lgb_regressor(seed)

    @staticmethod
    def _augment(X: pd.DataFrame, t: np.ndarray) -> pd.DataFrame:
        out = X.copy()
        out["__treatment__"] = t.astype(float)
        # Key interaction features to prevent tree regularization from ignoring treatment
        if "bought_mens_hist" in out.columns:
            out["__t_x_mens__"] = t * out["bought_mens_hist"]
        if "bought_womens_hist" in out.columns:
            out["__t_x_womens__"] = t * out["bought_womens_hist"]
        if "log_history_spend" in out.columns:
            out["__t_x_log_hist__"] = t * out["log_history_spend"]
        if "recency_months" in out.columns:
            out["__t_x_recency__"] = t * out["recency_months"]
        return out

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> "SLearner":
        self.model.fit(self._augment(X, t), y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        x1 = self._augment(X, np.ones(len(X)))
        x0 = self._augment(X, np.zeros(len(X)))
        if self.is_binary:
            return self.model.predict_proba(x1)[:, 1] - self.model.predict_proba(x0)[:, 1]
        return self.model.predict(x1) - self.model.predict(x0)


class TLearner:
    """Two-model T-Learner estimating mu_1(x) and mu_0(x) separately."""

    def __init__(self, is_binary: bool = True, seed: int = 42):
        self.is_binary = is_binary
        self.m1 = _make_lgb_classifier(seed) if is_binary else _make_lgb_regressor(seed)
        self.m0 = _make_lgb_classifier(seed + 1) if is_binary else _make_lgb_regressor(seed + 1)

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> "TLearner":
        self.m1.fit(X.loc[t == 1], y[t == 1])
        self.m0.fit(X.loc[t == 0], y[t == 0])
        return self

    def predict_outcomes(self, X: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        if self.is_binary:
            mu1 = self.m1.predict_proba(X)[:, 1]
            mu0 = self.m0.predict_proba(X)[:, 1]
        else:
            mu1 = self.m1.predict(X)
            mu0 = self.m0.predict(X)
        return mu0, mu1

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        mu0, mu1 = self.predict_outcomes(X)
        return mu1 - mu0


class XLearner:
    """Künzel et al. (2019) X-Learner:
    Stage 1: Fit mu_0(x), mu_1(x)
    Stage 2: Compute imputed individual treatment effects D_1 = Y_1 - mu_0(X_1), D_0 = mu_1(X_0) - Y_0
             and fit tau_1(x), tau_0(x)
    Stage 3: Combine via propensity score g(x): tau(x) = g(x) * tau_0(x) + (1 - g(x)) * tau_1(x)
    """

    def __init__(self, is_binary: bool = True, seed: int = 42):
        self.is_binary = is_binary
        self.seed = seed
        self.m1 = _make_lgb_classifier(seed) if is_binary else _make_lgb_regressor(seed)
        self.m0 = _make_lgb_classifier(seed + 1) if is_binary else _make_lgb_regressor(seed + 1)
        self.tau1 = _make_lgb_regressor(seed + 2, min_child_samples=100)
        self.tau0 = _make_lgb_regressor(seed + 3, min_child_samples=100)
        self.propensity = _make_propensity_model()

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> "XLearner":
        mask1 = t == 1
        mask0 = t == 0
        self.m1.fit(X.loc[mask1], y[mask1])
        self.m0.fit(X.loc[mask0], y[mask0])

        if self.is_binary:
            mu0_on_1 = self.m0.predict_proba(X.loc[mask1])[:, 1]
            mu1_on_0 = self.m1.predict_proba(X.loc[mask0])[:, 1]
        else:
            mu0_on_1 = self.m0.predict(X.loc[mask1])
            mu1_on_0 = self.m1.predict(X.loc[mask0])

        d1 = y[mask1] - mu0_on_1
        d0 = mu1_on_0 - y[mask0]

        self.tau1.fit(X.loc[mask1], d1)
        self.tau0.fit(X.loc[mask0], d0)
        self.propensity.fit(X, t)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        g = np.clip(self.propensity.predict_proba(X)[:, 1], 0.05, 0.95)
        return g * self.tau0.predict(X) + (1.0 - g) * self.tau1.predict(X)


class DRLearner:
    """5-Fold Cross-Fitted Doubly Robust (AIPW) Pseudo-Outcome Learner (Kennedy 2023):
    psi_i = (mu1(X_i) - mu0(X_i))
            + T_i * (Y_i - mu1(X_i)) / e(X_i)
            - (1 - T_i) * (Y_i - mu0(X_i)) / (1 - e(X_i))
    Then regress psi_i on X_i to estimate CATE tau(x).
    """

    def __init__(self, is_binary: bool = True, n_splits: int = 5, seed: int = 42):
        self.is_binary = is_binary
        self.n_splits = n_splits
        self.seed = seed
        self.final_model = _make_lgb_regressor(seed + 10, min_child_samples=120)

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> "DRLearner":
        kf = KFold(n_splits=self.n_splits, shuffle=True, random_state=self.seed)
        mu0_oof = np.zeros(len(X), dtype=float)
        mu1_oof = np.zeros(len(X), dtype=float)
        e_oof = np.zeros(len(X), dtype=float)

        for fold, (tr_idx, va_idx) in enumerate(kf.split(X)):
            X_tr, X_va = X.iloc[tr_idx], X.iloc[va_idx]
            t_tr, y_tr = t[tr_idx], y[tr_idx]

            m1 = _make_lgb_classifier(self.seed + fold) if self.is_binary else _make_lgb_regressor(self.seed + fold)
            m0 = _make_lgb_classifier(self.seed + 20 + fold) if self.is_binary else _make_lgb_regressor(self.seed + 20 + fold)
            m1.fit(X_tr.loc[t_tr == 1], y_tr[t_tr == 1])
            m0.fit(X_tr.loc[t_tr == 0], y_tr[t_tr == 0])

            if self.is_binary:
                mu1_oof[va_idx] = m1.predict_proba(X_va)[:, 1]
                mu0_oof[va_idx] = m0.predict_proba(X_va)[:, 1]
            else:
                mu1_oof[va_idx] = m1.predict(X_va)
                mu0_oof[va_idx] = m0.predict(X_va)

            prop = _make_propensity_model()
            prop.fit(X_tr, t_tr)
            e_oof[va_idx] = np.clip(prop.predict_proba(X_va)[:, 1], 0.05, 0.95)

        pseudo = (
            (mu1_oof - mu0_oof)
            + t * (y - mu1_oof) / e_oof
            - (1.0 - t) * (y - mu0_oof) / (1.0 - e_oof)
        )
        # Mild Winsorization on heavy-tailed spend pseudo-outcomes for stable stage-2 regression
        if not self.is_binary:
            lo, hi = np.percentile(pseudo, [0.5, 99.5])
            pseudo = np.clip(pseudo, lo, hi)

        self.final_model.fit(X, pseudo)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.final_model.predict(X)


class CausalForestWrapper:
    """Honest Causal Forest DML (EconML) with valid pointwise confidence intervals."""

    def __init__(self, is_binary: bool = True, seed: int = 42):
        self.is_binary = is_binary
        self.seed = seed
        model_y = _make_lgb_regressor(seed, min_child_samples=100)
        model_t = _make_propensity_model()
        self.cf = CausalForestDML(
            model_y=model_y,
            model_t=model_t,
            discrete_treatment=True,
            n_estimators=200,
            min_samples_leaf=80,
            max_depth=6,
            honest=True,
            cv=3,
            random_state=seed,
            n_jobs=-1,
        )

    def fit(self, X: pd.DataFrame, t: np.ndarray, y: np.ndarray) -> "CausalForestWrapper":
        self.cf.fit(Y=y.astype(float), T=t.astype(int), X=X.to_numpy(dtype=float))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.asarray(self.cf.effect(X.to_numpy(dtype=float))).ravel()

    def predict_interval(
        self, X: pd.DataFrame, alpha: float = 0.05
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        X_arr = X.to_numpy(dtype=float)
        point = np.asarray(self.cf.effect(X_arr)).ravel()
        lb, ub = self.cf.effect_interval(X_arr, alpha=alpha)
        return point, np.asarray(lb).ravel(), np.asarray(ub).ravel()


def fit_binary_uplift_suite(
    X_train: pd.DataFrame,
    t_train: np.ndarray,
    y_train: np.ndarray,
    X_test: pd.DataFrame,
    is_binary: bool = True,
    seed: int = 42,
) -> Tuple[Dict[str, np.ndarray], Dict[str, object], Dict[str, np.ndarray]]:
    """Train all 6 binary uplift models and return test predictions + Causal Forest CIs."""
    models = {
        "Naive_Propensity": NaivePropensityModel(is_binary=is_binary, seed=seed),
        "S_Learner": SLearner(is_binary=is_binary, seed=seed),
        "T_Learner": TLearner(is_binary=is_binary, seed=seed),
        "X_Learner": XLearner(is_binary=is_binary, seed=seed),
        "DR_Learner": DRLearner(is_binary=is_binary, seed=seed),
        "Causal_Forest": CausalForestWrapper(is_binary=is_binary, seed=seed),
    }

    preds: Dict[str, np.ndarray] = {}
    cf_intervals: Dict[str, np.ndarray] = {}

    for name, mdl in models.items():
        mdl.fit(X_train, t_train, y_train)
        if name == "Causal_Forest":
            pt, lb, ub = mdl.predict_interval(X_test, alpha=0.05)
            preds[name] = pt
            cf_intervals = {"point": pt, "ci_low": lb, "ci_high": ub}
        else:
            preds[name] = mdl.predict(X_test)

    return preds, models, cf_intervals


@dataclass
class MultiArmUpliftResult:
    arm_ids: List[int]
    cate_matrix: np.ndarray          # shape (n_test, n_active_arms)
    baseline_mu0: np.ndarray         # shape (n_test,)
    arm_mu_matrix: np.ndarray        # shape (n_test, n_active_arms + 1) including arm 0


class MultiArmXLearner:
    """Multi-treatment X-Learner comparing each active arm k in {1..K} against Control (arm 0)."""

    def __init__(self, arm_ids: List[int], is_binary: bool = False, seed: int = 42):
        self.arm_ids = arm_ids
        self.is_binary = is_binary
        self.seed = seed
        self.learners: Dict[int, XLearner] = {}
        self.ctrl_model = _make_lgb_classifier(seed) if is_binary else _make_lgb_regressor(seed)

    def fit(self, X: pd.DataFrame, arms: np.ndarray, y: np.ndarray) -> "MultiArmXLearner":
        ctrl_mask = arms == 0
        self.ctrl_model.fit(X.loc[ctrl_mask], y[ctrl_mask])

        for k in self.arm_ids:
            sub_mask = (arms == 0) | (arms == k)
            X_sub = X.loc[sub_mask]
            t_sub = (arms[sub_mask] == k).astype(int)
            y_sub = y[sub_mask]
            learner = XLearner(is_binary=self.is_binary, seed=self.seed + 7 * k)
            learner.fit(X_sub, t_sub, y_sub)
            self.learners[k] = learner
        return self

    def predict(self, X: pd.DataFrame) -> MultiArmUpliftResult:
        if self.is_binary:
            mu0 = self.ctrl_model.predict_proba(X)[:, 1]
        else:
            mu0 = self.ctrl_model.predict(X)
        cates = np.column_stack([self.learners[k].predict(X) for k in self.arm_ids])
        arm_mus = np.column_stack([mu0] + [mu0 + cates[:, idx] for idx in range(len(self.arm_ids))])
        if self.is_binary:
            arm_mus = np.clip(arm_mus, 0.0, 1.0)
        return MultiArmUpliftResult(
            arm_ids=self.arm_ids,
            cate_matrix=cates,
            baseline_mu0=mu0,
            arm_mu_matrix=arm_mus,
        )


class MultiArmDRLearner:
    """Multi-treatment 5-fold Cross-Fitted Doubly Robust (AIPW) Learner comparing each active arm
    k in {1..K} against Control (arm 0) — superior variance stability on continuous GMV outcomes."""

    def __init__(self, arm_ids: List[int], is_binary: bool = False, seed: int = 42):
        self.arm_ids = arm_ids
        self.is_binary = is_binary
        self.seed = seed
        self.learners: Dict[int, DRLearner] = {}
        self.ctrl_model = _make_lgb_classifier(seed) if is_binary else _make_lgb_regressor(seed)

    def fit(self, X: pd.DataFrame, arms: np.ndarray, y: np.ndarray) -> "MultiArmDRLearner":
        ctrl_mask = arms == 0
        self.ctrl_model.fit(X.loc[ctrl_mask], y[ctrl_mask])

        for k in self.arm_ids:
            sub_mask = (arms == 0) | (arms == k)
            X_sub = X.loc[sub_mask].reset_index(drop=True)
            t_sub = (arms[sub_mask] == k).astype(int)
            y_sub = y[sub_mask]
            learner = DRLearner(is_binary=self.is_binary, n_splits=5, seed=self.seed + 11 * k)
            learner.fit(X_sub, t_sub, y_sub)
            self.learners[k] = learner
        return self

    def predict(self, X: pd.DataFrame) -> MultiArmUpliftResult:
        if self.is_binary:
            mu0 = self.ctrl_model.predict_proba(X)[:, 1]
        else:
            mu0 = self.ctrl_model.predict(X)
        cates = np.column_stack([self.learners[k].predict(X) for k in self.arm_ids])
        arm_mus = np.column_stack([mu0] + [mu0 + cates[:, idx] for idx in range(len(self.arm_ids))])
        if self.is_binary:
            arm_mus = np.clip(arm_mus, 0.0, 1.0)
        return MultiArmUpliftResult(
            arm_ids=self.arm_ids,
            cate_matrix=cates,
            baseline_mu0=mu0,
            arm_mu_matrix=arm_mus,
        )
