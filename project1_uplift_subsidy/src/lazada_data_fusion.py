"""Act IIIb: how large does a randomized holdout have to be to correct a model trained on biased logs?

The DR-Learner of Act III learns from 926,669 log rows and predicts effects that are too large. A randomized holdout
can correct its numbers. For each holdout size this module draws 200 random holdouts from the trial and judges the
corrected predictions on the rest of the trial:
  raw          the model's own numbers
  one_number   the holdout's average effect, the same for every user (needs no model)
  shift        raw plus a constant, so that the average matches the holdout
  scaled       intercept + slope x raw, both fitted on the holdout, slope >= 0
None of these changes who is ranked first, so the ranking is compared separately, with models trained on the holdout alone.

  python -m project1_uplift_subsidy.src.lazada_data_fusion [--draws 200]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedKFold

from .data_loader import PROJECT_DIR
from .evaluation import compute_qini_and_auuc
from .lazada_debias import LAZADA_TEST, LAZADA_TRAIN, _cross_fit_nuisances, _fit_seven_models, _lgb_clf, _lgb_reg

SEEDS = (42, 1042, 2042, 3042, 4042)  # the five training runs of Act III
HOLDOUT_SHARES = (0.01, 0.02, 0.05, 0.10, 0.20)
METHODS = ("raw", "one_number", "shift", "scaled")


def _holdout_effects(X: np.ndarray, T: np.ndarray, Y: np.ndarray, seed: int) -> np.ndarray:
    """One unbiased (AIPW) effect estimate per holdout user, with 3-fold cross-fitted outcome models."""
    p, mu = float(np.mean(T)), np.zeros((len(Y), 2))
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed).split(X, T * 2 + Y.astype(np.int32))
    for fold, (fit, rest) in enumerate(folds):
        for arm in (0, 1):
            use = fit[T[fit] == arm]
            model = _lgb_clf(seed=seed + fold * 2 + arm, n_estimators=120, num_leaves=15).fit(X[use], Y[use])
            mu[rest, arm] = model.predict_proba(X[rest])[:, 1]
    return (mu[:, 1] - mu[:, 0]) + T * (Y - mu[:, 1]) / p - (1 - T) * (Y - mu[:, 0]) / (1.0 - p)


def correct_with_holdout(raw_holdout: np.ndarray, raw_rest: np.ndarray, effects: np.ndarray) -> Tuple[Dict[str, np.ndarray], float]:
    """Predictions of the four methods for the users outside the holdout, and the fitted slope before it is cut at 0."""
    average = float(effects.mean())
    slope = float(np.cov(raw_holdout, effects, ddof=0)[0, 1] / max(float(np.var(raw_holdout)), 1e-12))
    used = max(slope, 0.0)
    return {
        "raw": raw_rest,
        "one_number": np.full(len(raw_rest), average),
        "shift": raw_rest + average - float(raw_holdout.mean()),
        "scaled": average + used * (raw_rest - float(raw_holdout.mean())),
    }, slope


def _tenths(score: np.ndarray, T: np.ndarray, Y: np.ndarray) -> List[Tuple[np.ndarray, float]]:
    """Users in tenths of the score, with the effect the trial shows in each tenth."""
    out = []
    for g in np.array_split(np.argsort(-score, kind="stable"), 10):
        out.append((g, float(Y[g][T[g] == 1].mean() - Y[g][T[g] == 0].mean())))
    return out


def run_holdout_experiment(
    raw_by_seed: Dict[int, np.ndarray],
    X: np.ndarray,
    T: np.ndarray,
    Y: np.ndarray,
    shares: Sequence[float] = HOLDOUT_SHARES,
    n_draws: int = 200,
    ranking_shares: Sequence[float] = (0.05, 0.10),
    ranking_draws: int = 100,
) -> Dict[str, object]:
    """raw_by_seed: predicted effects of the log-trained model for every trial user, one array per training run."""
    seeds, n = list(raw_by_seed), len(Y)
    rate = {arm: float(Y[T == arm].mean()) for arm in (0, 1)}
    spread = sum(r * (1.0 - r) for r in rate.values())
    by_size, ranking = [], []
    for share in shares:
        n_hold = int(round(share * n))
        avg_err: Dict[str, List[float]] = {m: [] for m in METHODS}
        tenth_err: Dict[str, List[float]] = {m: [] for m in METHODS}
        estimates, slopes, qini = [], [], {"logs": [], "holdout_uplift": [], "holdout_conversion": []}
        for draw in range(n_draws):
            raw = raw_by_seed[seeds[draw % len(seeds)]]
            order = np.random.default_rng(10_000 + draw).permutation(n)
            hold, rest = order[:n_hold], order[n_hold:]
            T_rest, Y_rest = T[rest], Y[rest]
            effects = _holdout_effects(X[hold], T[hold], Y[hold], seed=draw + 500)
            pred, slope = correct_with_holdout(raw[hold], raw[rest], effects)
            truth = float(Y_rest[T_rest == 1].mean() - Y_rest[T_rest == 0].mean())
            tenths = _tenths(raw[rest], T_rest, Y_rest)
            for m, p in pred.items():
                avg_err[m].append(abs(float(p.mean()) - truth) * 100.0)
                tenth_err[m].append(float(np.mean([abs(float(p[g].mean()) - seen) for g, seen in tenths])) * 100.0)
            estimates.append(float(effects.mean()) * 100.0)
            slopes.append(slope)
            if share in ranking_shares and draw < ranking_draws:
                uplift = _lgb_reg(seed=draw + 601, n_estimators=120, num_leaves=15).fit(X[hold], effects).predict(X[rest])
                buys = _lgb_clf(seed=draw + 7, n_estimators=120, num_leaves=15).fit(X[hold], Y[hold]).predict_proba(X[rest])[:, 1]
                for name, score in (("logs", raw[rest]), ("holdout_uplift", uplift), ("holdout_conversion", buys)):
                    qini[name].append(float(compute_qini_and_auuc(Y_rest, T_rest, score)["qini_area_over_random"]))

        def spread_of(v: List[float]) -> Dict[str, float]:
            return {"mean": round(float(np.mean(v)), 3), "p10": round(float(np.percentile(v, 10)), 3), "p90": round(float(np.percentile(v, 90)), 3)}

        by_size.append({
            "holdout_share_pct": round(share * 100.0, 1),
            "holdout_users": n_hold,
            "estimate_se_pp": round(float(np.sqrt(2.0 * spread / n_hold)) * 100.0, 3),
            "estimate_wrong_sign_pct": round(float(np.mean(np.array(estimates) <= 0)) * 100.0, 1),
            "slope_not_positive_pct": round(float(np.mean(np.array(slopes) <= 0)) * 100.0, 1),
            "scaled_average_worse_than_raw_pct": round(float(np.mean(np.array(avg_err["scaled"]) > np.array(avg_err["raw"]))) * 100.0, 1),
            "average_error_pp": {m: spread_of(v) for m, v in avg_err.items()},
            "tenths_error_pp": {m: spread_of(v) for m, v in tenth_err.items()},
        })  # fmt: skip
        if qini["logs"]:
            ranking.append({"holdout_share_pct": round(share * 100.0, 1), "holdout_users": n_hold, "draws": len(qini["logs"]), "qini": {k: spread_of(v) for k, v in qini.items()}})
        r = by_size[-1]
        print(
            f"  [Holdout] {r['holdout_share_pct']:>4}% ({n_hold:,} users): average error {r['average_error_pp']['raw']['mean']:.2f} -> "
            f"{r['average_error_pp']['scaled']['mean']:.2f} | tenths {r['tenths_error_pp']['raw']['mean']:.2f} -> {r['tenths_error_pp']['scaled']['mean']:.2f} "
            f"(one number {r['tenths_error_pp']['one_number']['mean']:.2f})",
            flush=True,
        )
    return {
        "trial_users": n,
        "trial_effect_pp": round((rate[1] - rate[0]) * 100.0, 3),
        "variance_term": round(spread, 6),
        "draws_per_size": n_draws,
        "training_seeds": seeds,
        "by_size": by_size,
        "ranking": ranking,
    }


def plot_data_fusion_results(res: Dict[str, object], figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.sans-serif": ["Liberation Sans", "Arial", "DejaVu Sans"]})
    rows = res["by_size"]
    users = [r["holdout_users"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6))
    styles = {"raw": ("#94A3B8", "Model's own numbers"), "one_number": ("#D97706", "Same number for everyone"), "scaled": ("#0F766E", "Model scaled to the holdout")}
    for ax, key, title in (
        (axes[0], "tenths_error_pp", "Most of the gain needs no model"),
        (axes[1], "average_error_pp", "A 5% holdout often misses the average effect"),
    ):
        for m, (color, label) in styles.items():
            if key == "average_error_pp" and m == "one_number":
                continue  # same average as the scaled model
            ax.plot(users, [r[key][m]["mean"] for r in rows], marker="o", color=color, lw=2.2, label=label)
        ax.fill_between(users, [r[key]["scaled"]["p10"] for r in rows], [r[key]["scaled"]["p90"] for r in rows], color="#0F766E", alpha=0.12, lw=0, label="Middle 80% of draws, scaled")
        ax.set_xscale("log")
        ax.set_xticks(users, [f"{u:,}\n{r['holdout_share_pct']:g}%" for u, r in zip(users, rows)])
        ax.minorticks_off()
        ax.set_ylim(0, None)
        ax.set_xlabel("Randomized holdout (users, share of the trial)")
        ax.grid(axis="y", alpha=0.25)
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    axes[0].set_ylabel("Error within tenths of users (points)")
    axes[1].set_ylabel("Error of the average effect (points)")
    axes[1].axhline(res["trial_effect_pp"], color="#475569", lw=1.2, ls="--")
    axes[1].text(users[0], res["trial_effect_pp"] - 0.02, f"size of the effect itself: {res['trial_effect_pp']:.2f}", ha="left", va="top", fontsize=9, color="#475569")
    axes[0].legend(frameon=False, fontsize=9)
    plt.tight_layout()
    fig.savefig(figures_dir / "09_lazada_rct_data_fusion.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _load(path: Path) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    con = duckdb.connect()
    try:
        cols = [c for c in con.execute(f"DESCRIBE SELECT * FROM read_csv_auto('{path}')").fetchdf()["column_name"] if c.startswith("f")]
        feats = ", ".join(f'CAST("{c}" AS FLOAT) AS "{c}"' for c in cols)
        df = con.execute(f"SELECT CAST(is_treat AS INT) AS is_treat, CAST(label AS FLOAT) AS label, {feats} FROM read_csv_auto('{path}')").fetchdf()
    finally:
        con.close()
    return df[cols].to_numpy(np.float32), df["is_treat"].to_numpy(np.int32), df["label"].to_numpy(np.float64)


def save_results(res: Dict[str, object], outputs_dir: Path = PROJECT_DIR / "outputs") -> None:
    outputs_dir.mkdir(parents=True, exist_ok=True)
    (outputs_dir / "lazada_data_fusion_results.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    plot_data_fusion_results(res, outputs_dir / "figures")


def run_lazada_data_fusion(
    train_path: Path = LAZADA_TRAIN,
    test_path: Path = LAZADA_TEST,
    seeds: Sequence[int] = SEEDS,
    n_draws: int = 200,
) -> Dict[str, object]:
    """Train on the logs, then repeat the holdout experiment. Saves the JSON and figure 09."""
    if not (train_path.exists() and test_path.exists()):
        raise FileNotFoundError(f"Lazada CSVs not found under {train_path.parent}")
    t0 = time.perf_counter()
    X_tr, T_tr, Y_tr = _load(train_path)
    X_te, T_te, Y_te = _load(test_path)
    raw = {}
    for seed in seeds:
        nuisances = _cross_fit_nuisances(X_tr, T_tr, Y_tr, X_te, seed)
        raw[seed] = _fit_seven_models(X_tr, T_tr, Y_tr, X_te, nuisances, seed)[0]["Cross_Fitted_DR_Learner"]
        print(f"  [Holdout] trained with seed {seed} ({time.perf_counter() - t0:.0f}s)", flush=True)
    res = run_holdout_experiment(raw, X_te, T_te, Y_te, n_draws=n_draws)
    save_results(res)
    print(f"  [Holdout] done in {time.perf_counter() - t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Act IIIb: how large must a randomized holdout be?")
    ap.add_argument("--draws", type=int, default=200, help="random holdouts per size")
    run_lazada_data_fusion(n_draws=ap.parse_args().draws)
