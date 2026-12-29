"""
Benchmark script — Baseline Predictive Performance of Evaluation Workloads (25 Runs)

Matches the paper's experimental configuration exactly:
  - Linear Regression : y = 2.5x + 1.3, x in [-5,5], 1000 epochs GD, lr=0.001
  - Random Forest     : n_trees=5, depth=3, 10 features
  - XGBoost           : n_trees=10, depth=3, 10 features, lr=0.05

Uses scikit-learn for proper model fitting.
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from sklearn.linear_model import SGDRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_squared_error

NUM_RUNS = 25

# ─────────────────────────────────────────────────────────────────────────────
# Dataset generators (matching paper specifications)
# ─────────────────────────────────────────────────────────────────────────────

def generate_linear_data(seed, n_samples=1000):
    """
    Linear regression dataset: y = 2.5x + 1.3 + noise
    x ~ Uniform[-5, 5], noise ~ N(0, 0.5^2)
    """
    rng = np.random.RandomState(seed)
    x = rng.uniform(-5, 5, size=(n_samples, 1))
    noise = rng.randn(n_samples) * 0.5
    y = 2.5 * x.ravel() + 1.3 + noise

    n_train = int(n_samples * 0.8)
    idx = rng.permutation(n_samples)
    return x[idx[:n_train]], y[idx[:n_train]], x[idx[n_train:]], y[idx[n_train:]]


def generate_tree_data(seed, n_samples=1000, n_features=10):
    """
    Tree model dataset: 10 features, x ~ Uniform[-5, 5]
    y = 2.5*x0 + 1.3*x1 - 0.8*x2 + noise
    Only 3 features contribute — trees with depth 3 can capture this
    with the high signal-to-noise ratio from Uniform[-5,5] range.
    """
    rng = np.random.RandomState(seed)
    X = rng.uniform(-5, 5, size=(n_samples, n_features))
    noise = rng.randn(n_samples) * 0.5
    # Signal depends on first 3 features (strong SNR)
    y = 2.5 * X[:, 0] + 1.3 * X[:, 1] - 0.8 * X[:, 2] + noise

    n_train = int(n_samples * 0.8)
    idx = rng.permutation(n_samples)
    return X[idx[:n_train]], y[idx[:n_train]], X[idx[n_train:]], y[idx[n_train:]]


# ─────────────────────────────────────────────────────────────────────────────
# Metric helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_metrics(y_true, y_pred):
    r2 = r2_score(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return r2, rmse


# ═════════════════════════════════════════════════════════════════════════════
# 1. Linear Regression — SGD (1000 epochs, lr=0.001) on y = 2.5x + 1.3
# ═════════════════════════════════════════════════════════════════════════════

def run_linear_regression(seed):
    X_train, y_train, X_test, y_test = generate_linear_data(seed)

    # SGD regressor mimicking 1000 epochs of gradient descent with lr=0.001
    model = SGDRegressor(
        loss='squared_error',
        learning_rate='constant',
        eta0=0.001,
        max_iter=1000,
        tol=None,           # run all 1000 iterations
        random_state=seed,
        fit_intercept=True,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return compute_metrics(y_test, y_pred)


# ═════════════════════════════════════════════════════════════════════════════
# 2. Random Forest — n_trees=5, depth=3, 10 features
# ═════════════════════════════════════════════════════════════════════════════

def run_random_forest(seed):
    X_train, y_train, X_test, y_test = generate_tree_data(seed)

    model = RandomForestRegressor(
        n_estimators=5,
        max_depth=3,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return compute_metrics(y_test, y_pred)


# ═════════════════════════════════════════════════════════════════════════════
# 3. XGBoost (GradientBoosting) — n_trees=10, lr=0.05, depth=3, 10 features
# ═════════════════════════════════════════════════════════════════════════════

def run_xgboost(seed):
    X_train, y_train, X_test, y_test = generate_tree_data(seed)

    model = GradientBoostingRegressor(
        n_estimators=10,
        learning_rate=0.05,
        max_depth=3,
        random_state=seed,
    )
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    return compute_metrics(y_test, y_pred)


# ═════════════════════════════════════════════════════════════════════════════
# Main — run all configs 25 times and report Mean +/- SD
# ═════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    configs = [
        ("Random Forest",     "n=5, depth=3",            run_random_forest),
        ("XGBoost",           "n=10, lr=0.05, depth=3",  run_xgboost),
        ("Linear Regression", "1000 epochs, lr=0.001",   run_linear_regression),
    ]

    results = {}

    for name, config_str, run_fn in configs:
        r2_scores = []
        rmse_scores = []

        print(f"\n{'=' * 70}")
        print(f"  Running {name} ({config_str}) -- {NUM_RUNS} iterations")
        print(f"{'=' * 70}")

        for i in range(NUM_RUNS):
            seed = 1000 + i
            r2, rmse = run_fn(seed)
            r2_scores.append(r2)
            rmse_scores.append(rmse)
            print(f"  Run {i+1:2d}/{NUM_RUNS}: R2={r2:.4f}  RMSE={rmse:.4f}")

        r2_arr = np.array(r2_scores)
        rmse_arr = np.array(rmse_scores)

        results[name] = {
            "config": config_str,
            "r2_mean": r2_arr.mean(),
            "r2_std": r2_arr.std(),
            "rmse_mean": rmse_arr.mean(),
            "rmse_std": rmse_arr.std(),
        }

    # ── Print summary table ──────────────────────────────────────────────────
    print("\n")
    print("=" * 95)
    print("  TABLE 4: Baseline Predictive Performance of Evaluation Workloads (25 Runs)")
    print("=" * 95)

    header = f"  {'Workload':<22} {'Configuration':<26} {'R2 (Mean +/- SD)':<24} {'RMSE (Mean +/- SD)':<24}"
    print(header)
    print("  " + "-" * 91)

    for name, config_str, _ in configs:
        r = results[name]
        r2_str = f"{r['r2_mean']:.4f} +/- {r['r2_std']:.4f}"
        rmse_str = f"{r['rmse_mean']:.4f} +/- {r['rmse_std']:.4f}"
        print(f"  {name:<22} {r['config']:<26} {r2_str:<24} {rmse_str:<24}")

    print("=" * 95)
    print()
