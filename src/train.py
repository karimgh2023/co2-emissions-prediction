"""Train and compare CO2 models.

Two feature sets:
  - "specs": car characteristics only (engine, cylinders, class, fuel...). Realistic use case:
    estimate CO2 of a car before it is tested.
  - "full": specs + measured fuel consumption. Almost perfect, because CO2 is
    physically proportional to the fuel burnt; kept as a reference.

Evaluation:
  - 5-fold cross-validation on model years 2015-2025
  - final test on model year 2026 (cars the model has never seen: a time-based split)
"""
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from data import CONSUMPTION, SPEC_CATEGORICAL, SPEC_NUMERIC, TARGET, load_dataset

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"
FIG_DIR = REPORTS_DIR / "figures"
TEST_YEAR = 2026
SEED = 42

FEATURE_SETS = {
    "specs": (SPEC_CATEGORICAL, SPEC_NUMERIC),
    "full": (SPEC_CATEGORICAL, SPEC_NUMERIC + CONSUMPTION),
}


def make_models(categorical, numeric):
    def pre(scale):
        num = StandardScaler() if scale else "passthrough"
        return ColumnTransformer([
            ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=10, sparse_output=False), categorical),
            ("num", num, numeric),
        ])

    return {
        "Ridge (linear)": Pipeline([("pre", pre(True)), ("model", Ridge(alpha=1.0))]),
        "Random Forest": Pipeline([("pre", pre(False)), ("model", RandomForestRegressor(
            n_estimators=200, min_samples_leaf=2, n_jobs=-1, random_state=SEED))]),
        "Gradient Boosting": Pipeline([("pre", pre(False)), ("model", HistGradientBoostingRegressor(
            max_iter=400, learning_rate=0.08, random_state=SEED))]),
    }


def scores(y_true, y_pred):
    return {
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
    }


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(exist_ok=True)

    df = load_dataset()
    train, test = df[df.model_year < TEST_YEAR], df[df.model_year == TEST_YEAR]
    print(f"Train: {len(train)} cars (2015-{TEST_YEAR - 1}) | Test: {len(test)} cars ({TEST_YEAR})")

    results = {"n_train": len(train), "n_test": len(test), "test_year": TEST_YEAR, "feature_sets": {}}
    cv = KFold(n_splits=5, shuffle=True, random_state=SEED)

    for set_name, (cat, num) in FEATURE_SETS.items():
        X_train, y_train = train[cat + num], train[TARGET]
        X_test, y_test = test[cat + num], test[TARGET]
        set_results = {}
        best_name, best_mae, best_model = None, np.inf, None

        for name, model in make_models(cat, num).items():
            cvres = cross_validate(model, X_train, y_train, cv=cv,
                                   scoring=("neg_mean_absolute_error", "r2"), n_jobs=1)
            model.fit(X_train, y_train)
            test_scores = scores(y_test, model.predict(X_test))
            set_results[name] = {
                "cv_MAE": round(float(-cvres["test_neg_mean_absolute_error"].mean()), 2),
                "cv_MAE_std": round(float(cvres["test_neg_mean_absolute_error"].std()), 2),
                "cv_R2": round(float(cvres["test_r2"].mean()), 4),
                "test": test_scores,
            }
            print(f"[{set_name}] {name:18s} CV MAE {set_results[name]['cv_MAE']:6.2f} | "
                  f"2026 test MAE {test_scores['MAE']:6.2f} R2 {test_scores['R2']:.4f}")
            if set_results[name]["cv_MAE"] < best_mae:  # pick on CV, never on the test set
                best_name, best_mae, best_model = name, set_results[name]["cv_MAE"], model

        results["feature_sets"][set_name] = {"models": set_results, "best": best_name}
        joblib.dump(best_model, MODELS_DIR / f"co2_model_{set_name}.joblib", compress=3)

        if set_name == "specs":
            plot_specs_model(best_model, best_name, X_test, y_test, test)

    baseline = float(np.mean(np.abs(test[TARGET] - train[TARGET].mean())))
    results["baseline_test_MAE_predict_mean"] = round(baseline, 2)
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(results, indent=2))
    plot_comparison(results)
    print(f"Baseline (always predict the mean): test MAE {baseline:.2f}")
    print("Saved models/ and reports/")


def plot_specs_model(model, name, X_test, y_test, test):
    pred = model.predict(X_test)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(y_test, pred, s=10, alpha=0.5)
    lims = [min(y_test.min(), pred.min()) - 10, max(y_test.max(), pred.max()) + 10]
    ax.plot(lims, lims, "k--", lw=1)
    ax.set(xlim=lims, ylim=lims, xlabel="Actual CO2 (g/km)", ylabel="Predicted CO2 (g/km)",
           title=f"{name}, specs only: {TEST_YEAR} cars")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "pred_vs_actual_specs.png", dpi=120)
    plt.close(fig)

    imp = permutation_importance(model, X_test, y_test, n_repeats=5, random_state=SEED,
                                 scoring="neg_mean_absolute_error")
    order = np.argsort(imp.importances_mean)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(np.array(X_test.columns)[order], imp.importances_mean[order])
    ax.set(xlabel="Increase in MAE when the feature is shuffled (g/km)",
           title="What drives the prediction (permutation importance)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "feature_importance_specs.png", dpi=120)
    plt.close(fig)

    err = (pd.Series(pred, index=y_test.index) - y_test).abs()
    by_class = err.groupby(test["vehicle_class"]).mean().sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    by_class.plot.barh(ax=ax)
    ax.set(xlabel="Mean absolute error (g/km)", ylabel="", title="Error by vehicle class (2026 test)")
    fig.tight_layout()
    fig.savefig(FIG_DIR / "error_by_class_specs.png", dpi=120)
    plt.close(fig)


def plot_comparison(results):
    rows = [(s, m, v["test"]["MAE"]) for s, d in results["feature_sets"].items()
            for m, v in d["models"].items()]
    df = pd.DataFrame(rows, columns=["features", "model", "MAE"]).pivot(index="model", columns="features", values="MAE")
    ax = df[["specs", "full"]].plot.bar(figsize=(7, 4), rot=0)
    ax.axhline(results["baseline_test_MAE_predict_mean"], color="grey", ls="--", label="Predict the mean")
    ax.set(ylabel="Test MAE on 2026 cars (g/km)", xlabel="", title="Model comparison (lower is better)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG_DIR / "model_comparison.png", dpi=120)
    plt.close()


if __name__ == "__main__":
    main()
