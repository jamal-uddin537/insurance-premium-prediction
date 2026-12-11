"""Compare four pipelines using training-only CV, then evaluate the winner once."""
import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from premium import MODEL_VERSION
from premium.data import DATA_PATH, LABELS, ROOT, SEED, TARGET, digest, load_clean
from premium.features import CATEGORICAL, NUMERIC, RAW_FEATURES, FeatureEngineer


def make_pipeline(estimator):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                            ("encode", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    preprocess = ColumnTransformer([("numeric", numeric, NUMERIC),
                                    ("categorical", categorical, CATEGORICAL)])
    return Pipeline([("features", FeatureEngineer()), ("preprocess", preprocess), ("model", estimator)])


def metrics(y, predicted):
    return {"accuracy": float(accuracy_score(y, predicted)),
            "precision_macro": float(precision_score(y, predicted, labels=LABELS, average="macro", zero_division=0)),
            "recall_macro": float(recall_score(y, predicted, labels=LABELS, average="macro", zero_division=0)),
            "f1_macro": float(f1_score(y, predicted, labels=LABELS, average="macro", zero_division=0))}


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def save_plot(path):
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def describe_training(frame, figures):
    """EDA uses the training partition only; no test-driven design choices."""
    engineered = FeatureEngineer().fit_transform(frame)
    outliers = {}
    for column in NUMERIC:
        values = engineered[column].dropna()
        q1, q3 = values.quantile([0.25, 0.75])
        iqr = q3 - q1
        outliers[column] = int(((values < q1 - 1.5 * iqr) | (values > q3 + 1.5 * iqr)).sum())
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5))
    for axis, column in zip(axes, NUMERIC):
        sns.histplot(engineered[column], ax=axis, bins=30, color="#147d92")
        axis.set_title(f"Training {column}")
    fig.suptitle("Synthetic demonstration data — training partition")
    save_plot(figures / "training_distributions.png")
    plt.figure(figsize=(6, 4))
    sns.countplot(data=frame, x=TARGET, order=LABELS, color="#147d92")
    plt.title("Training class balance — synthetic labels")
    save_plot(figures / "class_balance.png")
    plt.figure(figsize=(5, 4))
    sns.heatmap(engineered[NUMERIC].corr(), annot=True, vmin=-1, vmax=1, cmap="vlag")
    plt.title("Training numeric correlations (synthetic)")
    save_plot(figures / "correlations.png")
    return {"training_rows": len(frame), "missing_values": frame.isna().sum().astype(int).to_dict(),
            "class_counts": frame[TARGET].value_counts().to_dict(), "iqr_outlier_counts": outliers,
            "outlier_policy": "Flag only; retain plausible synthetic extremes. No test-derived clipping.",
            "missing_policy": "Median numeric imputation fitted independently within each CV fold; explicit unknown categories."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA_PATH)
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    reports, figures, artifacts = (args.output / name for name in ["reports", "reports/figures", "artifacts"])
    for folder in [reports, figures, artifacts]:
        folder.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(args.data)
    frame = load_clean(args.data)
    train_idx, test_idx = train_test_split(np.arange(len(frame)), test_size=0.2,
                                          random_state=SEED, stratify=frame[TARGET])
    X_train, X_test = frame.iloc[train_idx][RAW_FEATURES], frame.iloc[test_idx][RAW_FEATURES]
    y_train, y_test = frame.iloc[train_idx][TARGET], frame.iloc[test_idx][TARGET]
    audit = describe_training(frame.iloc[train_idx], figures)
    audit.update(raw_rows=len(raw), clean_rows=len(frame), duplicate_rows_removed=len(raw)-len(frame),
                 test_rows=len(test_idx), train_test_row_overlap=int(len(set(train_idx) & set(test_idx))))
    write_json(reports / "data_audit.json", audit)
    write_json(reports / "split_indices.json", {"seed": SEED, "train": train_idx.tolist(), "test": test_idx.tolist(),
                                              "dataset_sha256": digest(args.data)})
    candidates = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=SEED),
        "Decision Tree": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=SEED),
        "Random Forest": RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_leaf=5,
                                                n_jobs=1, random_state=SEED),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, max_depth=2,
                                                        learning_rate=0.05, random_state=SEED),
    }
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    rows = []
    for name, estimator in candidates.items():
        print(f"Cross-validating {name}...", flush=True)
        results = cross_validate(make_pipeline(estimator), X_train, y_train, cv=cv, n_jobs=1,
                                 scoring=["accuracy", "precision_macro", "recall_macro", "f1_macro"],
                                 error_score="raise")
        row = {"model": name}
        for metric in ["accuracy", "precision_macro", "recall_macro", "f1_macro"]:
            row[f"cv_{metric}_mean"] = float(results[f"test_{metric}"].mean())
            row[f"cv_{metric}_std"] = float(results[f"test_{metric}"].std())
        rows.append(row)
    # Deterministic tie break: prefer earlier, simpler candidate in insertion order.
    comparison = pd.DataFrame(rows).sort_values("cv_f1_macro_mean", ascending=False, kind="stable")
    comparison.to_csv(reports / "model_comparison.csv", index=False)
    winner = comparison.iloc[0]["model"]
    pipeline = make_pipeline(candidates[winner]).fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    test_metrics = metrics(y_test, predictions)
    baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
    baseline_metrics = metrics(y_test, baseline.predict(X_test))
    report = classification_report(y_test, predictions, labels=LABELS, output_dict=True, zero_division=0)
    write_json(reports / "classification_report.json", report)
    matrix = confusion_matrix(y_test, predictions, labels=LABELS)
    plt.figure(figsize=(6, 4))
    sns.heatmap(matrix, annot=True, fmt="d", xticklabels=LABELS, yticklabels=LABELS, cmap="Blues")
    plt.xlabel("Predicted category"); plt.ylabel("True synthetic category")
    plt.title(f"Held-out synthetic test set — {winner}")
    save_plot(figures / "confusion_matrix.png")
    plt.figure(figsize=(8, 4))
    plt.barh(comparison.model, comparison.cv_f1_macro_mean, xerr=comparison.cv_f1_macro_std, color="#147d92")
    plt.xlabel("Training CV macro-F1 (mean ± fold standard deviation)")
    plt.xlim(0, 1); plt.title("Model selection uses training folds only")
    save_plot(figures / "model_comparison.png")
    # Descriptive uncertainty conditional on this split; not external validation.
    rng = np.random.default_rng(SEED)
    y_array = y_test.to_numpy()
    boot = []
    for _ in range(500):
        selected = rng.integers(0, len(y_array), len(y_array))
        boot.append(f1_score(y_array[selected], predictions[selected], labels=LABELS, average="macro", zero_division=0))
    interval = np.quantile(boot, [0.025, 0.975]).tolist()
    # Descriptive subgroup checks do not prove fairness, especially on invented data.
    groups = FeatureEngineer().fit_transform(X_test)
    subgroup_rows = []
    for attribute in ["smoker", "age_group", "city_tier", "occupation"]:
        for group, positions in groups.groupby(attribute).indices.items():
            subgroup_rows.append({"attribute": attribute, "group": str(group), "n": len(positions),
                                  **metrics(y_array[positions], predictions[positions])})
    pd.DataFrame(subgroup_rows).to_csv(reports / "subgroup_metrics.csv", index=False)
    joblib.dump(pipeline, artifacts / "pipeline.joblib", compress=3)
    metadata = {
        "model_version": MODEL_VERSION, "estimator": winner,
        "dataset_kind": "synthetic_demonstration", "dataset_sha256": digest(args.data),
        "pipeline_sha256": digest(artifacts / "pipeline.joblib"), "seed": SEED,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "input_features": RAW_FEATURES, "classes": pipeline.classes_.tolist(),
        "selection_metric": "5-fold training CV macro-F1", "feature_rules_version": "1.0.0-demo",
        "test_metrics": test_metrics, "dummy_test_metrics": baseline_metrics,
        "test_f1_macro_bootstrap_95_interval": interval,
        "train_rows": len(train_idx), "test_rows": len(test_idx),
        "versions": {name: version(name) for name in ["numpy", "pandas", "scikit-learn", "joblib", "pydantic", "fastapi"]},
        "candidate_parameters": {name: estimator.get_params() for name, estimator in candidates.items()},
        "limitation": "Educational synthetic-label classifier. No real premium or underwriting validity; probabilities are uncalibrated model scores.",
    }
    write_json(artifacts / "metadata.json", metadata)
    example = dict(age=35, weight=72.0, height=1.75, income_lpa=12.0, smoker=False, city="Pune", occupation="private_job")
    probabilities = pipeline.predict_proba(pd.DataFrame([example]))[0]
    write_json(reports / "example_prediction.json", {"request": example,
                "predicted_category": str(pipeline.predict(pd.DataFrame([example]))[0]),
                "probabilities": dict(zip(pipeline.classes_, probabilities.tolist()))})
    print(json.dumps({"selected_model": winner, "test_metrics": test_metrics,
                      "dummy_test_metrics": baseline_metrics}, indent=2))


if __name__ == "__main__":
    main()
