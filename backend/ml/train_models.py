
from pathlib import Path
import json
import time

import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
    f1_score
)


# ============================================================
# 1. CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parents[1]

DATA_PATH = (
    BASE_DIR / "dataset" / "processed" / "features"
    / "features_scheme_agnostic.csv"
)

OUTPUT_DIR = BASE_DIR / "models" / "phase5"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TARGET = "label"

METADATA_COLUMNS = [
    "url",
    "canonical_url",
    "hostname_group",
    "type",
    "label",
    "fold_canonical",
    "split_canonical",
    "fold_hostname",
    "split_hostname"
]

CLASS_NAMES = {
    0: "benign",
    1: "defacement",
    2: "malware",
    3: "phishing"
}


# ============================================================
# 2. LOAD AND VALIDATE DATA
# ============================================================

def load_dataset():

    print("\nLoading feature dataset...")

    df = pd.read_csv(DATA_PATH)

    required_columns = METADATA_COLUMNS + [
        "label",
        "split_canonical",
        "split_hostname"
    ]

    missing = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing columns: {missing}")

    feature_columns = [
        col for col in df.columns
        if col not in METADATA_COLUMNS
    ]

    X = df[feature_columns].copy()
    y = df[TARGET].copy()

    if not all(
        pd.api.types.is_numeric_dtype(X[col])
        for col in feature_columns
    ):
        raise ValueError("Non-numeric feature detected.")

    if X.isnull().any().any():
        raise ValueError("Missing feature values detected.")

    if not np.isfinite(X.to_numpy(dtype=np.float64)).all():
        raise ValueError("Infinite feature values detected.")

    if set(y.unique()) != set(CLASS_NAMES.keys()):
        raise ValueError("Unexpected target class mapping.")

    print(f"Dataset loaded: {len(df):,} rows")
    print(f"Feature count: {len(feature_columns)}")
    print(f"Classes: {CLASS_NAMES}")

    return df, X, y, feature_columns


# ============================================================
# 3. BUILD MODELS
# ============================================================

def build_models():

    return {

        "logistic_regression": Pipeline([
            ("scaler", RobustScaler()),
            ("model", LogisticRegression(
                class_weight="balanced",
                solver="liblinear",
                C=0.1,
                max_iter=1000,
                random_state=RANDOM_STATE
            ))
        ]),

        "decision_tree": DecisionTreeClassifier(
            class_weight="balanced",
            random_state=RANDOM_STATE,
            min_samples_leaf=2
        ),

        "random_forest": RandomForestClassifier(
            n_estimators=100,
            class_weight="balanced",
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=2
        )
    }


# ============================================================
# 4. EVALUATE MODEL
# ============================================================

def evaluate_model(model, X_test, y_test):

    predictions = model.predict(X_test)

    labels = list(CLASS_NAMES.keys())
    target_names = list(CLASS_NAMES.values())

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_test,
            predictions,
            labels=labels,
            zero_division=0
        )
    )

    results = {
        "accuracy": float(
            accuracy_score(y_test, predictions)
        ),

        "macro_precision": float(
            precision_recall_fscore_support(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )[0]
        ),

        "macro_recall": float(
            precision_recall_fscore_support(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )[1]
        ),

        "macro_f1": float(
            f1_score(
                y_test,
                predictions,
                average="macro",
                zero_division=0
            )
        ),

        "weighted_f1": float(
            f1_score(
                y_test,
                predictions,
                average="weighted",
                zero_division=0
            )
        ),

        "per_class": {},

        "confusion_matrix": confusion_matrix(
            y_test,
            predictions,
            labels=labels
        ).tolist(),

        "classification_report": classification_report(
            y_test,
            predictions,
            labels=labels,
            target_names=target_names,
            output_dict=True,
            zero_division=0
        )
    }

    for index, class_id in enumerate(labels):

        class_name = CLASS_NAMES[class_id]

        results["per_class"][class_name] = {
            "precision": float(precision[index]),
            "recall": float(recall[index]),
            "f1": float(f1[index]),
            "support": int(support[index])
        }

    return results


# ============================================================
# 5. SAVE EXPERIMENT
# ============================================================

def save_experiment(
    model,
    model_name,
    split_name,
    metrics,
    feature_columns,
    train_rows,
    test_rows,
    training_seconds
):

    experiment_name = f"{model_name}_{split_name}"

    joblib.dump(
        model,
        OUTPUT_DIR / f"{experiment_name}.joblib"
    )

    with open(
        OUTPUT_DIR / f"{experiment_name}_metrics.json",
        "w"
    ) as file:

        json.dump(metrics, file, indent=4)

    confusion_df = pd.DataFrame(
        metrics["confusion_matrix"],
        index=list(CLASS_NAMES.values()),
        columns=list(CLASS_NAMES.values())
    )

    confusion_df.to_csv(
        OUTPUT_DIR / f"{experiment_name}_confusion_matrix.csv"
    )

    metadata = {
        "model": model_name,
        "split_strategy": split_name,
        "train_rows": train_rows,
        "test_rows": test_rows,
        "training_seconds": round(training_seconds, 2),
        "feature_names": feature_columns,
        "class_mapping": CLASS_NAMES,
        "random_state": RANDOM_STATE
    }

    with open(
        OUTPUT_DIR / f"{experiment_name}_config.json",
        "w"
    ) as file:

        json.dump(metadata, file, indent=4)


# ============================================================
# 6. MAIN TRAINING PIPELINE
# ============================================================

def main():

    print("\n" + "=" * 65)
    print("PHASE 5 - BASELINE MODEL TRAINING")
    print("=" * 65)

    df, X, y, feature_columns = load_dataset()

    all_results = []

    split_strategies = {
        "canonical": "split_canonical",
        "hostname": "split_hostname"
    }

    for split_name, split_column in split_strategies.items():

        print("\n" + "=" * 65)
        print(f"EXPERIMENT: {split_name.upper()} GROUPED SPLIT")
        print("=" * 65)

        train_mask = df[split_column] == "train"
        test_mask = df[split_column] == "test"

        if not train_mask.any() or not test_mask.any():
            raise ValueError(f"Invalid split: {split_name}")

        X_train = X.loc[train_mask]
        X_test = X.loc[test_mask]

        y_train = y.loc[train_mask]
        y_test = y.loc[test_mask]

        if set(y_train.unique()) != set(CLASS_NAMES.keys()):
            raise ValueError(f"Missing training class: {split_name}")

        if set(y_test.unique()) != set(CLASS_NAMES.keys()):
            raise ValueError(f"Missing testing class: {split_name}")

        print(f"Training rows: {len(X_train):,}")
        print(f"Testing rows : {len(X_test):,}")

        models = build_models()

        for model_name, model in models.items():

            print("\n" + "-" * 50)
            print(f"Training: {model_name}")
            print("-" * 50)

            start_time = time.time()

            model.fit(X_train, y_train)

            training_seconds = time.time() - start_time

            print("Training completed. Evaluating...")

            metrics = evaluate_model(
                model,
                X_test,
                y_test
            )

            save_experiment(
                model=model,
                model_name=model_name,
                split_name=split_name,
                metrics=metrics,
                feature_columns=feature_columns,
                train_rows=len(X_train),
                test_rows=len(X_test),
                training_seconds=training_seconds
            )

            summary = {
                "model": model_name,
                "split": split_name,
                "train_rows": len(X_train),
                "test_rows": len(X_test),
                "training_seconds": round(training_seconds, 2),
                "accuracy": metrics["accuracy"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"]
            }

            all_results.append(summary)

            print(f"Training time: {training_seconds:.2f}s")
            print(f"Accuracy: {metrics['accuracy']:.4f}")
            print(f"Macro F1: {metrics['macro_f1']:.4f}")
            print(f"Weighted F1: {metrics['weighted_f1']:.4f}")

    # ========================================================
    # 7. SAVE COMPARISON
    # ========================================================

    results_df = pd.DataFrame(all_results)

    results_df.to_csv(
        OUTPUT_DIR / "baseline_comparison.csv",
        index=False
    )

    experiment_config = {
        "random_state": RANDOM_STATE,
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "class_mapping": CLASS_NAMES,
        "models": [
            "logistic_regression",
            "decision_tree",
            "random_forest"
        ],
        "split_strategies": list(split_strategies.keys())
    }

    with open(
        OUTPUT_DIR / "experiment_config.json",
        "w"
    ) as file:

        json.dump(experiment_config, file, indent=4)

    # ========================================================
    # 8. FINAL SUMMARY
    # ========================================================

    print("\n" + "=" * 65)
    print("PHASE 5 BASELINE EXPERIMENTS COMPLETED")
    print("=" * 65)

    print(results_df.to_string(index=False))

    print(f"\nResults saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
