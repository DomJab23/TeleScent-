"""Fast retrain of the sklearn production pipeline.

Mirrors §1-5 and §8-9 of `scent_classification.ipynb` without the report
figures / PyTorch path. Saves `model/pipeline.joblib`, refreshes
`model/label_encoder.joblib`, and writes a compact diff of CV / holdout
metrics before-vs-after to stdout. The full notebook remains the source
of truth for the academic report; this script exists so feature edits in
`features.py` can be validated end-to-end in seconds.
"""
from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report, f1_score, recall_score
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler

from data_loader import (DEFAULT_CLASSES, grouped_cv_splitter,
                         holdout_test_sessions, load_dataset)
from features import ScentFeatureBuilder

SEED = 42
warnings.filterwarnings("ignore", category=UserWarning)

ROOT = Path(__file__).resolve().parent
MODEL_DIR = ROOT / "model"
MODEL_DIR.mkdir(exist_ok=True)


def make_pipeline(clf):
    return Pipeline([
        ("features", ScentFeatureBuilder()),
        ("imputer",  SimpleImputer(strategy="median")),
        ("scaler",   StandardScaler()),
        ("clf",      clf),
    ])


def compute_sample_weight(y_arr):
    classes, counts = np.unique(y_arr, return_counts=True)
    w = {c: len(y_arr) / (len(classes) * cnt) for c, cnt in zip(classes, counts)}
    return np.array([w[v] for v in y_arr])


def main() -> None:
    ds = load_dataset(classes=DEFAULT_CLASSES)
    print(f"rows={len(ds)}  sessions={ds.groups.nunique()}  "
          f"features_in={list(ds.X.columns)}")

    train_idx, test_idx = holdout_test_sessions(ds, target_frac=0.20,
                                                random_state=SEED)
    X_tr_raw = ds.X.iloc[train_idx].reset_index(drop=True)
    X_te_raw = ds.X.iloc[test_idx].reset_index(drop=True)
    y_tr_str = ds.y.iloc[train_idx].reset_index(drop=True)
    y_te_str = ds.y.iloc[test_idx].reset_index(drop=True)
    groups_tr = ds.groups.iloc[train_idx].reset_index(drop=True)

    le = LabelEncoder().fit(sorted(ds.y.unique()))
    y_tr = le.transform(y_tr_str)
    y_te = le.transform(y_te_str)
    class_names = list(le.classes_)
    pep_idx = class_names.index("peppermint")

    cv = grouped_cv_splitter(n_splits=5, random_state=SEED)

    pipes = {
        "random_forest": make_pipeline(RandomForestClassifier(
            n_estimators=300, min_samples_leaf=2,
            random_state=SEED, n_jobs=-1)),
        "hist_gbm": make_pipeline(HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=300, random_state=SEED)),
    }
    grids = {
        "random_forest": {
            "clf__n_estimators": [200, 400],
            "clf__min_samples_leaf": [1, 2, 4],
        },
        "hist_gbm": {
            "clf__learning_rate": [0.05, 0.1],
            "clf__max_iter": [200, 400],
        },
    }

    results = {}
    for name, pipe in pipes.items():
        t0 = time.perf_counter()
        fit_params = {}
        if name == "hist_gbm":
            fit_params = {"clf__sample_weight": compute_sample_weight(y_tr)}
        gs = GridSearchCV(pipe, grids[name], cv=cv, scoring="f1_macro",
                          n_jobs=1, refit=True)
        gs.fit(X_tr_raw, y_tr, groups=groups_tr, **fit_params)
        results[name] = gs
        print(f"  {name:<14} cv_macro_f1={gs.best_score_:.4f}  "
              f"params={gs.best_params_}  ({time.perf_counter()-t0:.1f}s)")

    sk_best_name = max(results, key=lambda n: results[n].best_score_)
    sk_best_gs = results[sk_best_name]
    sk_best_pipe = sk_best_gs.best_estimator_

    print(f"\nholdout per model (test sessions: "
          f"{sorted(ds.groups.iloc[test_idx].unique())})")
    holdout_per_model = {}
    for name, gs in results.items():
        y_pred = gs.best_estimator_.predict(X_te_raw)
        holdout_per_model[name] = {
            "macro_f1":          float(f1_score(y_te, y_pred, average="macro",
                                                zero_division=0)),
            "accuracy":          float((y_pred == y_te).mean()),
            "peppermint_recall": float(recall_score(
                y_te, y_pred, labels=[pep_idx], average="macro",
                zero_division=0)),
            "peppermint_precision": float(_precision(y_te, y_pred, pep_idx)),
        }
        h = holdout_per_model[name]
        print(f"  {name:<14} macro_f1={h['macro_f1']:.4f}  "
              f"acc={h['accuracy']:.4f}  pep_recall={h['peppermint_recall']:.4f}  "
              f"pep_precision={h['peppermint_precision']:.4f}")

    print(f"\nproduction = {sk_best_name}")
    y_pred = sk_best_pipe.predict(X_te_raw)
    print(classification_report(y_te, y_pred, target_names=class_names,
                                digits=4, zero_division=0))

    joblib.dump(sk_best_pipe, MODEL_DIR / "pipeline.joblib")
    joblib.dump(le,           MODEL_DIR / "label_encoder.joblib")
    (MODEL_DIR / "production.json").write_text(json.dumps({
        "kind":       "sklearn",
        "model_name": sk_best_name,
        "cv_macro_f1": float(sk_best_gs.best_score_),
        "classes":    class_names,
    }, indent=2))

    summary = {
        "classes":       class_names,
        "production":    sk_best_name,
        "cv_macro_f1":   float(sk_best_gs.best_score_),
        "best_params":   sk_best_gs.best_params_,
        "holdout_per_model": holdout_per_model,
        "features_engineered": ScentFeatureBuilder.OUT_COLS,
    }
    (MODEL_DIR / "retrain_quick_metrics.json").write_text(
        json.dumps(summary, indent=2))
    print(f"\nsaved → {MODEL_DIR / 'pipeline.joblib'}")
    print(f"saved → {MODEL_DIR / 'retrain_quick_metrics.json'}")


def _precision(y_true, y_pred, cls):
    tp = int(((y_pred == cls) & (y_true == cls)).sum())
    fp = int(((y_pred == cls) & (y_true != cls)).sum())
    return tp / (tp + fp) if (tp + fp) else 0.0


if __name__ == "__main__":
    main()
