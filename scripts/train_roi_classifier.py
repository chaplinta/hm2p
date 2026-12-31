"""Model search of June 2026 for the ROI classifier. Not the script in use.

``scripts/fit_roi_classifier.py`` is the script in use. It fits the classifier from
the reviewed training tables and writes the model files in
``sourcedata/trackers/suite2p/`` (``roi_classifier_xgb.ubj``,
``roi_classifier_xgb.json``, ``roi_classifier_medians.npy``). This script is kept
as the record of the search that gave the hyper-parameters in
``hm2p.extraction.roi_classifier_fit``.

Two of the three files this script writes have the names of model files in use
(``roi_classifier_xgb.json``, ``roi_classifier_medians.npy``). The output folder
is therefore a required option, and the script stops before the search if a file
it would write already exists in that folder::

    python scripts/train_roi_classifier.py --out-dir results/roi-classifier-search

What the search does: train and compare soma/dend/artefact classifiers on legacy
Suite2p labels.

Reads the dual-run legacy Suite2p data from /data/s2p/, constructs 3-way
labels, extracts the 26-feature set, and trains two classifiers with Optuna:

1. Logistic Regression (StandardScaler + balanced class weights)
2. XGBoost (softmax multi-class, sample weights for class balancing)

Evaluation:
- 80/20 stratified train/test split (test held out entirely)
- Optuna with 5-fold stratified CV on the train set (50 trials)
- Final evaluation on the held-out test set

References
----------
Pachitariu et al. 2017. "Suite2p: beyond 10,000 neurons with standard
two-photon microscopy." bioRxiv. doi:10.1101/061507.

Chen & Guestrin. 2016. "XGBoost: A Scalable Tree Boosting System."
KDD 2016. doi:10.1145/2939672.2939785.

Akiba et al. 2019. "Optuna: A Next-generation Hyperparameter Optimization
Framework." KDD 2019. doi:10.1145/3292500.3330701.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from hm2p.extraction.roi_training_data import S2P_ROOT, load_all_sessions, load_session_data
from hm2p.extraction.soma_features import FEATURE_COLUMNS

if TYPE_CHECKING:
    # optuna and xgboost are imported where the search uses them, so that the
    # output-folder check can be imported without them: optuna is not among the
    # project's dependencies, and xgboost does not load on every machine.
    import optuna

log = logging.getLogger("hm2p.train_roi_classifier")


LABEL_NAMES = ["artefact", "soma", "dend"]
RANDOM_STATE = 42
N_OPTUNA_TRIALS = 50
N_CV_FOLDS = 5
# Files written by main(). The second and third have the names of model files in use
# in sourcedata/trackers/suite2p/ (written there by scripts/fit_roi_classifier.py).
OUTPUT_FILES = (
    "roi_classifier_xgb.joblib",
    "roi_classifier_xgb.json",
    "roi_classifier_medians.npy",
)


# ---------------------------------------------------------------------------
# Output folder
# ---------------------------------------------------------------------------


def output_paths(out_dir: Path) -> dict[str, Path]:
    """Paths of the output files in *out_dir*, by file name; stops if one exists.

    Nothing is written over an existing file. This keeps the model files in use
    intact even if their folder is given as *out_dir*.
    """
    paths = {name: Path(out_dir) / name for name in OUTPUT_FILES}
    existing = [str(path) for path in paths.values() if path.exists()]
    if existing:
        raise SystemExit(
            "not writing over existing file(s): "
            + ", ".join(existing)
            + ". Give --out-dir a folder that does not hold them. The script in use for "
            "the model files is scripts/fit_roi_classifier.py."
        )
    return paths


def build_parser() -> argparse.ArgumentParser:
    """Command-line options; the output folder has no default."""
    parser = argparse.ArgumentParser(
        description="Model search of June 2026 for the ROI classifier "
        "(the script in use is scripts/fit_roi_classifier.py)."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="folder for the model, the metadata and the medians; stops if one of "
        "these files already exists there",
    )
    return parser


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


# load_session_data / load_all_sessions live in hm2p.extraction.roi_training_data
# (shared with the classification QC report); re-exported here for existing callers.
__all__ = ["load_all_sessions", "load_session_data"]


# ---------------------------------------------------------------------------
# Feature importance
# ---------------------------------------------------------------------------


def get_feature_importance(clf, feature_names: list[str]) -> pd.DataFrame:
    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
    elif hasattr(clf, "named_steps"):
        lr = clf.named_steps.get("clf")
        if lr is not None and hasattr(lr, "coef_"):
            imp = np.abs(lr.coef_).mean(axis=0)
        else:
            return pd.DataFrame()
    else:
        return pd.DataFrame()

    return (
        pd.DataFrame(
            {
                "feature": feature_names,
                "importance": imp,
            }
        )
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Optuna objectives
# ---------------------------------------------------------------------------


def logreg_objective(
    trial: optuna.Trial,
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    cv: StratifiedKFold,
) -> float:
    C = trial.suggest_float("C", 1e-4, 100.0, log=True)

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=C,
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )

    scores = cross_val_score(
        pipe,
        X_train,
        y_train,
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )
    return scores.mean()


def xgboost_objective(
    trial: optuna.Trial,
    X_train: np.ndarray,
    y_train: np.ndarray,
    sample_weights: np.ndarray,
    cv: StratifiedKFold,
) -> float:
    from xgboost import XGBClassifier

    params = {
        "n_estimators": trial.suggest_int("n_estimators", 50, 300),
        "max_depth": trial.suggest_int("max_depth", 3, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
    }

    scores = []
    for train_idx, val_idx in cv.split(X_train, y_train):
        clf = XGBClassifier(
            **params,
            objective="multi:softmax",
            num_class=3,
            eval_metric="mlogloss",
            random_state=RANDOM_STATE,
            n_jobs=1,  # single-threaded per fold; parallelism via Optuna
        )
        clf.fit(
            X_train[train_idx],
            y_train[train_idx],
            sample_weight=sample_weights[train_idx],
        )
        y_pred = clf.predict(X_train[val_idx])
        f1 = f1_score(
            y_train[val_idx],
            y_pred,
            labels=[0, 1, 2],
            average="macro",
            zero_division=0,
        )
        scores.append(f1)

    return np.mean(scores)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    # Checked before the data are read: the search takes long, and a refusal at the
    # end would lose it.
    output_paths(args.out_dir)

    import optuna
    from xgboost import XGBClassifier

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    # ------------------------------------------------------------------
    # Load data
    # ------------------------------------------------------------------
    log.info("Loading sessions from %s", S2P_ROOT)
    t0 = time.time()
    X, y, groups = load_all_sessions()
    t_load = time.time() - t0

    n_sessions = len(np.unique(groups))
    counts = {LABEL_NAMES[i]: int((y == i).sum()) for i in range(3)}
    log.info(
        "Loaded %d ROIs from %d sessions in %.1fs: %s",
        len(y),
        n_sessions,
        t_load,
        counts,
    )

    nan_counts = X.isna().sum()
    if nan_counts.any():
        log.info("NaN counts per feature:\n%s", nan_counts[nan_counts > 0].to_string())

    # ------------------------------------------------------------------
    # Train/test split
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    log.info(
        "Train: %d ROIs (%s)",
        len(y_train),
        {LABEL_NAMES[i]: int((y_train == i).sum()) for i in range(3)},
    )
    log.info(
        "Test:  %d ROIs (%s)",
        len(y_test),
        {LABEL_NAMES[i]: int((y_test == i).sum()) for i in range(3)},
    )

    train_medians = X_train.median()
    X_train = X_train.fillna(train_medians)
    X_test = X_test.fillna(train_medians)

    # Class weights for XGBoost
    class_counts_train = np.bincount(y_train, minlength=3)
    n_train = len(y_train)
    class_weights = n_train / (3 * class_counts_train)
    sample_weights_train = np.array([class_weights[label] for label in y_train])

    cv = StratifiedKFold(n_splits=N_CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    # ------------------------------------------------------------------
    # Try W&B
    # ------------------------------------------------------------------
    wandb_available = False
    try:
        import wandb

        wandb.init(
            project="hm2p-roi-classifier",
            config={
                "n_sessions": n_sessions,
                "n_rois_total": len(y),
                "n_rois_train": len(y_train),
                "n_rois_test": len(y_test),
                "n_features": len(FEATURE_COLUMNS),
                "feature_names": list(FEATURE_COLUMNS),
                "class_counts": counts,
                "n_optuna_trials": N_OPTUNA_TRIALS,
            },
            tags=["roi-classifier", "optuna", "26-features"],
        )
        wandb_available = True
        log.info("W&B run: %s", wandb.run.url)
    except Exception as e:
        log.warning("W&B not available (%s) — printing results only.", e)

    # ------------------------------------------------------------------
    # 1. Logistic Regression
    # ------------------------------------------------------------------
    log.info("\n" + "=" * 60)
    log.info("Logistic Regression — Optuna (%d trials)", N_OPTUNA_TRIALS)
    log.info("=" * 60)

    t0 = time.time()
    lr_study = optuna.create_study(
        direction="maximize",
        study_name="logreg",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    lr_study.optimize(
        lambda trial: logreg_objective(trial, X_train, y_train, cv),
        n_trials=N_OPTUNA_TRIALS,
    )
    lr_time = time.time() - t0

    lr_best = lr_study.best_params
    log.info("  Best params: %s", lr_best)
    log.info("  Best CV F1 macro: %.4f (%.1fs)", lr_study.best_value, lr_time)

    lr_final = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "clf",
                LogisticRegression(
                    C=lr_best["C"],
                    class_weight="balanced",
                    solver="lbfgs",
                    max_iter=2000,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    lr_final.fit(X_train, y_train)

    lr_pred = lr_final.predict(X_test)
    lr_f1 = f1_score(y_test, lr_pred, labels=[0, 1, 2], average="macro", zero_division=0)
    lr_f1_per = f1_score(y_test, lr_pred, labels=[0, 1, 2], average=None, zero_division=0)
    lr_cm = confusion_matrix(y_test, lr_pred, labels=[0, 1, 2])
    lr_report = classification_report(
        y_test, lr_pred, labels=[0, 1, 2], target_names=LABEL_NAMES, zero_division=0
    )

    log.info(
        "  Test F1 macro: %.4f  (art=%.3f, soma=%.3f, dend=%.3f)",
        lr_f1,
        lr_f1_per[0],
        lr_f1_per[1],
        lr_f1_per[2],
    )
    log.info("\n%s", lr_report)
    log.info("  Confusion matrix:\n%s", lr_cm)

    lr_importance = get_feature_importance(lr_final, list(FEATURE_COLUMNS))
    if len(lr_importance) > 0:
        log.info("\n  Feature importance:\n%s", lr_importance.to_string(index=False))

    # ------------------------------------------------------------------
    # 2. XGBoost
    # ------------------------------------------------------------------
    log.info("\n" + "=" * 60)
    log.info("XGBoost — Optuna (%d trials)", N_OPTUNA_TRIALS)
    log.info("=" * 60)

    # Convert to numpy for XGBoost CV (avoids DataFrame overhead per fold)
    X_train_np = X_train.values
    y_train_np = y_train

    t0 = time.time()
    xgb_study = optuna.create_study(
        direction="maximize",
        study_name="xgboost",
        sampler=optuna.samplers.TPESampler(seed=RANDOM_STATE),
    )
    xgb_study.optimize(
        lambda trial: xgboost_objective(trial, X_train_np, y_train_np, sample_weights_train, cv),
        n_trials=N_OPTUNA_TRIALS,
        n_jobs=4,  # parallel Optuna trials; each XGB fit is single-threaded
    )
    xgb_time = time.time() - t0

    xgb_best = xgb_study.best_params
    log.info("  Best params: %s", xgb_best)
    log.info("  Best CV F1 macro: %.4f (%.1fs)", xgb_study.best_value, xgb_time)

    xgb_final = XGBClassifier(
        **xgb_best,
        objective="multi:softmax",
        num_class=3,
        eval_metric="mlogloss",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    xgb_final.fit(X_train_np, y_train_np, sample_weight=sample_weights_train)

    xgb_pred = xgb_final.predict(X_test.values)
    xgb_f1 = f1_score(y_test, xgb_pred, labels=[0, 1, 2], average="macro", zero_division=0)
    xgb_f1_per = f1_score(y_test, xgb_pred, labels=[0, 1, 2], average=None, zero_division=0)
    xgb_cm = confusion_matrix(y_test, xgb_pred, labels=[0, 1, 2])
    xgb_report = classification_report(
        y_test, xgb_pred, labels=[0, 1, 2], target_names=LABEL_NAMES, zero_division=0
    )

    log.info(
        "  Test F1 macro: %.4f  (art=%.3f, soma=%.3f, dend=%.3f)",
        xgb_f1,
        xgb_f1_per[0],
        xgb_f1_per[1],
        xgb_f1_per[2],
    )
    log.info("\n%s", xgb_report)
    log.info("  Confusion matrix:\n%s", xgb_cm)

    xgb_importance = get_feature_importance(xgb_final, list(FEATURE_COLUMNS))
    if len(xgb_importance) > 0:
        log.info("\n  Feature importance:\n%s", xgb_importance.to_string(index=False))

    # ------------------------------------------------------------------
    # W&B logging
    # ------------------------------------------------------------------
    if wandb_available:
        import wandb

        for name, study, f1, f1_per, cm, importance, t_elapsed in [
            ("logreg", lr_study, lr_f1, lr_f1_per, lr_cm, lr_importance, lr_time),
            ("xgboost", xgb_study, xgb_f1, xgb_f1_per, xgb_cm, xgb_importance, xgb_time),
        ]:
            wandb.log(
                {
                    f"{name}/best_cv_f1_macro": study.best_value,
                    f"{name}/test_f1_macro": f1,
                    f"{name}/test_f1_artefact": f1_per[0],
                    f"{name}/test_f1_soma": f1_per[1],
                    f"{name}/test_f1_dend": f1_per[2],
                    f"{name}/best_params": study.best_params,
                    f"{name}/train_time_s": t_elapsed,
                }
            )
            cm_table = wandb.Table(
                columns=[""] + [f"pred_{n}" for n in LABEL_NAMES],
                data=[[f"true_{LABEL_NAMES[i]}"] + cm[i].tolist() for i in range(3)],
            )
            wandb.log({f"{name}/confusion_matrix": cm_table})
            if len(importance) > 0:
                imp_table = wandb.Table(dataframe=importance)
                wandb.log(
                    {
                        f"{name}/feature_importance": wandb.plot.bar(
                            imp_table, "feature", "importance", title=f"{name} Feature Importance"
                        )
                    }
                )
        wandb.log(
            {
                "best_model": "xgboost" if xgb_f1 > lr_f1 else "logreg",
                "best_test_f1_macro": max(lr_f1, xgb_f1),
            }
        )
        wandb.finish()

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    log.info("\n" + "=" * 60)
    log.info("COMPARISON SUMMARY (held-out test set)")
    log.info("=" * 60)
    log.info(
        "  LogReg:  CV=%.4f  Test=%.4f (art=%.3f soma=%.3f dend=%.3f)  params=%s",
        lr_study.best_value,
        lr_f1,
        lr_f1_per[0],
        lr_f1_per[1],
        lr_f1_per[2],
        lr_best,
    )
    log.info(
        "  XGBoost: CV=%.4f  Test=%.4f (art=%.3f soma=%.3f dend=%.3f)  params=%s",
        xgb_study.best_value,
        xgb_f1,
        xgb_f1_per[0],
        xgb_f1_per[1],
        xgb_f1_per[2],
        xgb_best,
    )
    log.info("  Winner: %s", "XGBoost" if xgb_f1 > lr_f1 else "Logistic Regression")

    # ------------------------------------------------------------------
    # Save champion model
    # ------------------------------------------------------------------
    import json

    import joblib

    # Checked a second time: a file may have appeared during the search.
    paths = output_paths(args.out_dir)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    model_path = paths["roi_classifier_xgb.joblib"]
    meta_path = paths["roi_classifier_xgb.json"]
    medians_path = paths["roi_classifier_medians.npy"]

    # Save model
    joblib.dump(xgb_final, model_path)
    log.info("Saved XGBoost model to %s", model_path)

    # Save NaN-fill medians (needed at inference time)
    np.save(medians_path, train_medians.values)
    log.info("Saved train medians to %s", medians_path)

    # Save metadata
    meta = {
        "version": "1.0",
        "model_type": "XGBClassifier",
        "n_features": len(FEATURE_COLUMNS),
        "feature_names": list(FEATURE_COLUMNS),
        "label_names": LABEL_NAMES,
        "label_encoding": {"artefact": 0, "soma": 1, "dend": 2},
        "n_training_rois": len(y_train),
        "n_test_rois": len(y_test),
        "class_counts_train": {LABEL_NAMES[i]: int((y_train == i).sum()) for i in range(3)},
        "test_f1_macro": float(xgb_f1),
        "test_f1_per_class": {LABEL_NAMES[i]: float(xgb_f1_per[i]) for i in range(3)},
        "best_params": xgb_best,
        "optuna_trials": N_OPTUNA_TRIALS,
        "random_state": RANDOM_STATE,
        "median_feature_names": list(FEATURE_COLUMNS),
    }
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    log.info("Saved metadata to %s", meta_path)

    return 0


if __name__ == "__main__":
    sys.exit(main())
