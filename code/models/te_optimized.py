"""Isolated TE candidate models with a versioned feature and decision contract."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from xgboost import XGBClassifier

from features.te_window import window_features, vectorize


def extract_features(arr, window_size=100, step_size=50, profile="basic"):
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 52 or not np.isfinite(arr).all():
        raise ValueError("Expected a finite matrix with 52 ordered TE process variables.")
    feats, starts = window_features(arr, window_size, step_size)
    if profile == "basic":
        return vectorize(feats), starts
    if profile != "extended":
        raise ValueError(f"Unknown feature profile: {profile}")
    if not len(starts):
        return np.empty((0, 520), dtype=np.float32), starts
    blocks = arr[starts[:, None] + np.arange(window_size)[None, :]]
    quantiles = np.quantile(blocks, [0.1, 0.5, 0.9], axis=1).transpose(1, 2, 0)
    diff_std = np.diff(blocks, axis=1).std(axis=1, ddof=1)
    left, right = blocks[:, :-1], blocks[:, 1:]
    left = left - left.mean(axis=1, keepdims=True)
    right = right - right.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(left * left, axis=1) * np.sum(right * right, axis=1))
    lag1 = np.divide(np.sum(left * right, axis=1), denom,
                     out=np.zeros_like(denom), where=denom > 1e-12)
    extras = np.concatenate([quantiles, diff_std[..., None], lag1[..., None]], axis=2)
    return vectorize(np.concatenate([feats, extras], axis=2)), starts


def candidate_catalog(baseline_params, seed, threads=4):
    base = {**baseline_params, "random_state": seed, "n_jobs": threads, "verbosity": 0}
    regularized = {**base, "max_depth": 3, "learning_rate": 0.05,
                   "min_child_weight": 4, "reg_lambda": 5.0}
    return [
        {"name": "xgb_baseline", "kind": "xgb", "profile": "basic", "params": base},
        {"name": "xgb_regularized", "kind": "xgb", "profile": "basic", "params": regularized},
        {"name": "xgb_extended", "kind": "xgb", "profile": "extended", "params": regularized},
        {"name": "extra_trees", "kind": "extra_trees", "profile": "basic",
         "params": {"n_estimators": 500, "min_samples_leaf": 2, "max_features": 0.7,
                    "random_state": seed, "n_jobs": threads}},
        {"name": "svc_rbf", "kind": "svc", "profile": "basic",
         "params": {"C": 10.0, "gamma": "scale", "probability": True, "random_state": seed}},
        {"name": "svc_rbf_extended", "kind": "svc", "profile": "extended",
         "params": {"C": 10.0, "gamma": "scale", "probability": True, "random_state": seed}},
    ]


def make_estimator(spec):
    kind, params = spec["kind"], spec["params"]
    if kind == "xgb":
        return XGBClassifier(**params)
    if kind == "extra_trees":
        return ExtraTreesClassifier(**params)
    if kind == "svc":
        return make_pipeline(StandardScaler(), SVC(**params))
    raise ValueError(kind)


def decision_scores(proba, normal_weight=1.0):
    scores = np.asarray(proba, dtype=np.float64).copy()
    scores[:, 0] *= normal_weight
    return scores / scores.sum(axis=1, keepdims=True)


class OptimizedTEModel:
    """Persist the fitted estimator with its exact preprocessing and policy."""

    def __init__(self, estimator, spec, normal_weight=1.0, window_size=100, step_size=50):
        self.estimator = estimator
        self.spec = spec
        self.normal_weight = float(normal_weight)
        self.window_size, self.step_size = int(window_size), int(step_size)

    def predict_matrix(self, arr):
        X, starts = extract_features(arr, self.window_size, self.step_size, self.spec["profile"])
        if not len(starts):
            raise ValueError("Input is shorter than one feature window.")
        proba = self.estimator.predict_proba(X)
        scores = decision_scores(proba, self.normal_weight)
        return {"starts": starts, "raw_proba": proba, "decision_scores": scores,
                "raw_prediction": proba.argmax(axis=1), "prediction": scores.argmax(axis=1)}

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.estimator, directory / "estimator.joblib", compress=3)
        manifest = {"contract_version": 1, "n_vars": 52, "feature_profile": self.spec["profile"],
                    "n_features": 260 if self.spec["profile"] == "basic" else 520,
                    "window_size": self.window_size, "step_size": self.step_size,
                    "normal_weight": self.normal_weight, "candidate": self.spec,
                    "decision_score_is_calibrated_probability": False}
        (directory / "model_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        if self.spec["kind"] == "xgb":
            self.estimator.save_model(str(directory / "xgb_fault_classifier.json"))

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        manifest = json.loads((directory / "model_manifest.json").read_text(encoding="utf-8"))
        if manifest["contract_version"] != 1 or manifest["n_vars"] != 52:
            raise ValueError("Unsupported TE model contract.")
        estimator = joblib.load(directory / "estimator.joblib")
        expected = 260 if manifest["feature_profile"] == "basic" else 520
        if estimator.n_features_in_ != expected or manifest["n_features"] != expected:
            raise ValueError("Feature contract and fitted model differ.")
        if not np.array_equal(estimator.classes_, np.arange(21)):
            raise ValueError("Expected ordered labels 0..20.")
        return cls(estimator, manifest["candidate"], manifest["normal_weight"],
                   manifest["window_size"], manifest["step_size"])
