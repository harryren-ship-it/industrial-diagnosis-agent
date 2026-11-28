"""TE window-local dynamics, pairwise relations, and reproducible ensembles."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np

from models.te_optimized import extract_features, decision_scores, make_estimator


FEATURE_COUNTS = {"extended": 520, "dynamic": 936, "relational": 2262}


def feature_views(arr, window_size=100, step_size=50):
    """Use only the current completed window; no trajectory-level fit or future."""
    arr = np.asarray(arr, dtype=np.float64)
    extended, starts = extract_features(arr, window_size, step_size, "extended")
    if window_size < 24:
        raise ValueError("Dynamics features require window_size >= 24.")
    if not len(starts):
        return {key: np.empty((0, n), np.float32) for key, n in FEATURE_COUNTS.items()}, starts
    blocks = arr[starts[:, None] + np.arange(window_size)[None, :]]
    centered = blocks - blocks.mean(axis=1, keepdims=True)
    std = centered.std(axis=1, keepdims=True)
    z = np.divide(centered, std, out=np.zeros_like(centered), where=std > 1e-10)
    mid = window_size // 2
    values = [blocks[:, :mid].std(axis=1, ddof=1),
              blocks[:, mid:].std(axis=1, ddof=1),
              np.abs(np.diff(blocks, axis=1)).mean(axis=1),
              (z ** 3).mean(axis=1), (z ** 4).mean(axis=1) - 3]
    for lag in (5, 10):
        a, b = blocks[:, :-lag], blocks[:, lag:]
        a, b = a - a.mean(axis=1, keepdims=True), b - b.mean(axis=1, keepdims=True)
        denom = np.sqrt((a*a).sum(axis=1) * (b*b).sum(axis=1))
        values.append(np.divide((a*b).sum(axis=1), denom,
                                out=np.zeros_like(denom), where=denom > 1e-10))
    power = np.abs(np.fft.rfft(centered, axis=1)) ** 2
    total = power[:, 1:].sum(axis=1)
    low = power[:, 1:max(2, window_size // 10 + 1)].sum(axis=1)
    values.append(np.divide(low, total, out=np.zeros_like(total), where=total > 1e-10))
    dynamic = np.concatenate([extended, np.stack(values, axis=2).reshape(len(starts), -1)], axis=1).astype(np.float32)
    correlations = np.einsum("ntv,ntw->nvw", z, z, optimize=True) / window_size
    i, j = np.triu_indices(52, k=1)
    relational = np.concatenate([dynamic, correlations[:, i, j]], axis=1).astype(np.float32)
    views = {"extended": extended, "dynamic": dynamic, "relational": relational}
    for key, matrix in views.items():
        if matrix.shape[1] != FEATURE_COUNTS[key] or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid {key} feature matrix.")
    return views, starts


def catalog(base_params, seed, threads=4):
    base = {**base_params, "n_jobs": threads, "random_state": seed, "verbosity": 0,
            "max_depth": 3, "learning_rate": .05, "min_child_weight": 4, "reg_lambda": 5.0}
    specs = []
    for name, profile, depth in [("extended_depth4", "extended", 4),
                                  ("dynamic_depth3", "dynamic", 3),
                                  ("relational_depth3", "relational", 3),
                                  ("relational_depth4", "relational", 4)]:
        specs.append({"name": name, "profile": profile, "kind": "xgb",
                      "training_normal_weight": 1.5, "params": {**base, "max_depth": depth}})
    for profile in ("dynamic", "relational"):
        specs.append({"name": f"{profile}_extra", "profile": profile, "kind": "extra_trees",
                      "training_normal_weight": 1.0,
                      "params": {"n_estimators": 800, "min_samples_leaf": 1,
                                 "max_features": .7 if profile == "dynamic" else .5,
                                 "n_jobs": threads, "random_state": seed}})
    return specs


def fit_component(spec, X, y):
    estimator = make_estimator(spec)
    estimator.fit(X, y, sample_weight=np.where(y == 0, spec["training_normal_weight"], 1.0))
    return estimator


class RefinedTEModel:
    """Version 2: weighted component probabilities, then a normal decision cost."""

    def __init__(self, components, specs, weights, normal_weight, window_size=100, step_size=50):
        self.components, self.specs = components, specs
        self.weights = np.asarray(weights, dtype=np.float64)
        if len(components) != len(specs) or len(specs) != len(weights):
            raise ValueError("Each component needs a specification and weight.")
        if not np.isfinite(self.weights).all() or (self.weights < 0).any() or self.weights.sum() <= 0:
            raise ValueError("Invalid ensemble weights.")
        if not np.isfinite(normal_weight) or normal_weight <= 0:
            raise ValueError("Normal decision weight must be finite and positive.")
        self.weights = self.weights / self.weights.sum()
        self.normal_weight = float(normal_weight)
        self.window_size, self.step_size = int(window_size), int(step_size)

    def predict_views(self, views):
        proba = sum(weight * estimator.predict_proba(views[spec["profile"]])
                    for weight, estimator, spec in zip(self.weights, self.components, self.specs))
        return proba, decision_scores(proba, self.normal_weight)

    def predict_matrix(self, arr):
        views, starts = feature_views(arr, self.window_size, self.step_size)
        if not len(starts):
            raise ValueError("Input is shorter than one feature window.")
        proba, scores = self.predict_views(views)
        return {"starts": starts, "raw_proba": proba, "decision_scores": scores,
                "raw_prediction": proba.argmax(axis=1), "prediction": scores.argmax(axis=1)}

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.components, directory / "components.joblib", compress=3)
        manifest = {"contract_version": 2, "n_vars": 52, "window_size": self.window_size,
                    "step_size": self.step_size, "specs": self.specs, "weights": self.weights.tolist(),
                    "normal_weight": self.normal_weight, "feature_counts": FEATURE_COUNTS,
                    "decision_score_is_calibrated_probability": False,
                    "temporal_context": "current completed window only; no smoothing or future samples"}
        (directory / "model_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        manifest = json.loads((directory / "model_manifest.json").read_text(encoding="utf-8"))
        if manifest["contract_version"] != 2 or manifest["n_vars"] != 52 or manifest["feature_counts"] != FEATURE_COUNTS:
            raise ValueError("Unsupported TE model contract.")
        components = joblib.load(directory / "components.joblib")
        for estimator, spec in zip(components, manifest["specs"]):
            if estimator.n_features_in_ != FEATURE_COUNTS[spec["profile"]]:
                raise ValueError("Feature count mismatch.")
            if not np.array_equal(estimator.classes_, np.arange(21)):
                raise ValueError("Expected ordered labels 0..20.")
        return cls(components, manifest["specs"], manifest["weights"], manifest["normal_weight"],
                   manifest["window_size"], manifest["step_size"])
