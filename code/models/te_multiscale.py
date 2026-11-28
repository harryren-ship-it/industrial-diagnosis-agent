"""Physical-52 TE features and ensembles, using completed 100-point windows."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import joblib
import numpy as np

from models.te_optimized import decision_scores
from models.te_refined import feature_views as original_views

INPUT_CONTRACT = "te_physical_52_v1"
FEATURE_COUNTS = {"basic": 260, "extended": 520, "dynamic": 936,
                  "relational": 2262, "multiscale": 1560, "multirel": 2886}
WEAK_CLASSES = np.array([0, 3, 9, 15])


def feature_views(arr, window_size=100, step_size=50):
    if window_size != 100 or step_size < 1:
        raise ValueError("This feature contract requires 100-point windows and a positive stride.")
    arr = np.asarray(arr, dtype=np.float64)
    views, starts = original_views(arr, window_size, step_size)
    views["basic"] = views["extended"].reshape(-1, 52, 10)[:, :, :5].reshape(-1, 260)
    if not len(starts):
        return {k: np.empty((0, v), np.float32) for k, v in FEATURE_COUNTS.items()}, starts
    blocks = arr[starts[:, None] + np.arange(window_size)[None, :]]
    additions = []
    full_mean = blocks.mean(axis=1)
    for size in (25, 50):
        tail = blocks[:, -size:]
        centered_time = np.arange(size) - (size - 1) / 2
        slope = np.einsum("ntv,t->nv", tail, centered_time) / (centered_time ** 2).sum()
        half = size // 2
        values = [tail.mean(axis=1), tail.std(axis=1, ddof=1), slope,
                  tail[:, -half:].mean(axis=1) - tail[:, :half].mean(axis=1),
                  np.diff(tail, axis=1).std(axis=1, ddof=1),
                  tail.mean(axis=1) - full_mean]
        additions.append(np.stack(values, axis=2).reshape(len(starts), -1))
    extra = np.concatenate(additions, axis=1)
    views["multiscale"] = np.concatenate([views["dynamic"], extra], axis=1).astype(np.float32)
    views["multirel"] = np.concatenate([views["relational"], extra], axis=1).astype(np.float32)
    for profile, count in FEATURE_COUNTS.items():
        if views[profile].shape != (len(starts), count) or not np.isfinite(views[profile]).all():
            raise ValueError(f"Invalid feature matrix: {profile}")
    return views, starts


def apply_specialist(proba, specialist_proba, alpha):
    """Redistribute existing weak-group probability mass; retain other classes."""
    result = np.array(proba, dtype=np.float64, copy=True)
    group = result[:, WEAK_CLASSES]
    result[:, WEAK_CLASSES] = ((1 - alpha) * group +
                              alpha * group.sum(axis=1, keepdims=True) * specialist_proba)
    return result


class MultiscaleTEModel:
    def __init__(self, components, specs, weights, normal_weight=1., specialist=None,
                 specialist_spec=None, specialist_alpha=0., window_size=100, step_size=50):
        self.components, self.specs = components, specs
        weights = np.asarray(weights, dtype=np.float64)
        if len(components) != len(specs) or len(weights) != len(specs) or not len(specs):
            raise ValueError("Invalid components/specifications/weights.")
        if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
            raise ValueError("Invalid mixture weights.")
        if not np.isfinite(normal_weight) or normal_weight <= 0 or not 0 <= specialist_alpha <= 1:
            raise ValueError("Invalid decision weights.")
        self.weights = weights / weights.sum()
        self.normal_weight = float(normal_weight)
        self.specialist, self.specialist_spec = specialist, specialist_spec
        self.specialist_alpha = float(specialist_alpha)
        self.window_size, self.step_size = int(window_size), int(step_size)

    def predict_views(self, views):
        proba = sum(w * model.predict_proba(views[spec["profile"]])
                    for w, model, spec in zip(self.weights, self.components, self.specs))
        if self.specialist is not None:
            local = self.specialist.predict_proba(views[self.specialist_spec["profile"]])
            proba = apply_specialist(proba, local, self.specialist_alpha)
        return proba, decision_scores(proba, self.normal_weight)

    def predict_matrix(self, arr):
        views, starts = feature_views(arr, self.window_size, self.step_size)
        if not len(starts):
            raise ValueError("Input is shorter than one completed window.")
        proba, scores = self.predict_views(views)
        return {"starts": starts, "raw_proba": proba, "decision_scores": scores,
                "raw_prediction": proba.argmax(axis=1), "prediction": scores.argmax(axis=1)}

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        payload = directory / "components.joblib"
        joblib.dump({"components": self.components, "specialist": self.specialist}, payload, compress=3)
        manifest = {"contract_version": 5, "input_contract": INPUT_CONTRACT,
                    "canonical_variables": [f"xmeas_{i}" for i in range(1, 42)] + [f"xmv_{i}" for i in range(1, 12)],
                    "feature_counts": FEATURE_COUNTS, "window_size": self.window_size,
                    "step_size": self.step_size, "specs": self.specs, "weights": self.weights.tolist(),
                    "normal_weight": self.normal_weight, "specialist_spec": self.specialist_spec,
                    "specialist_alpha": self.specialist_alpha,
                    "payload_sha256": hashlib.sha256(payload.read_bytes()).hexdigest(),
                    "decision_score_is_calibrated_probability": False,
                    "temporal_context": "Current completed 100-point window only, including its 25/50-point suffixes."}
        (directory / "model_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, directory):
        directory = Path(directory)
        m = json.loads((directory / "model_manifest.json").read_text(encoding="utf-8"))
        if m.get("contract_version") != 5 or m.get("input_contract") != INPUT_CONTRACT or m.get("feature_counts") != FEATURE_COUNTS:
            raise ValueError("Incompatible TE input/feature contract; use physical-52 multiscale weights.")
        payload = directory / "components.joblib"
        if hashlib.sha256(payload.read_bytes()).hexdigest() != m["payload_sha256"]:
            raise ValueError("Model payload hash mismatch.")
        saved = joblib.load(payload)
        if len(saved["components"]) != len(m["specs"]):
            raise ValueError("Invalid model component count.")
        for model, spec in zip(saved["components"], m["specs"]):
            if model.n_features_in_ != FEATURE_COUNTS[spec["profile"]] or not np.array_equal(model.classes_, np.arange(21)):
                raise ValueError("Invalid model feature count or labels.")
        specialist = saved["specialist"]
        if specialist is not None:
            if specialist.n_features_in_ != FEATURE_COUNTS[m["specialist_spec"]["profile"]] or not np.array_equal(specialist.classes_, np.arange(4)):
                raise ValueError("Invalid specialist contract.")
        return cls(saved["components"], m["specs"], m["weights"], m["normal_weight"],
                   specialist, m["specialist_spec"], m["specialist_alpha"], m["window_size"], m["step_size"])
