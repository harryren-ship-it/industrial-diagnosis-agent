"""Training-only physical-52 reference for TE variable explanations."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


class ExplanationReference:
    """Keep the explanation reference separate from classification and old CSVs."""

    def __init__(self, baseline: dict, names: dict, manifest: dict):
        self.baseline = baseline
        self.names = {int(k): str(v) for k, v in names.items()}
        self.manifest = manifest

    def fault_name(self, label: int) -> str:
        return self.names.get(int(label), f"IDV{label}")

    @classmethod
    def load(cls, directory) -> 'ExplanationReference':
        folder = Path(directory)
        manifest_path = folder / 'reference_manifest.json'
        if not manifest_path.is_file():
            raise ValueError('异常解释需要物理52变量训练正常参照；请先运行 scripts/build_te_explanation_reference.py')
        manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
        if manifest.get('input_contract') != 'te_physical_52_v1' or manifest.get('training_split') != 'train':
            raise ValueError('异常解释参照必须仅由正确的物理52变量正常训练数据拟合')
        payload = folder / 'reference.npz'
        if hashlib.sha256(payload.read_bytes()).hexdigest() != manifest['payload_sha256']:
            raise ValueError('异常解释参照哈希不匹配')
        with np.load(payload) as z:
            mean, std = z['mean'], z['std']
            scalar = z['scalar']
        if mean.shape != (52, 5) or std.shape != (52, 5) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std <= 0).any():
            raise ValueError('异常解释参照形状或数值不合法')
        baseline = dict(mean=mean, std=std, window_size=int(scalar[0]),
                        step_size=int(scalar[1]), n_windows=int(scalar[2]),
                        feature_keys=manifest['feature_keys'])
        return cls(baseline, manifest['fault_names'], manifest)
