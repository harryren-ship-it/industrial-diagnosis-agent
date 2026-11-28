"""Train-only normal innovations, lagged relations, specialists and causal fusion."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import joblib
import numpy as np
from sklearn.linear_model import Ridge
from models.te_multiscale import MultiscaleTEModel, feature_views
from models.te_optimized import decision_scores

WEAK = np.array([0, 3, 9, 15])
COUNTS = {'multirel': 2886, 'residual': 2258, 'hybrid': 4208}


class NormalInnovations:
    """Standardized AR(1,5,10) trained on normal fit runs only."""
    def fit(self, arrays):
        rows = np.concatenate(arrays).astype(np.float64)
        self.mean = rows.mean(axis=0)
        self.scale = rows.std(axis=0)
        self.scale[self.scale < 1e-8] = 1.
        xx, yy = [], []
        for arr in arrays:
            z = (arr - self.mean) / self.scale
            t = np.arange(10, len(arr), 5)
            xx.append(np.concatenate([z[t - lag] for lag in (1, 5, 10)], axis=1))
            yy.append(z[t])
        xx, yy = np.concatenate(xx), np.concatenate(yy)
        self.regressor = Ridge(alpha=100.).fit(xx, yy)
        resid = yy - self.regressor.predict(xx)
        self.resid_scale = resid.std(axis=0)
        self.resid_scale[self.resid_scale < 1e-6] = 1.
        r = resid / self.resid_scale
        cov = np.cov(r, rowvar=False)
        cov = .9 * cov + .1 * np.eye(52)
        self.precision = np.linalg.inv(cov)
        return self

    def features(self, arr, starts):
        blocks = np.asarray(arr, np.float64)[starts[:, None] + np.arange(100)]
        z = (blocks - self.mean) / self.scale
        xx = np.concatenate([z[:, 10-lag:100-lag] for lag in (1, 5, 10)], axis=2)
        r = (z[:, 10:] - self.regressor.predict(xx.reshape(-1, 156)).reshape(-1, 90, 52)) / self.resid_scale
        left, right = r[:, :-1] - r[:, :-1].mean(1, keepdims=True), r[:, 1:] - r[:, 1:].mean(1, keepdims=True)
        denom = np.sqrt((left**2).sum(1) * (right**2).sum(1))
        lag1 = np.divide((left*right).sum(1), denom, out=np.zeros_like(denom), where=denom > 1e-10)
        v = [r.mean(1), r.std(1), np.abs(r).mean(1), np.quantile(np.abs(r), .95, axis=1),
             r[:, 45:].mean(1)-r[:, :45].mean(1), np.abs(np.cumsum(r, axis=1)).max(1)/np.sqrt(90),
             lag1, r[:, -25:].mean(1)]
        e = np.einsum('ntv,vw,ntw->nt', r, self.precision, r, optimize=True) / 52
        residual = np.concatenate([np.stack(v, axis=2).reshape(len(starts), -1),
                                   np.stack([e.mean(1), e.std(1), e.max(1), np.quantile(e, .95, axis=1)], axis=1)], axis=1)
        lagged = []
        for lag in (1, 5):
            # Past manipulated variables versus later measured variables.
            a, b = z[:, :-lag, 41:], z[:, lag:, :41]
            a, b = a-a.mean(1, keepdims=True), b-b.mean(1, keepdims=True)
            d = np.sqrt((a*a).sum(1)[:, :, None] * (b*b).sum(1)[:, None, :])
            cross = np.einsum('nti,ntj->nij', a, b, optimize=True)
            lagged.append(np.divide(cross, d, out=np.zeros_like(d), where=d > 1e-10).reshape(len(starts), -1))
        return np.concatenate([residual, *lagged], axis=1).astype(np.float32)

    def views(self, arr):
        old, starts = feature_views(arr)
        if not len(starts):
            raise ValueError('At least 100 finite rows of 52 physical variables are required.')
        extra = self.features(arr, starts)
        views = {'multirel': old['multirel'],
                 'residual': np.concatenate([old['dynamic'], extra], axis=1),
                 'hybrid': np.concatenate([old['multirel'], extra], axis=1)}
        assert extra.shape[1] == 1322
        for k, n in COUNTS.items():
            if views[k].shape != (len(starts), n) or not np.isfinite(views[k]).all():
                raise ValueError('Invalid advanced features: ' + k)
        return views, old, starts


def causal_ewma(scores, groups, alpha):
    out = np.asarray(scores, dtype=np.float64).copy()
    if alpha:
        for i in range(1, len(out)):
            if groups[i] == groups[i-1]:
                out[i] = alpha * out[i-1] + (1-alpha) * out[i]
    return out


def stack_features(base, main):
    return np.concatenate([np.log(np.clip(base, 1e-8, 1)), np.log(np.clip(main, 1e-8, 1))], axis=1)


def combine(base, main, weak, pair, recipe, groups, stacker=None):
    if recipe.get('stack', False):
        p = stacker.predict_proba(stack_features(base, main))
    else:
        w = recipe['main_weight']
        p = (1-w)*base + w*main
    p = p.copy()
    a = recipe.get('weak_alpha', 0.)
    if a:
        mass = p[:, WEAK].sum(1, keepdims=True)
        p[:, WEAK] = (1-a)*p[:, WEAK] + a*mass*weak
    a = recipe.get('pair_alpha', 0.)
    if a:
        mask = np.isin(p.argmax(1), [12, 18])
        group = p[mask][:, [12, 18]]
        p[np.ix_(mask, [12, 18])] = (1-a)*group + a*group.sum(1, keepdims=True)*pair[mask]
    return causal_ewma(decision_scores(p, recipe['normal_weight']), groups, recipe.get('ewma', 0.))


class AdvancedTEModel:
    def __init__(self, baseline, transform, mains, profile, weak, pair, recipe, stacker=None):
        self.baseline, self.transform = baseline, transform
        self.mains, self.profile = mains, profile
        self.weak, self.pair, self.recipe, self.stacker = weak, pair, recipe, stacker

    def predict_views(self, views, old, groups):
        main = np.mean([m.predict_proba(views[self.profile]) for m in self.mains], axis=0)
        # 最终冻结配方中 main_weight=1、weak_alpha=pair_alpha=0。
        # 对这条实际运行链路不再计算零权重的历史基线和专家模型，
        # 同时允许重训脚本保存仅含必需组件的精简模型。
        needs_base = bool(self.recipe.get('stack', False) or self.recipe.get('main_weight', 1.) != 1.)
        base = self.baseline.predict_views(old)[0] if needs_base else main
        weak = (self.weak.predict_proba(views['hybrid'])
                if self.recipe.get('weak_alpha', 0.) else None)
        pair = (self.pair.predict_proba(views['hybrid'])
                if self.recipe.get('pair_alpha', 0.) else None)
        return combine(base, main, weak, pair, self.recipe, groups, self.stacker)

    def predict_matrix(self, arr):
        views, old, starts = self.transform.views(arr)
        scores = self.predict_views(views, old, np.zeros(len(starts), dtype=int))
        return {'starts': starts, 'prediction': scores.argmax(1), 'decision_scores': scores}

    def save(self, folder):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, folder/'model.joblib', compress=3)
        m = {'contract_version': 6, 'input_contract': 'te_physical_52_v1', 'feature_counts': COUNTS,
             'window_size': 100, 'step_size': 50, 'recipe': self.recipe, 'profile': self.profile,
             'temporal_context': '100-point completed windows; optional EWMA uses only earlier completed windows, reset per run',
             'decision_score_is_calibrated_probability': False,
             'payload_sha256': hashlib.sha256((folder/'model.joblib').read_bytes()).hexdigest()}
        (folder/'model_manifest.json').write_text(json.dumps(m, indent=2), encoding='utf-8')

    @classmethod
    def load(cls, folder):
        folder = Path(folder)
        m = json.loads((folder/'model_manifest.json').read_text(encoding='utf-8'))
        if m.get('contract_version') != 6 or m.get('input_contract') != 'te_physical_52_v1' or m.get('feature_counts') != COUNTS:
            raise ValueError('Incompatible physical-52 advanced model contract.')
        if hashlib.sha256((folder/'model.joblib').read_bytes()).hexdigest() != m['payload_sha256']:
            raise ValueError('Model checksum mismatch.')
        model = joblib.load(folder/'model.joblib')
        if not isinstance(model, cls) or model.recipe != m['recipe']:
            raise ValueError('Model manifest mismatch.')
        return model
