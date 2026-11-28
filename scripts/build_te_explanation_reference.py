"""Build the explanation reference from normal Training runs 1..120 only."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'code'))
from features.te_window import build_baseline, FEATURE_KEYS


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def write(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT/'data/te_explanation_train')
    parser.add_argument('--out', type=Path, default=ROOT/'results/models/te_explanation')
    args = parser.parse_args()
    if args.out.resolve() == (ROOT/'results/models/te_advanced').resolve():
        raise ValueError('解释参照不能写入冻结分类模型目录')
    source_manifest = args.source/'manifest.json'
    source = json.loads(source_manifest.read_text(encoding='utf-8'))
    if source.get('split') != 'train' or source.get('input_contract') != 'te_physical_52_v1':
        raise ValueError('来源必须是 te_physical_52_v1 正常训练数据；测试数据禁止拟合参照')
    entry = next(e for e in source['files'] if int(e['fault']) == 0)
    source_file = args.source/entry['file']
    if sha(source_file) != entry['sha256']:
        raise ValueError('来源正常训练文件哈希不匹配')
    with np.load(source_file) as z:
        runs = z['runs'].astype(int)
        mask = np.isin(runs, np.arange(1, 121))
        selected_runs = runs[mask]
        values = z['values'][mask].astype(np.float32)
    if sorted(selected_runs.tolist()) != list(range(1, 121)) or values.shape != (120, 500, 52):
        raise ValueError('必须提供完整的正常 Training runs1..120，每条500点、52物理变量')
    if not np.isfinite(values).all():
        raise ValueError('正常训练数据含非有限值')
    # Retain the small normal-only training subset so the shipped reference is reproducible.
    data_dir = ROOT/'data/te_explanation_train'
    data_dir.mkdir(parents=True, exist_ok=True)
    dataset = data_dir/'IDV0.npz'
    np.savez_compressed(dataset, values=values, runs=selected_runs.astype(np.int32), fault=np.int32(0))
    data_manifest = dict(split='train', input_contract='te_physical_52_v1',
                         purpose='explanation reference only; not classifier retraining',
                         source_doi=source.get('source_doi', '10.7910/DVN/6C3JR1'),
                         files=[dict(file='IDV0.npz', fault=0, runs=selected_runs.tolist(), rows_per_run=500, sha256=sha(dataset))])
    write(data_dir/'manifest.json', data_manifest)
    baseline = build_baseline(values.astype(np.float64), 100, 50)
    args.out.mkdir(parents=True, exist_ok=True)
    payload = args.out/'reference.npz'
    np.savez_compressed(payload, mean=baseline['mean'], std=baseline['std'],
                        scalar=np.array([100, 50, baseline['n_windows']], dtype=np.int64))
    names = json.loads((ROOT/'data/te_fault_names.json').read_text(encoding='utf-8'))
    manifest = dict(input_contract='te_physical_52_v1', training_split='train',
                    training_fault=0, training_runs=selected_runs.tolist(),
                    training_trajectories=120, training_windows=baseline['n_windows'],
                    source_dataset='data/te_explanation_train',
                    dataset_manifest_sha256=sha(data_dir/'manifest.json'),
                    payload_sha256=sha(payload), feature_keys=list(FEATURE_KEYS),
                    fault_names=names, score_meaning='五项窗口统计相对于正常训练窗口分布的平均绝对标准化偏离；非根因或概率')
    write(args.out/'reference_manifest.json', manifest)
    print(json.dumps({'trajectories':120,'windows':baseline['n_windows'],
                      'physical_means':baseline['mean'][:4,0].tolist(),
                      'reference':str(payload)}, ensure_ascii=False))


if __name__ == '__main__':
    main()
