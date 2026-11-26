"""Validation-only inference interventions; never modifies saved model weights.

full: repeat original prediction path as a comparability check.
no_context: alpha=0 in memory, preserving learned local correction.
no_adapter: alpha=beta=0 in memory, preserving the trained backbone/neck.
These are inference interventions, NOT retrained architectural ablations.
"""
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

import torch
from ultralytics import YOLO
import ultralytics
from lumen_mamba.model import LumenModel
from tinylight_mamba.eval_extra.ap_by_bucket import predict_all, split_images


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def apply_intervention(adapter, intervention):
    before = {'alpha': adapter.alpha.item(), 'beta': adapter.beta.item()}
    with torch.no_grad():
        if intervention in ('no_context', 'no_adapter'):
            adapter.alpha.zero_()
        if intervention == 'no_adapter':
            adapter.beta.zero_()
    return before


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tiny-root', required=True)
    p.add_argument('--weights', required=True)
    p.add_argument('--data', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--intervention', choices=['full', 'no_context', 'no_adapter'], required=True)
    a = p.parse_args()
    out = Path(a.output); out.mkdir(parents=True, exist_ok=True)
    lock = open(out / '.lock', 'w'); fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    state = out / 'status.json'
    if state.exists():
        old = json.loads(state.read_text())
        if old['status'] == 'SUCCESS':
            print('SKIP SUCCESS', out, flush=True); return
        raise RuntimeError('Existing incomplete diagnostic; inspect before retry in a new folder')
    atomic_json(state, {'status': 'RUNNING', 'pid': os.getpid(), 'started_at': datetime.datetime.now(datetime.timezone.utc).isoformat()})
    try:
        weights = Path(a.weights).resolve(); checksum = digest(weights)
        model = YOLO(str(weights))
        if not isinstance(model.model, LumenModel) or model.model.lumen_adapter is None:
            raise TypeError('Expected trained LUMEN adapter checkpoint')
        adapter = model.model.lumen_adapter
        before = apply_intervention(adapter, a.intervention)
        images = split_images(Path(a.data), 'val')
        meta = {'model': str(weights), 'checkpoint_sha256': checksum,
                'data_yaml': str(Path(a.data).resolve()), 'data_sha256': digest(a.data),
                'split': 'val', 'imgsz': 1536, 'conf': .001, 'nms_iou': .7,
                'ultralytics': ultralytics.__version__, 'names': model.names,
                'params': sum(p.numel() for p in model.model.parameters()),
                'intervention': a.intervention, 'adapter_before': before,
                'seed': a.seed, 'physical_gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),
                'script_sha256': digest(__file__),
                'interpretation': 'Inference intervention; backbone remains trained with adapter; not retrained ablation'}
        atomic_json(out / 'manifest.json', meta)
        start = time.perf_counter()
        preds = predict_all(model, images, .001, .7, 1536)
        meta['ms_per_image'] = 1000 * (time.perf_counter() - start) / len(images)
        payload = {'meta': meta, 'images': [{'path': key, 'boxes': [[*map(float, box), float(conf), int(cls)] for conf, cls, box in boxes]} for key, boxes in preds.items()]}
        atomic_json(out / 'predictions.json', payload)
        scorer_path = Path(a.tiny_root) / 'scripts/score_predictions.py'
        spec = importlib.util.spec_from_file_location('shared_scorer', scorer_path)
        scorer = importlib.util.module_from_spec(spec); spec.loader.exec_module(scorer)
        result = scorer.score(payload)
        result['seed'] = a.seed
        result['context_transform'] = 'adapter_' + a.intervention
        result['provenance'].update(meta)
        result['provenance']['scorer_sha256'] = digest(scorer_path)
        if a.intervention == 'full':
            reference_path = weights.parent.parent / 'val_shared/metrics_scorer.json'
            reference = json.loads(reference_path.read_text())['metrics']
            differences = {'map50': abs(result['metrics']['map50'] - reference['map50']),
                           'tiny_ap50_cls': abs(result['metrics']['ap_by_bucket_cls']['tiny'] - reference['ap_by_bucket_cls']['tiny'])}
            result['reference_check'] = differences
            if max(differences.values()) > 1e-4:
                atomic_json(out / 'metrics_noncomparable.json', result)
                raise RuntimeError(f'Full inference differs from reference: {differences}')
        if digest(weights) != checksum:
            raise RuntimeError('Source checkpoint changed during diagnostic')
        atomic_json(out / 'metrics_scorer.json', result)
        atomic_json(state, {'status': 'SUCCESS', 'n_images': len(images), 'elapsed_seconds': time.perf_counter() - start,
                            'finished_at': datetime.datetime.now(datetime.timezone.utc).isoformat()})
        print('SUCCESS', a.intervention, result['metrics']['map50'], result['metrics']['ap_by_bucket_cls']['tiny'], flush=True)
    except BaseException as exc:
        atomic_json(state, {'status': 'FAILED', 'error': repr(exc)})
        raise


if __name__ == '__main__':
    main()
