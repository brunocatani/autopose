"""Search, persist and push grasp poses.

    python -m autopose.run search 0001F90A 000211C4 [--restarts 8 --iterations 120 --workers 22]
    python -m autopose.run search --all            # every object with a spec
    python -m autopose.run push 0001F90A           # needs the editor running

Search runs every (object, restart) pair as an independent job on a process
pool; each object keeps its best restart.
"""
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from . import assets, cmaes, editor
from .config import DATA, ROOT
from .grasp import GraspModel, Spec
from .rig import quat_to_matrix

RESULTS = DATA / 'results'
SPECS = ROOT / 'specs'
GRAB_PROXY = assets.GRAB_PROXY
VIEWS = ('palm', 'back', 'side', 'opposite_side', 'iso', 'iso_reverse')


SIGMA = np.array([0.35, 0.35, 0.35, 0.8, 0.8, 0.8, 0.3, 0.3, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2])
_MODELS = {}


def _model(form_id):
    if form_id not in _MODELS:
        spec = Spec.load(SPECS / f'{form_id}.json')
        triangles, name = assets.load(form_id)
        _MODELS[form_id] = (GraspModel(triangles, spec), name)
    return _MODELS[form_id]


def _restart(form_id, seed, iterations):
    """One CMA-ES run from a random start near the spec's placement (pool worker)."""
    model, _ = _model(form_id)
    rng = np.random.default_rng(seed)
    x0 = np.concatenate([rng.normal(0, 0.25, 3), rng.normal(0, 0.6, 3), rng.normal(0, 0.15, 3), rng.normal(0, 0.1, 5)])
    x, fx = cmaes.minimize(model.evaluate, x0, SIGMA, iterations=iterations, rng=rng)
    return form_id, seed, x, fx


def _save(form_id, x):
    model, name = _model(form_id)
    energy, detail = model.evaluate(x, detail=True)
    result = {'form_id': form_id, 'name': name, 'energy': energy, 'x': x.tolist(), 'spec': model.spec.data, **detail}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f'{form_id}.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def search(form_ids, restarts=8, iterations=120, seed=0, workers=None, log=print):
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    jobs = [(f, seed * 1000 + r) for f in form_ids for r in range(restarts)]
    best = {}
    started = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = [pool.submit(_restart, f, s, iterations) for f, s in jobs]
        remaining = {f: restarts for f in form_ids}
        for future in as_completed(futures):
            form_id, s, x, fx = future.result()
            log(f'{form_id} seed {s}: energy {fx:.3f} ({time.time() - started:.0f}s)')
            if form_id not in best or fx < best[form_id][1]:
                best[form_id] = (x, fx)
            remaining[form_id] -= 1
            if remaining[form_id] == 0:
                r = _save(form_id, best[form_id][0])
                log(f'{form_id} done: ' + json.dumps({k: r[k] for k in ('energy', 'terms', 'curls')}))
    return best


def editor_placement(result):
    """Convert (rotation, anchor position) to Offset Maker's translate/rotation."""
    q = np.array(result['rotation'], float)
    r = quat_to_matrix(q)
    anchor = np.array(result['spec']['anchor'], float)
    translate = np.array(result['position'], float) - r @ anchor - GRAB_PROXY
    return translate.tolist(), (q / np.linalg.norm(q)).tolist()


def push(form_id, note=None):
    """Load the result into the editor as a needs_review draft and render the six review views."""
    result = json.loads((RESULTS / f'{form_id}.json').read_text(encoding='utf-8'))
    if editor.call('status')['dirty']:
        raise editor.EditorError('Current document has unsaved edits; refusing to switch items')
    editor.call('open_item', {'id': form_id})
    if editor.call('status')['review'] == 'offline_reviewed':
        raise editor.EditorError(f'{form_id} is owner-reviewed; autopose never overwrites it')
    translate, rotation = editor_placement(result)
    editor.edit('set_object_pose', {'translate': translate, 'rotation': rotation})
    editor.edit('set_joints', {'joints': [{'index': i, 'rotation': [float(c) for c in j]} for i, j in enumerate(result['joints'])]})
    renders = [editor.call('render', {'view': v, 'zoom': 1.4})['path'] for v in VIEWS]
    text = note or f"autopose draft (energy {result['energy']:.2f}); not owner-approved. {result['spec'].get('intent', '')}"
    editor.edit('set_review_state', {'state': 'needs_review', 'note': text})
    editor.call('save')
    return renders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('search', 'push'))
    parser.add_argument('form_ids', nargs='*')
    parser.add_argument('--all', action='store_true', help='every object with a spec')
    parser.add_argument('--restarts', type=int, default=8)
    parser.add_argument('--iterations', type=int, default=120)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=None)
    args = parser.parse_args()
    form_ids = sorted(p.stem for p in SPECS.glob('*.json')) if args.all else args.form_ids
    if args.command == 'search':
        search(form_ids, args.restarts, args.iterations, args.seed, args.workers, log=lambda m: print(m, flush=True))
    else:
        for form_id in form_ids:
            print('\n'.join(push(form_id)))


if __name__ == '__main__':
    main()
