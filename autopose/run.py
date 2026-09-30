"""Search, persist and push grasp poses.

    python -m autopose.run search 0001F90A --hands right left [--restarts 12 --iterations 150]
    python -m autopose.run search --all --hands right left     # every spec (hand-written or auto)
    python -m autopose.run push 0001F90A --hands left          # needs the editor running
    python -m autopose.run push-catalog --hands right left     # batch-approve newer results

Search runs every (mesh, hand, restart) job on a process pool and keeps each
mesh/hand's best restart; existing results are skipped unless --force, so an
interrupted run resumes. A spec is keyed by the mesh's representative form ID;
hand-written specs in specs/ override generated ones in specs/auto/.
"""
import argparse
import json
import os
import time
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from . import assets, catalog, cmaes, editor, handedness
from .config import DATA, ROOT
from .grasp import GraspModel, Spec
from .rig import Rig, quat_to_matrix

RESULTS = DATA / 'results'
SPECS = ROOT / 'specs'
AUTO_SPECS = SPECS / 'auto'
VIEWS = ('palm', 'back', 'side', 'opposite_side', 'iso', 'iso_reverse')
HANDS = ('right', 'left')
SIGMA = np.array([0.35, 0.35, 0.35, 0.8, 0.8, 0.8, 0.3, 0.3, 0.3, 0.2, 0.2, 0.2, 0.2, 0.2])
PROXY_OFFSET = np.array([0.5, -1.0, 0.0])
_MODELS = OrderedDict()
AUTOPOSE_APPROVAL = 'autopose pose, blanket-approved'
AUTOPOSE_DRAFT = 'autopose draft'


def spec_path(spec_id):
    manual = SPECS / f'{spec_id}.json'
    return manual if manual.exists() else AUTO_SPECS / f'{spec_id}.json'


def result_path(spec_id, hand):
    return RESULTS / f'{spec_id}.{hand}.json'


def load_spec(spec_id, hand, triangles):
    """The mesh's spec for one hand; the left one is placed from the right hand's searched pose."""
    data = json.loads(spec_path(spec_id).read_text(encoding='utf-8'))
    if hand == 'left':
        right = result_path(spec_id, 'right')
        data = handedness.left_spec(data, triangles, json.loads(right.read_text(encoding='utf-8'))
                                    if right.exists() else None)
    return Spec(data, hand)


def grab_proxy(hand):
    """Offset Maker proxyOrigin: finger-base mean (its /6 included), y = -0.25, plus the proxy offset."""
    rest = Rig(hand).rest
    p = rest[0::3].sum(0) / 6.0
    p[1] = -0.25
    return p + PROXY_OFFSET


def _model(spec_id, hand):
    key = (spec_id, hand)
    if key not in _MODELS:
        triangles, name = assets.load(spec_id)
        spec = load_spec(spec_id, hand, triangles)
        _MODELS[key] = (GraspModel(triangles, spec), name)
        while len(_MODELS) > 3:
            _MODELS.popitem(last=False)
    _MODELS.move_to_end(key)
    return _MODELS[key]


def _restart(spec_id, hand, seed, iterations):
    """One CMA-ES run from a random start near the spec's placement (pool worker)."""
    model, _ = _model(spec_id, hand)
    rng = np.random.default_rng(seed)
    x0 = np.concatenate([rng.normal(0, 0.25, 3), rng.normal(0, 0.6, 3), rng.normal(0, 0.15, 3), rng.normal(0, 0.1, 5)])
    x, fx = cmaes.minimize(model.evaluate, x0, SIGMA, iterations=iterations, rng=rng)
    return spec_id, hand, seed, x, fx


def _save(spec_id, hand, x):
    model, name = _model(spec_id, hand)
    energy, detail = model.evaluate(x, detail=True)
    result = {'form_id': spec_id, 'hand': hand, 'name': name, 'energy': energy, 'x': x.tolist(),
              'spec': model.spec.data, **detail}
    RESULTS.mkdir(parents=True, exist_ok=True)
    result_path(spec_id, hand).write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def search(spec_ids, hands=HANDS, restarts=12, iterations=150, seed=0, workers=None, force=False, log=print,
           unlock=False):
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    pairs = [(s, h) for s, h in catalog.unlocked(spec_ids, hands, unlock, log) if force or not result_path(s, h).exists()]
    # Object-major job order keeps consecutive jobs on the same mesh, so worker caches hit.
    jobs = [(s, h, seed * 1000 + r) for s, h in pairs for r in range(restarts)]
    if not jobs:
        return {}
    best, remaining = {}, {p: restarts for p in pairs}
    started = time.time()
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
        futures = [pool.submit(_restart, s, h, r, iterations) for s, h, r in jobs]
        for future in as_completed(futures):
            try:
                spec_id, hand, _, x, fx = future.result()
            except Exception as error:                              # one bad mesh must not stop the batch
                log(f'job failed: {error!r}')
                continue
            key = (spec_id, hand)
            if key not in best or fx < best[key][1]:
                best[key] = (x, fx)
            remaining[key] -= 1
            if remaining[key] == 0:
                r = _save(spec_id, hand, best[key][0])
                done = sum(1 for v in remaining.values() if v == 0)
                log(f'{spec_id} {hand} done {done}/{len(pairs)} energy {r["energy"]:.2f} ({time.time() - started:.0f}s)')
    return best


def editor_placement(result):
    """Convert (rotation, anchor position) to Offset Maker's translate/rotation for the result's hand."""
    q = np.array(result['rotation'], float)
    r = quat_to_matrix(q)
    anchor = np.array(result['spec']['anchor'], float)
    translate = np.array(result['position'], float) - r @ anchor - grab_proxy(result.get('hand', 'right'))
    return translate.tolist(), (q / np.linalg.norm(q)).tolist()


def approval_note(result):
    return (f"{AUTOPOSE_APPROVAL} by the owner on 2026-09-29 without per-item review "
            f"(energy {result['energy']:.2f}). {result['spec'].get('intent', '')}")[:512]


def push(form_id, hand='right', spec_id=None, approve=False, render=True, note=None):
    """Write a result into a form's project for one hand. Approval needs the six fresh
    review renders, so approve implies render. Never touches protected poses or reviewed
    ones, except autopose's own blanket-approved poses, which a newer search replaces."""
    spec_id = spec_id or form_id
    result = json.loads(result_path(spec_id, hand).read_text(encoding='utf-8'))
    if (form_id, hand) in catalog.protected():
        raise editor.EditorError(f'{form_id} {hand} is a protected draft')
    if editor.call('status')['dirty']:
        raise editor.EditorError('Current document has unsaved edits; refusing to switch items')
    editor.call('open_item', {'id': form_id})
    editor.edit('select_hand', {'hand': hand})
    status = editor.call('status')
    if status['review'] == 'offline_reviewed' and not status.get('reviewNote', '').startswith(AUTOPOSE_APPROVAL):
        editor.call('save')
        raise editor.EditorError(f'{form_id} {hand} is already reviewed; autopose never overwrites it')
    translate, rotation = editor_placement(result)
    editor.edit('set_object_pose', {'translate': translate, 'rotation': rotation})
    editor.edit('set_joints', {'joints': [{'index': i, 'rotation': [float(c) for c in j]} for i, j in enumerate(result['joints'])]})
    renders = [editor.call('render', {'view': v, 'zoom': 1.4})['path'] for v in VIEWS] if (render or approve) else []
    intent = result['spec'].get('intent', '')
    if approve:
        text = note or approval_note(result)
        editor.edit('set_review_state', {'state': 'offline_reviewed', 'note': text})
    else:
        text = note or f"{AUTOPOSE_DRAFT} (energy {result['energy']:.2f}); not owner-approved. {intent}"
        editor.edit('set_review_state', {'state': 'needs_review', 'note': text})
    editor.call('save')
    return renders


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('search', 'push', 'push-catalog'))
    parser.add_argument('ids', nargs='*')
    parser.add_argument('--all', action='store_true', help='every mesh with a spec')
    parser.add_argument('--hands', nargs='+', default=['right'], choices=HANDS)
    parser.add_argument('--restarts', type=int, default=12)
    parser.add_argument('--iterations', type=int, default=150)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--unlock', action='store_true', help='also search specs listed in locked-poses.md')
    parser.add_argument('--approve', action='store_true')
    args = parser.parse_args()
    log = lambda m: print(m, flush=True)
    if args.command == 'search':
        ids = args.ids
        if args.all:
            ids = sorted({p.stem for p in SPECS.glob('*.json')} | {p.stem for p in AUTO_SPECS.glob('*.json')})
        search(ids, args.hands, args.restarts, args.iterations, args.seed, args.workers, args.force, log, args.unlock)
    elif args.command == 'push':
        for form_id in args.ids:
            for hand in args.hands:
                log('\n'.join(push(form_id, hand, approve=args.approve)))
    else:
        from .batch import push_catalog
        push_catalog(args.hands, log=log)


if __name__ == '__main__':
    main()
