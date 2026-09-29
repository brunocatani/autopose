"""Search, persist and push grasp poses.

    python -m autopose.run search 0001F90A [--restarts 4 --iterations 120]
    python -m autopose.run push 0001F90A          # needs the editor running
"""
import argparse
import json
import time

import numpy as np

from . import assets, cmaes, editor
from .config import DATA, ROOT
from .grasp import GraspModel, Spec
from .rig import quat_to_matrix

RESULTS = DATA / 'results'
SPECS = ROOT / 'specs'
GRAB_PROXY = assets.GRAB_PROXY
VIEWS = ('palm', 'back', 'side', 'opposite_side', 'iso', 'iso_reverse')


def search(form_id, restarts=4, iterations=120, seed=0, log=print):
    spec = Spec.load(SPECS / f'{form_id}.json')
    triangles, name = assets.load(form_id)
    model = GraspModel(triangles, spec)
    rng = np.random.default_rng(seed)
    sigma = np.array([0.35, 0.35, 0.35, 0.8, 0.8, 0.8, 0.3, 0.3, 0.3])
    best = None
    started = time.time()
    for restart in range(restarts):
        x0 = np.concatenate([rng.normal(0, 0.25, 3), rng.normal(0, 0.6, 3), rng.normal(0, 0.15, 3)])
        x, fx = cmaes.minimize(model.evaluate, x0, sigma, iterations=iterations, rng=rng)
        log(f'{form_id} restart {restart}: energy {fx:.3f} ({time.time() - started:.0f}s)')
        if best is None or fx < best[1]:
            best = (x, fx)
    energy, detail = model.evaluate(best[0], detail=True)
    result = {'form_id': form_id, 'name': name, 'energy': energy, 'x': best[0].tolist(),
              'spec': spec.data, **detail}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f'{form_id}.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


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
    parser.add_argument('form_ids', nargs='+')
    parser.add_argument('--restarts', type=int, default=4)
    parser.add_argument('--iterations', type=int, default=120)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()
    for form_id in args.form_ids:
        if args.command == 'search':
            r = search(form_id, args.restarts, args.iterations, args.seed)
            print(json.dumps({k: r[k] for k in ('energy', 'terms', 'curls', 'segment_min_sd', 'palm_min_sd')}))
        else:
            print('\n'.join(push(form_id)))


if __name__ == '__main__':
    main()
