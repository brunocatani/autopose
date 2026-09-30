"""Grip templates: transfer a searched vanilla grip to an unseen mesh.

Each searched mesh becomes a template: a shape signature plus its grip
expressed in the mesh's canonical frame (principal axes, bounding extents).
An unseen mesh is matched to its nearest template by signature; the template's
hand-object rotation and its normalized grab point carry over, and only
information a runtime grab also has is used afterwards (the template's finger
roles and palm/wrap policy, never the unseen mesh's own spec).

    python -m autopose.template build --hand right       # data/templates_right.json
    python -m autopose.template holdout --hand right     # leave-one-out quality vs the searched poses
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from . import assets, autospec, cmaes
from .config import DATA
from .grasp import GraspModel, Spec, quat_to_rotvec
from .rig import matrix_to_quat, quat_mul, quat_to_matrix
from .run import RESULTS, load_spec, result_path

PROFILE_BINS = 8
# Within one grip type, absolute size dominates; proportions and the thickness profile pick the member.
W_SIZE, W_RATIO, W_PROFILE = 1.0, 2.0, 0.6
# Beyond this signature distance a template is too unlike the mesh to transfer (runtime keeps its own grab).
MAX_DISTANCE = 1.5
# Thinner-end confidence below which the heading's sign is ambiguous and both are tried.
E1_CONFIDENT = 0.08


def canonical(triangles):
    """Upright frame: e3 is the mesh's authored up (+Z; game meshes are modelled standing as placed),
    e1 the principal horizontal axis pointing toward the thinner end, e2 = e3 x e1.
    Returns the frame, bounding extents along it, the vertices, and the heading ambiguity:
    'none', 'flip' (e1 sign unsure) or 'quarter' (round footprint: any 90-degree heading)."""
    verts = triangles.reshape(-1, 3)
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2 + 1e-9
    cent = (a + b + c) / 3
    w = area / area.sum()
    mean_xy = (w[:, None] * cent[:, :2]).sum(0)
    d = cent[:, :2] - mean_xy
    cov = (w[:, None, None] * np.einsum('ni,nj->nij', d, d)).sum(0)
    vals, vecs = np.linalg.eigh(cov)
    h = vecs[:, 1]
    e1 = np.array([h[0], h[1], 0.0])
    e3 = np.array([0.0, 0.0, 1.0])
    e2 = np.cross(e3, e1)
    lo = np.array([verts @ e1, verts @ e2, verts[:, 2]]).min(1)
    hi = np.array([verts @ e1, verts @ e2, verts[:, 2]]).max(1)
    center = e1 * (lo[0] + hi[0]) / 2 + e2 * (lo[1] + hi[1]) / 2 + e3 * (lo[2] + hi[2]) / 2
    dims = np.maximum(hi - lo, 1e-3)
    rel = verts - center
    t = rel @ e1
    spread = np.abs(rel @ e2) + np.abs(rel[:, 2])                    # cross-section size along e1
    upper, lower = spread[t > 0], spread[t < 0]
    confidence = 0.0
    if len(upper) and len(lower):
        confidence = abs(float(np.median(upper) - np.median(lower))) / max(float(spread.max()), 1e-6)
    if confidence and np.median(upper) > np.median(lower):
        e1, e2 = -e1, -e2
    if dims[1] > 0.85 * dims[0]:
        ambiguity = 'quarter'
    elif confidence < E1_CONFIDENT:
        ambiguity = 'flip'
    else:
        ambiguity = 'none'
    return center, np.array([e1, e2, e3]), dims, verts, ambiguity


def _profile(rel, axis, length):
    t = rel @ axis
    radial = np.linalg.norm(rel - np.outer(t, axis), axis=1)
    edges = np.linspace(-length / 2, length / 2, PROFILE_BINS + 1)
    profile = np.zeros(PROFILE_BINS)
    for i in range(PROFILE_BINS):
        band = radial[(t >= edges[i]) & (t <= edges[i + 1])]
        profile[i] = np.percentile(band, 90) if len(band) else 0.0
    return profile / max(profile.max(), 1e-6)


def signature(triangles, name):
    center, axes, dims, verts, ambiguity = canonical(triangles)
    rel = verts - center
    profile = np.concatenate([_profile(rel, axes[0], dims[0]), _profile(rel, axes[2], dims[2])])
    # Grip type from the same name and shape rules that generate specs; a runtime port reuses them.
    fam = autospec.generate('', name, triangles)['grip']
    features = np.concatenate([
        W_SIZE * np.log(dims),
        W_RATIO * np.array([dims[1] / dims[0], dims[2] / max(dims[0], dims[1])]),
        W_PROFILE * profile,
    ])
    return {'center': center, 'axes': axes, 'dims': dims, 'features': features, 'family': fam,
            'ambiguity': ambiguity}


def _to_canonical(spec, sig):
    """Express a spec's object-space constraints in the canonical frame (points normalized by extents)."""
    a, c, d = sig['axes'], sig['center'], sig['dims']
    point = lambda v: ((a @ (np.array(v, float) - c)) / d).tolist()
    vector = lambda v: (a @ np.array(v, float)).tolist()
    out = {k: v for k, v in spec.items() if k not in ('anchor', 'anchor_hand', 'form_id', 'name')}
    out['axes'] = [dict(x, object=vector(x['object'])) for x in spec.get('axes', [])]
    for key in ('threads', 'touch', 'keep_free'):
        out[key] = [dict(x, point=point(x['point'])) for x in spec.get(key, [])]
    out['pins'] = [dict(x, object_point=point(x['object_point'])) for x in spec.get('pins', [])]
    if spec.get('split'):
        out['split'] = dict(spec['split'], axis=vector(spec['split']['axis']), point=point(spec['split']['point']))
    return out


def _from_canonical(spec, axes, center, dims, scale):
    point = lambda u: (center + axes.T @ (np.array(u, float) * dims)).tolist()
    vector = lambda v: (axes.T @ np.array(v, float)).tolist()
    out = json.loads(json.dumps(spec))
    out['axes'] = [dict(x, object=vector(x['object'])) for x in spec['axes']]
    for key in ('threads', 'touch', 'keep_free'):
        out[key] = [dict(x, point=point(x['point']), radius=x.get('radius', 1.0) * scale) for x in spec[key]]
    out['pins'] = [dict(x, object_point=point(x['object_point'])) for x in spec['pins']]
    if spec.get('split'):
        out['split'] = dict(spec['split'], axis=vector(spec['split']['axis']), point=point(spec['split']['point']))
    for x in out['touch']:
        # A face side is a plane offset in the template mesh's coordinates; the transferred split covers it.
        x.pop('side', None)
    return out


def _record(result, sig):
    """A searched pose re-expressed in its mesh's canonical frame."""
    r = quat_to_matrix(np.array(result['rotation'], float))          # object -> hand
    anchor = np.array(result['spec']['anchor'], float)
    spec = _to_canonical(result['spec'], sig)
    return {
        'form_id': result['form_id'], 'name': result['name'], 'hand': result.get('hand', 'right'),
        'grip': result['spec'].get('grip', ''), 'family': sig['family'], 'energy': result['energy'],
        'features': sig['features'].tolist(),
        'canon_to_hand': (r @ sig['axes'].T).tolist(),                   # canonical -> hand
        'anchor_norm': ((sig['axes'] @ (anchor - sig['center'])) / sig['dims']).tolist(),
        'anchor_hand': result['position'],
        'hand_extras': result['x'][6:14],                                  # thumb base + bend bias
        'dims': sig['dims'].tolist(),
        'spec': spec,
    }


def build(hand, ids=None):
    table = []
    for path in sorted(RESULTS.glob(f'*.{hand}.json')):
        spec_id = path.name.split('.')[0]
        if ids is not None and spec_id not in ids:
            continue
        result = json.loads(path.read_text(encoding='utf-8'))
        triangles, name = assets.load(spec_id)
        table.append(_record(result, signature(triangles, result['name'] or name)))
    return table


def nearest(table, sig, exclude=None, k=1):
    """Closest templates of the mesh's grip type; empty when none is within MAX_DISTANCE."""
    pool = [t for t in table if t['family'] == sig['family'] and t['form_id'] != exclude]
    if not pool:
        return []
    d = np.linalg.norm(np.array([t['features'] for t in pool]) - sig['features'], axis=1)
    return [(pool[i], float(d[i])) for i in np.argsort(d)[:k] if d[i] <= MAX_DISTANCE]


def variants(template, sig, all_flips=False):
    """Hand placements for an unseen mesh from one template, one per plausible heading about the
    authored up: a half turn when the thinner end is unclear, quarter turns for a round footprint.
    all_flips adds the half turn even when the heading is confident."""
    out = []
    canon_to_hand = np.array(template['canon_to_hand'])
    u = np.array(template['anchor_norm'])
    ambiguity = sig['ambiguity']
    if all_flips and ambiguity == 'none':
        ambiguity = 'flip'
    turns = {'none': (0,), 'flip': (0, 2), 'quarter': (0, 1, 2, 3)}[ambiguity]
    for k in turns:
        c, s_ = (1, 0, -1, 0)[k], (0, 1, 0, -1)[k]
        turn = np.array([[c, s_, 0], [-s_, c, 0], [0, 0, 1]], float)     # heading about authored up
        axes = turn @ sig['axes']
        rotation = canon_to_hand @ axes                                 # object -> hand
        dims = sig['dims'][[1, 0, 2]] if k % 2 else sig['dims']
        anchor = sig['center'] + axes.T @ (u * dims)
        out.append((rotation, anchor, axes, dims))
    return out


def runtime_spec(template, form_id, anchor, anchor_hand, hand, axes, dims, center):
    scale = float(np.cbrt(np.prod(dims) / np.prod(template['dims'])))
    data = _from_canonical(template['spec'], axes, center, dims, scale)
    data.update(form_id=form_id, anchor=[float(v) for v in anchor], anchor_hand=[float(v) for v in anchor_hand],
                anchor_range=1.5)
    # A template is stored in its own hand's space (left results hold the already-mirrored spec),
    # so it must not be mirrored again.
    spec = Spec(data, 'right')
    spec.hand = hand
    return spec


def _x_for(model, rotation, position):
    q = matrix_to_quat(rotation)
    delta = quat_mul(q, model.base_rotation * np.array([-1, -1, -1, 1.0]))
    return np.concatenate([quat_to_rotvec(delta), position - model.spec.anchor_hand])


def transfer_variants(template, sig, triangles, form_id, hand, refine_iterations=20, all_flips=False, seed=0):
    """Each flip refined locally with runtime-only knowledge (the in-game seat and small-rotation
    candidates play this role). Returns [(runtime energy, rotation, anchor, position, extras)]."""
    extras = np.array(template['hand_extras'], float)
    out = []
    for rotation, anchor, axes, dims in variants(template, sig, all_flips):
        model = GraspModel(triangles, runtime_spec(template, form_id, anchor, template['anchor_hand'], hand, axes, dims,
                                                   sig['center']))
        x = np.concatenate([_x_for(model, rotation, np.array(template['anchor_hand'])), extras])
        e = model.evaluate(x)
        if refine_iterations:
            sigma = np.concatenate([np.full(3, 0.08), np.full(3, 0.4), np.zeros(8)])
            x, e = cmaes.minimize(model.evaluate, x, sigma, iterations=refine_iterations, popsize=8,
                                  rng=np.random.default_rng(seed))
        q, position, _ = model.decode(x)
        out.append((e, quat_to_matrix(q), model.spec.anchor, position, x[6:14]))
    return out


def transfer(template, sig, triangles, form_id, hand, refine_iterations=20):
    """The flip a runtime grab would pick without a touch point: lowest runtime energy.
    Returns (rotation, anchor, position, extras)."""
    return min(transfer_variants(template, sig, triangles, form_id, hand, refine_iterations), key=lambda v: v[0])[1:]


def score_under_own_spec(spec_id, hand, rotation, anchor, position, extras):
    """Energy of a transferred pose judged by the mesh's own grip spec (same scale as its searched pose)."""
    triangles, _ = assets.load(spec_id)
    spec = load_spec(spec_id, hand, triangles)
    model = GraspModel(triangles, spec)
    own_position = rotation @ (spec.anchor - anchor) + position
    x = np.concatenate([_x_for(model, rotation, own_position), extras])
    energy, detail = model.evaluate(x, detail=True)
    return energy, detail['terms']


def _holdout_one(args):
    spec_id, hand, table = args
    triangles, name = assets.load(spec_id)
    result = json.loads(result_path(spec_id, hand).read_text(encoding='utf-8'))
    sig = signature(triangles, result['name'] or name)
    match = nearest(table, sig, exclude=spec_id)
    base = {'form_id': spec_id, 'name': result['name'], 'grip': result['spec'].get('grip', ''),
            'family': sig['family'], 'searched': result['energy']}
    if not match:
        return dict(base, transferred=None)
    template, distance = match[0]
    runs = transfer_variants(template, sig, triangles, spec_id, hand, all_flips=True)
    confident = {tuple(np.round(a, 4)) for _, a, _, _ in variants(template, sig)}
    scored = [(score_under_own_spec(spec_id, hand, *run[1:]), run[0], tuple(np.round(run[2], 4)) in confident)
              for run in runs]
    # Runtime pick without a touch point: lowest runtime energy among the confidently signed flips.
    runtime = min((s for s in scored if s[2]), key=lambda s: s[1])[0]
    # Touch pick: the user reached for the end that fits (best own-spec energy over every flip).
    touch = min(scored, key=lambda s: s[0][0])[0]
    energy, terms = touch
    return dict(base, transferred=energy, runtime_pick=runtime[0], template=template['name'],
            template_grip=template['grip'], distance=distance,
            worst_terms=dict(sorted(terms.items(), key=lambda kv: -kv[1])[:3]))


def holdout(hand, workers=None, limit=None, log=print):
    table = build(hand)
    ids = [t['form_id'] for t in table][:limit]
    started = time.time()
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for row in pool.map(_holdout_one, [(i, hand, table) for i in ids]):
            rows.append(row)
    out = DATA / f'holdout_{hand}.json'
    out.write_text(json.dumps(rows, indent=1), encoding='utf-8')
    matched = [r for r in rows if r['transferred'] is not None]
    searched = np.array([r['searched'] for r in matched])
    transferred = np.array([r['transferred'] for r in matched])
    good = transferred <= np.maximum(2.0 * searched, searched + 1.0)
    runtime = np.array([r['runtime_pick'] for r in matched])
    good_runtime = runtime <= np.maximum(2.0 * searched, searched + 1.0)
    log(f'{len(rows)} meshes in {time.time() - started:.0f}s: {len(matched)} matched a template; '
        f'median searched {np.median(searched):.2f}, touch pick {np.median(transferred):.2f} '
        f'({good.mean():.0%} within 2x/+1), no-touch pick {np.median(runtime):.2f} ({good_runtime.mean():.0%})')
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('build', 'holdout'))
    parser.add_argument('--hand', default='right', choices=('right', 'left'))
    parser.add_argument('--workers', type=int, default=None)
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()
    if args.command == 'build':
        table = build(args.hand)
        (DATA / f'templates_{args.hand}.json').write_text(json.dumps(table), encoding='utf-8')
        print(f'{len(table)} templates')
    else:
        holdout(args.hand, args.workers, args.limit)


if __name__ == '__main__':
    main()
