"""Generate a grip spec for every catalog mesh from its shape and name.

Hand space (right hand): +X along the fingers, -Y out of the palm, -Z toward
the thumb. Left-hand specs are mirrored at load time (grasp.Spec).

Shape comes from area-weighted principal axes of the object surface (extents
L1 >= L2 >= L3). Names only select handle templates (mugs, pans, top handles)
and bottle necks; everything else is decided by size and proportions.

    python -m autopose.autospec            # writes specs/auto/ and data/spec_map.json
"""
import json
import re

import numpy as np

from . import assets, catalog
from .config import DATA, ROOT

SPECS = ROOT / 'specs'
AUTO = SPECS / 'auto'
SPEC_MAP = DATA / 'spec_map.json'

D = [0.34, 0.0, -0.94]
PINCH = [9.1, -4.0, -3.8]
EDGE_UP = [0.0, -0.3, -0.95]
PALM = [6.0, -1.3, -0.2]
ALL5 = {'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'contact'}
TRIPOD = {'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'relaxed', 'pinky': 'relaxed'}
PINCH2 = {'thumb': 'contact', 'index': 'contact', 'middle': 'relaxed', 'ring': 'relaxed', 'pinky': 'relaxed'}
ANY4 = {'index': 'any', 'middle': 'any', 'ring': 'any', 'pinky': 'any'}

BOTTLE = re.compile(r'bottle|beer|wine|whiskey|vodka|\brum\b|bourbon|scotch|nuka|sunset|sarsaparilla|soda|milk|moonshine|brandy|gin\b|water|cola|quantum|flask|jug\b|decanter')
SIDE_HANDLE = re.compile(r'\bmug|\bcup\b|pitcher|coffee ?pot|teapot|tea ?pot|creamer|stein|tankard|kettle|jug\b|watering can|gravy')
TOP_HANDLE = re.compile(r'bucket|basket|lunch ?box|briefcase|tool ?box|lantern|cooler|suitcase|pail|purse|handbag|carton|cage|tackle|sewing|first ?aid|ammo ?box|case\b')
PAPER = re.compile(r'newspaper|bugle|magazine|comic|\bad\b|\bnote\b|journal|manual|document|\bfile\b|folder|blueprint|\bplans\b|receipt|photo|password|poster|flyer|pamphlet|letter|\bmap\b|textbook|special!|grasshopper|view from|guide|menu|report|schematic|\bchart\b|\bsheet\b')
PAN = re.compile(r'\bpan\b|skillet|saucepan|sauce pan|frying|wok|ladle|spatula|griddle')


def power(radius):
    return [6.4, round(-1.2 - radius, 2), -0.4]


def axis(obj, hand, tol, symmetric=False):
    return {'object': [round(float(v), 4) for v in obj], 'hand': hand, 'tolerance_deg': tol, 'symmetric': symmetric}


def pt(v):
    return [round(float(c), 3) for c in v]


def shape(triangles):
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2 + 1e-9
    cent = (a + b + c) / 3
    w = area / area.sum()
    mean = (w[:, None] * cent).sum(0)
    cov = (w[:, None, None] * np.einsum('ni,nj->nij', cent - mean, cent - mean)).sum(0)
    vals, vecs = np.linalg.eigh(cov)
    order = np.argsort(vals)[::-1]
    axes = vecs[:, order].T
    verts = triangles.reshape(-1, 3)
    proj = (verts - mean) @ axes.T
    lo, hi = proj.min(0), proj.max(0)
    center = mean + axes.T @ ((lo + hi) / 2)
    return center, axes, hi - lo, verts


def radial_profile(verts, center):
    """Body radius around the vertical (object z) axis, per height band, ignoring outliers."""
    r = np.hypot(verts[:, 0] - center[0], verts[:, 1] - center[1])
    return r


def side_handle_spec(base, verts, center):
    zlo, zhi = verts[:, 2].min(), verts[:, 2].max()
    r = radial_profile(verts, center)
    body_r = np.percentile(r, 60)
    handle = verts[r > body_r + 0.8]
    if len(handle) < 6:
        return None
    # A side handle sits in a narrow angular sector; a flared rim or lid spreads all around.
    angle = np.arctan2(handle[:, 1] - center[1], handle[:, 0] - center[0])
    if np.hypot(np.cos(angle).mean(), np.sin(angle).mean()) < 0.85:
        return None
    direction = handle[:, :2].mean(0) - center[:2]
    if np.linalg.norm(direction) < 1e-6:
        return None
    direction = np.append(direction / np.linalg.norm(direction), 0.0)
    outer = float(((handle - center) @ direction).max())
    hole_r = (body_r + outer) / 2
    hz = handle[:, 2]
    zc = float((hz.min() + hz.max()) / 2)
    span = float(hz.max() - hz.min())
    hole = center + direction * hole_r
    hole[2] = zc
    base.update(grip='handle_hook', intent='Index and middle through the side handle, thumb on top of it, vessel upright, mouth free.',
                fingers={'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'relaxed', 'pinky': 'relaxed'},
                relaxed_curl=0.45, contact_segments={'index': 'any', 'middle': 'any'}, palm='free',
                axes=[axis([0, 0, 1], [0, 0, -1], 15), axis(direction, [0, 1, 0], 25)],
                anchor=pt(hole), anchor_hand=[9.0, -2.0, -1.4], anchor_range=2.5,
                threads=[{'finger': 'index', 'point': pt(hole + [0, 0, span * 0.18]), 'radius': 0.8},
                         {'finger': 'middle', 'point': pt(hole - [0, 0, span * 0.18]), 'radius': 0.8}],
                touch=[{'finger': 'thumb', 'point': pt(center + direction * outer + [0, 0, hz.max() - center[2]]), 'radius': 1.5}],
                keep_free=[{'point': pt([center[0], center[1], zhi + 0.8]), 'radius': max(1.0, body_r * 0.8)}],
                prior=['mug', 'cup', 'teapot'])
    return base


def top_handle_spec(base, verts, center):
    zlo, zhi = verts[:, 2].min(), verts[:, 2].max()
    band = verts[verts[:, 2] > zhi - 0.08 * (zhi - zlo) - 0.3]
    if len(band) < 4:
        return None
    anchor = band.mean(0)
    xy = band[:, :2] - band[:, :2].mean(0)
    if len(band) >= 3 and np.ptp(xy, axis=0).max() > 0.5:
        direction = np.linalg.svd(xy, full_matrices=False)[2][0]
    else:
        direction = np.array([1.0, 0.0])
    base.update(grip='top_handle_hook', intent='Hook grip on the top handle, object hanging below the hand.',
                fingers={'thumb': 'relaxed', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'contact'},
                relaxed_curl=0.7, contact_segments=ANY4, palm='free',
                axes=[axis(np.append(direction, 0.0), D, 25, True)],
                anchor=pt(anchor - [0, 0, 0.3]), anchor_hand=[9.5, -2.2, -0.5], anchor_range=2.5, prior=['mug'])
    return base


def pan_spec(base, verts, center, dims):
    xy = verts[:, :2] - center[:2]
    r = np.hypot(xy[:, 0], xy[:, 1])
    far = verts[r > np.percentile(r, 90)]
    direction = far[:, :2].mean(0) - center[:2]
    if np.linalg.norm(direction) < 1e-6:
        return None
    direction = direction / np.linalg.norm(direction)
    along = (verts[:, :2] - center[:2]) @ direction
    body_r = np.percentile(np.abs(along), 50)
    handle = verts[along > body_r * 1.35]
    if len(handle) < 6 or float(np.ptp(handle[:, :2] @ direction)) < 4.0:
        return None
    grip = handle[np.argsort(handle[:, :2] @ direction)[len(handle) // 2]]
    thickness = max(0.6, float(np.ptp(handle[:, 2]) / 2))
    to_body = -np.append(direction, 0.0)
    base.update(grip='handle_power', intent='Overhand power grip on the long handle, pan level beside the thumb.',
                fingers=ALL5, wrap=True, palm='contact', thumb_opposition=True,
                axes=[axis(to_body, D, 20), axis([0, 0, 1], [0, 1, 0], 30)],
                anchor=pt(grip), anchor_hand=power(thickness), anchor_range=2.5, prior=['knife', 'mug'])
    return base


def shaft_spec(base, verts, center, e1, l1):
    """Long object: power grip on its thinnest section away from the very ends (broom handle, umbrella)."""
    rel = verts - center
    t = rel @ e1
    radial = np.linalg.norm(rel - np.outer(t, e1), axis=1)
    edges = np.linspace(t.min(), t.max(), 13)
    best = None
    for lo, hi in zip(edges[2:-3], edges[3:-2]):
        band = (t >= lo) & (t < hi)
        if band.sum() < 6:
            continue
        mid = rel[band].mean(0)
        r = float(np.percentile(np.linalg.norm((rel[band] - mid) - np.outer((rel[band] - mid) @ e1, e1), axis=1), 90))
        if best is None or r < best[0]:
            best = (r, center + mid)
    if best is None or best[0] > 4.5:
        return None
    r, point = best
    base.update(grip='shaft_power', intent='Power grip around the thinnest section of the shaft.', fingers=ALL5, wrap=True,
                palm='contact', thumb_opposition=True, axes=[axis(e1, D, 20, True)], anchor=pt(point),
                anchor_hand=power(r), anchor_range=2.0, prior=['knife'] if r < 1.5 else ['cylinder_bottle', 'bottle'])
    return base


def support_spec(base, verts, center):
    zlo = float(verts[:, 2].min())
    base.update(grip='support', intent='Bulky object resting on the open hand, fingers up its side.', fingers=ALL5,
                contact_segments={'thumb': 'any', **ANY4}, palm='contact',
                axes=[axis([0, 0, 1], [0, -1, 0], 30)], anchor=pt([center[0], center[1], zlo]),
                anchor_hand=PALM, anchor_range=2.5, prior_weight=0.0)
    return base


def reading_spec(base, center, e1, e2, e3, l2):
    """Held like a page being read: fingers flat behind the side edge, thumb on the front face."""
    edge = center - e2 * (l2 / 2 - 1.0)
    base.update(grip='reading', intent='Reading grip on the side edge: fingers behind the page, thumb in front, page extending across the palm side.',
                fingers={'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'relaxed'},
                relaxed_curl=0.35, contact_segments={'index': 'any', 'middle': 'any', 'ring': 'any'}, palm='free',
                thumb_opposition=True,
                axes=[axis(e3, [0, 1, 0], 30, True), axis(e1, [1, 0, 0], 35, True), axis(e2, [0, 0, 1], 30)],
                anchor=pt(edge), anchor_hand=[8.5, -1.8, -1.8], anchor_range=2.5,
                split={'axis': pt(e3), 'point': pt(edge), 'a': ['thumb'], 'b': ['index', 'middle']}, prior_weight=0.0)
    return base


def rim_pinch_spec(base, center, e1, e3, l1):
    """Small flat item pinched at its rim between thumb and index pads, standing out past the fingertips."""
    rim = center + e1 * (l1 / 2 - min(1.0, 0.15 * l1))
    base.update(grip='rim_pinch', intent='Thumb and index pads squeeze the two faces at the rim; the item stands out past the fingertips.',
                fingers=PINCH2, relaxed_curl=0.7, palm='clear', thumb_opposition=True,
                axes=[axis(-e1, [0.5, -0.45, -0.74], 45), axis(e3, [0, 0.3, 0.95], 40, True)],
                anchor=pt(rim), anchor_hand=PINCH, anchor_range=2.0,
                split={'axis': pt(e3), 'point': pt(rim), 'a': ['thumb'], 'b': ['index']}, prior=['pen'], prior_weight=0.5)
    return base


def generate(spec_id, name, triangles):
    center, axes_, dims, verts = shape(triangles)
    l1, l2, l3 = (float(v) for v in dims)
    e1, e2, e3 = axes_
    lname = name.lower()
    base = {'form_id': spec_id, 'name': name, 'generated': True}

    if SIDE_HANDLE.search(lname) and l1 < 20:
        spec = side_handle_spec(dict(base), verts, center)
        if spec:
            return spec
    if TOP_HANDLE.search(lname):
        spec = top_handle_spec(dict(base), verts, center)
        if spec:
            return spec
    if PAN.search(lname):
        spec = pan_spec(dict(base), verts, center, dims)
        if spec:
            return spec

    flat = l3 < 0.25 * l2 or (l2 > 9 and l3 < 4)
    # Paper by name; folded newspapers and binders stay reading grips up to a few units thick.
    if l3 < 0.35 * l2 and l1 >= 7.0 and l3 < 6.0 and PAPER.search(lname) and "key" not in lname:
        return reading_spec(base, center, e1, e2, e3, l2)
    if l3 < 0.5 * l2 and (l1 < 3.0 or (l1 < 12.0 and l3 < 1.0)):
        return rim_pinch_spec(base, center, e1, e3, l1)
    if l1 < 3.0:
        base.update(grip='pinch', intent='Thumb-index pinch.', fingers=PINCH2, relaxed_curl=0.7, palm='clear',
                    thumb_opposition=True, axes=[], anchor=pt(center), anchor_hand=PINCH, anchor_range=2.0, prior=['pen'])
        return base
    if l1 < 6.5:
        axes_list = [axis(e3, EDGE_UP, 40, True)] if l3 < 0.35 * l2 else []
        base.update(grip='tripod', intent='Three-finger precision grip.', fingers=TRIPOD, palm='clear',
                    thumb_opposition=True, axes=axes_list, anchor=pt(center), anchor_hand=PINCH, anchor_range=2.5,
                    prior=['pen', 'lotion_pump'])
        return base
    if BOTTLE.search(lname) and l1 >= 2.0 * l2:
        # Drinking grip on the neck: the thinner end of the long axis.
        t = (verts - center) @ e1
        radial = np.linalg.norm((verts - center) - np.outer(t, e1), axis=1)
        top, bottom = radial[t > 0.3 * l1 / 2], radial[t < -0.3 * l1 / 2]
        neck_dir = e1 if (np.median(top) if len(top) else 9) < (np.median(bottom) if len(bottom) else 9) else -e1
        neck = center + neck_dir * 0.28 * l1
        near = np.abs((verts - neck) @ neck_dir) < 1.0
        r = float(np.median(np.linalg.norm((verts[near] - neck) - np.outer((verts[near] - neck) @ neck_dir, neck_dir), axis=1))) if near.any() else l2 / 2
        base.update(grip='bottle_neck', intent='Drinking grip on the neck, mouth free.', fingers=ALL5, wrap=True,
                    palm='contact', thumb_opposition=True, axes=[axis(neck_dir, D, 15)], anchor=pt(neck),
                    anchor_hand=power(r), anchor_range=2.0, prior=['bottle', 'cylinder_bottle'],
                    keep_free=[{'point': pt(center + neck_dir * (l1 / 2 + 0.8)), 'radius': max(0.8, r)}])
        return base
    if l3 < 0.25 * l2 or (l2 > 9 and l3 < 4):
        # Flat: grip the long edge, thumb on one face, fingers on the other.
        edge = center + e2 * (l2 / 2 - 0.8)
        base.update(grip='edge_pinch', intent='Edge grip: thumb on one face, fingers on the other, object extending away.',
                    fingers={'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'relaxed'},
                    contact_segments={'index': 'any', 'middle': 'any', 'ring': 'any'}, palm='clear',
                    axes=[axis(e3, EDGE_UP, 45, True), axis(e2, [-1, 0, 0], 35)], anchor=pt(edge),
                    anchor_hand=PINCH if l3 < 2.5 else [6.6, -2.2, -3.0], anchor_range=3.0,
                    split={'axis': pt(e3), 'point': pt(edge), 'a': ['thumb'], 'b': ['index', 'middle']},
                    prior=['bowl'], prior_weight=0.5)
        return base
    if l1 >= 2.5 * l2:
        spec = shaft_spec(dict(base), verts, center, e1, l1)
        if spec:
            return spec
    girth = (l2 + l3) / 4
    if l2 <= 11.0:
        if l3 > 0.75 * l1 and l1 <= 8.0:
            base.update(grip='fingertip', intent='Fingertips over the object, thumb opposing.', fingers=ALL5,
                        palm='clear', thumb_opposition=True, axes=[], anchor=pt(center), anchor_hand=[8.3, -4.3, -1.2],
                        anchor_range=2.5)
            return base
        base.update(grip='power_wrap', intent='Power grip around the body across its long axis.', fingers=ALL5, wrap=True,
                    palm='contact', thumb_opposition=True, axes=[axis(e1, D, 20, True)], anchor=pt(center),
                    anchor_hand=power(girth), anchor_range=2.5,
                    prior=['knife'] if girth < 1.5 else ['cylinder_bottle', 'bottle', 'mug'])
        return base
    # Bulky: rest it on the palm, fingers up the side.
    return support_spec(base, verts, center)


def main():
    AUTO.mkdir(parents=True, exist_ok=True)
    manual = {p.stem for p in SPECS.glob('*.json')}
    spec_map, counts, missing = {}, {}, []
    for model, items in catalog.targets().items():
        ids = [i['form_id'] for i in items]
        chosen = next((i for i in ids if i in manual), None)
        spec_id = chosen or ids[0]
        if not assets.object_path(spec_id).exists():
            harvested = next((i for i in ids if assets.object_path(i).exists()), None)
            if harvested is None:
                missing.append(spec_id)
                continue
            spec_id = chosen or harvested
        for form_id in ids:
            spec_map[form_id] = spec_id
        if chosen:
            counts['manual'] = counts.get('manual', 0) + 1
            continue
        triangles, name = assets.load(spec_id)
        if len(triangles) == 0:
            missing.append(spec_id)
            continue
        spec = generate(spec_id, items[0]['name'], triangles)
        (AUTO / f'{spec_id}.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
        counts[spec['grip']] = counts.get(spec['grip'], 0) + 1
    SPEC_MAP.write_text(json.dumps(spec_map, indent=1), encoding='utf-8')
    print(json.dumps({'grips': counts, 'forms': len(spec_map), 'missing_meshes': len(missing)}, indent=1))


if __name__ == '__main__':
    main()
