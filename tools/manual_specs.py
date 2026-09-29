"""Hand-assigned grips for meshes whose generated spec failed the search.

Each entry in ASSIGN names a grip family chosen for that object after looking
at it; the family functions measure where on the mesh that grip goes (the
thinnest neck slice, a shaft station, a rim point, a handle bar, a box edge).
Output goes to specs/<id>.json, which overrides specs/auto/.

    python tools/manual_specs.py            # (PYTHONPATH=.) writes every assigned spec
"""
import json
import sys

import numpy as np

from autopose import assets, autospec

SPECS = autospec.SPECS
D = autospec.D
PINCH = autospec.PINCH
EDGE_UP = autospec.EDGE_UP
ALL5 = autospec.ALL5
ANY = {'thumb': 'any', 'index': 'any', 'middle': 'any', 'ring': 'any', 'pinky': 'any'}
axis, pt, power = autospec.axis, autospec.pt, autospec.power


def surface(tri, count=30000, seed=0):
    """Points spread evenly over the surface. Vertices alone miss long low-poly parts
    (a broom handle is a cylinder with vertices only at its two ends)."""
    a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(tri), size=count, p=area / area.sum())
    u, w = rng.random(count), rng.random(count)
    flip = u + w > 1
    u, w = np.where(flip, 1 - u, u), np.where(flip, 1 - w, w)
    return a[pick] + (b[pick] - a[pick]) * u[:, None] + (c[pick] - a[pick]) * w[:, None]


def _band_radius(v, centre_axis, station, width):
    t = v @ centre_axis
    band = v[np.abs(t - station) < width]
    if len(band) < 6:
        return None, None
    c = band.mean(0)
    rel = band - c
    radial = np.linalg.norm(rel - np.outer(rel @ centre_axis, centre_axis), axis=1)
    return float(np.percentile(radial, 90)), c


def neck(tri, lo, hi, keep_top=True, prior=None):
    """Upright item gripped around its thinnest horizontal slice between heights lo..hi (fractions)."""
    v = surface(tri)
    z = v[:, 2]
    z0, z1 = z.min(), z.max()
    up = np.array([0.0, 0.0, 1.0])
    best, width = None, max(0.4, (z1 - z0) / 40)
    while best is None:                                  # low-poly meshes need wider slices
        for s in np.linspace(z0 + lo * (z1 - z0), z0 + hi * (z1 - z0), 24):
            r, c = _band_radius(v, up, s, width)
            if r is not None and (best is None or r < best[0]):
                best = (r, c)
        width *= 2
    r, c = best
    spec = dict(grip='neck_wrap', intent='Power grip around the neck or stem, item upright, thumb on top.',
                fingers=ALL5, wrap=True, palm='contact', thumb_opposition=True,
                axes=[axis(up, D, 20)], anchor=pt(c), anchor_hand=power(r), anchor_range=2.0,
                prior=prior or (['bottle', 'cylinder_bottle'] if r < 3 else ['mug', 'cylinder_bottle']))
    if keep_top:
        top = v[z > z1 - 0.03 * (z1 - z0)].mean(0)
        spec['keep_free'] = [{'point': pt([top[0], top[1], z1 + 0.8]), 'radius': 1.5}]
    return spec


def shaft(tri, frac, end='thin'):
    """Power grip on a long item at `frac` of its length from the thin/thick end (or 'center')."""
    v = surface(tri)
    centre, axes, dims, _ = autospec.shape(tri)
    e1 = axes[0]
    t = (v - centre) @ e1
    length = t.max() - t.min()
    ends = []
    for side in (-1, 1):
        s = t.min() + 0.12 * length if side < 0 else t.max() - 0.12 * length
        r, _ = _band_radius(v, e1, s + centre @ e1, length * 0.1)
        ends.append(r if r is not None else 1e9)
    thin_low = ends[0] < ends[1]
    from_low = thin_low if end == 'thin' else not thin_low
    station = 0.5 if end == 'center' else (frac if from_low else 1 - frac)
    s = t.min() + station * length
    r, c, width = None, None, max(0.5, length / 40)
    while r is None:
        r, c = _band_radius(v, e1, s + (centre @ e1), width)
        width *= 2
    return dict(grip='shaft_power', intent='Power grip around the handle or shaft.', fingers=ALL5, wrap=True,
                palm='contact', thumb_opposition=True, axes=[axis(e1, D, 20, True)], anchor=pt(c),
                anchor_hand=power(r), anchor_range=2.0, prior=['knife'] if r < 1.5 else ['cylinder_bottle', 'bottle'])


def rim(tri, opening='top'):
    """Fingers hooked inside the rim of the opening, thumb outside, the wall in the thumb web."""
    v = surface(tri)
    z = v[:, 2]
    z0, z1 = z.min(), z.max()
    band = v[z > z1 - 0.04 * (z1 - z0)] if opening == 'top' else v[z < z0 + 0.04 * (z1 - z0)]
    centre = band.mean(0)
    horizontal = np.linalg.norm((band - centre)[:, :2], axis=1)
    point = band[np.argmax(horizontal)]
    radial = np.array([point[0] - centre[0], point[1] - centre[1], 0.0])
    if np.linalg.norm(radial) < 1e-6:                    # a single-vertex band: take any side
        radial = np.array([1.0, 0.0, 0.0])
    radial /= np.linalg.norm(radial)
    into = [0, 0, -1] if opening == 'top' else [0, 0, 1]
    return dict(grip='rim_hook', intent='Fingers hooked inside the rim, thumb on the outside wall.',
                fingers={'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'relaxed'},
                contact_segments=ANY, palm='free', thumb_opposition=True,
                axes=[axis(into, [1, 0, 0], 35), axis(radial, [0, -1, 0], 40)],
                anchor=pt(point - radial * 0.3), anchor_hand=[6.0, -2.0, -2.5], anchor_range=3.0,
                split={'axis': pt(radial), 'point': pt(point - radial * 0.3), 'a': ['thumb'], 'b': ['index', 'middle']},
                prior=['mug'], prior_weight=0.3)


def edge(tri):
    """Thumb on one face, fingers on the other, at the middle of a long edge (boxes, boards, plates)."""
    centre, axes, dims, _ = autospec.shape(tri)
    e1, e2, e3 = axes
    thickness = float(dims[2])
    point = centre + e2 * (dims[1] / 2 - min(1.5, 0.15 * dims[1]))
    # Thicker items sit deeper in the thumb web, where thumb and finger pads open widest.
    hand = PINCH if thickness < 2.5 else ([6.6, -2.2, -3.0] if thickness < 4 else [5.0, -1.3, -3.3])
    return dict(grip='edge_grip', intent='Edge grip: thumb on the top face, fingers underneath, item extending away.',
                fingers={'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'relaxed'},
                contact_segments=ANY, palm='free',
                axes=[axis(e3, EDGE_UP, 45, True), axis(e2, [-1, 0, 0], 35)], anchor=pt(point),
                anchor_hand=hand, anchor_range=3.0 if thickness < 4 else 4.5,
                split={'axis': pt(e3), 'point': pt(point), 'a': ['thumb'], 'b': ['index', 'middle']},
                prior=['bowl'], prior_weight=0.3)


def handle(tri, direction=None):
    """Power grip through a handle bar: the thinnest bar-like outer slab (or the one in `direction`)."""
    v = surface(tri)
    options = [np.array(d, float) for d in ([1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1])]
    if direction is not None:
        options = [np.array(direction, float)]
    best = None
    for d in options:
        s = v @ d
        slab = v[s > s.max() - 0.16 * (s.max() - s.min())]
        if len(slab) < 12:
            continue
        c = slab.mean(0)
        rel = slab - c
        _, sv, vt = np.linalg.svd(rel, full_matrices=False)
        bar = vt[0]
        radial = np.linalg.norm(rel - np.outer(rel @ bar, bar), axis=1)
        thick = float(np.percentile(radial, 90))
        length = float(np.ptp(rel @ bar))
        if length < 2.0 * thick and direction is None:
            continue
        if best is None or thick < best[0]:
            best = (thick, c, bar)
    thick, c, bar = best
    return dict(grip='handle_bar', intent='Fist around the handle bar, fingers through the gap.',
                fingers=ALL5, contact_segments={'index': 'any', 'middle': 'any', 'ring': 'any', 'pinky': 'any'},
                wrap=True, palm='contact', thumb_opposition=True, axes=[axis(bar, D, 25, True)], anchor=pt(c),
                anchor_hand=power(min(thick, 1.5)), anchor_range=2.5, prior=['mug', 'knife'])


def apex_hook(tri):
    """Hook grip on a basket or bucket handle at its highest point."""
    v = surface(tri)
    apex = v[np.argmax(v[:, 2])]
    near = v[np.linalg.norm(v - apex, axis=1) < 3.0]
    top = v[v[:, 2] > apex[2] - 2.0]
    xy = top[:, :2] - top[:, :2].mean(0)
    direction = np.linalg.svd(xy, full_matrices=False)[2][0]
    return dict(grip='top_handle_hook', intent='Hook grip on the carry handle, item hanging below.',
                fingers={'thumb': 'relaxed', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'contact'},
                relaxed_curl=0.7, contact_segments={'index': 'any', 'middle': 'any', 'ring': 'any', 'pinky': 'any'},
                palm='free', axes=[axis(np.append(direction, 0.0), D, 25, True)],
                anchor=pt(near.mean(0) - [0, 0, 0.4]), anchor_hand=[9.5, -2.2, -0.5], anchor_range=2.5, prior=['mug'])


def pinch_end(tri, end='thick'):
    """Thumb-index pinch on the flat face at one end (keys by the head, cuffs by one ring)."""
    v = surface(tri)
    centre, axes, dims, _ = autospec.shape(tri)
    e1, e2, e3 = axes
    t = (v - centre) @ e1
    wide = [np.percentile(np.abs((v - centre)[m] @ e2), 90) for m in (t < 0, t > 0)]
    towards = e1 if (wide[1] > wide[0]) == (end == 'thick') else -e1
    spec = autospec.rim_pinch_spec({}, centre, towards, e3, float(dims[0]))
    spec['intent'] = 'Thumb and index pads pinch the flat end, the rest extending past the fingertips.'
    return spec


def fingertip(tri):
    v = surface(tri)
    centre = (v.min(0) + v.max(0)) / 2
    return dict(grip='fingertip', intent='Fingertips over the top, thumb opposing.', fingers=ALL5, palm='clear',
                thumb_opposition=True, axes=[axis([0, 0, 1], [0, -1, 0], 40)], anchor=pt(centre),
                anchor_hand=[8.3, -4.3, -1.2], anchor_range=2.5)


def reading_loose(tri):
    centre, axes, dims, _ = autospec.shape(tri)
    spec = autospec.reading_spec({}, centre, axes[0], axes[1], axes[2], float(dims[1]))
    for a in spec['axes']:
        a['tolerance_deg'] = 45
    return spec


FAMILIES = {
    'neck_vase': lambda v: neck(v, 0.35, 0.92),
    'neck_bottle': lambda v: neck(v, 0.55, 0.92, prior=['bottle', 'cylinder_bottle']),
    'neck_body': lambda v: neck(v, 0.2, 0.7),
    'neck_stem': lambda v: neck(v, 0.08, 0.55, keep_top=False),
    'plant_stem': lambda v: neck(v, 0.25, 0.6, keep_top=False),
    'shaft_thin': lambda v: shaft(v, 0.3, 'thin'),
    'shaft_handle': lambda v: shaft(v, 0.2, 'thick'),
    'shaft_center': lambda v: shaft(v, 0.5, 'center'),
    'rim_top': lambda v: rim(v, 'top'),
    'rim_bottom': lambda v: rim(v, 'bottom'),
    'edge': edge,
    'handle': handle,
    'handle_top': lambda v: handle(v, [0, 0, 1]),
    'apex_hook': apex_hook,
    'pinch_thick': lambda v: pinch_end(v, 'thick'),
    'fingertip': fingertip,
    'tray': lambda tri: autospec.support_spec({}, tri.reshape(-1, 3), autospec.shape(tri)[0]),
}

ASSIGN = {
    # Upright vases and lamps: around the neck or body waist.
    'neck_vase': ['00061AF0', '00061AFB', '00061AB1', '00061AB6', '00061AD0', '00061ADF', '000AC8D9', '000AC8CF', '000AC8E0',
                  '0005E1AE', '0005E1B3', '000488CC', '0005E1AF', '0005E1B4', '000488BA', '000AC8EE', '000AC914', '000AC8EC',
                  '000AC909', '000AC8ED', '000AC913', '000AC8C8', '000AC8CA', '000AC8BF', '000AC8BE', '000AC8C0', '000B1647',
                  '0003F8C1', '00078309', '0007830A', '000EC8AD'],
    'neck_bottle': ['000DF24D', '000DF221', '000DEDE1', '0004835A'],
    'neck_body': ['00176052', '00176053'],
    'neck_stem': ['0001D975', '000EC8B6'],
    'plant_stem': ['001C4013', '001EE1FF', '000E0043'],
    # Long tools by the handle.
    'shaft_thin': ['0005238F', '000E376A', '00059AEE', '001C9A67', '000AF88F', '000822CB', '00059B11'],
    'shaft_handle': ['00059AE1', '00140B2F', '00059B44', '000C9AD7', '00059B40'],
    'shaft_center': ['0023C85C'],
    # Open containers and armour by an opening's rim.
    'rim_top': ['0005E1B1', '0005E1B6', '000AC91B', '000AC918', '000AC91A', '0001A333', '0001A32F', '0011DA11',
                '0006D140', '000E3776', '000A81AF', '00140C42', '000536C4'],
    'rim_bottom': ['00154ABF', '00140C4E', '00140C4A', '00140C54', '001C67B4', '00248FDD'],
    # Flat boxes, boards and sheets by an edge.
    'edge': ['0005821E', '00159F0D', '001A6396', '001D33D2', '000E1FF6', '000E3782', '001CC26F',
             '00034604', '001C67B1', '001921D8', '00248FD3', '0015799C'],
    # Handle bars.
    'handle': ['0005927E', '00059AD1', '000FCE33', '0004B273', '001C7F23', '000BA073', '00140C3B', '000754E4', '00059AEC', '0003D3A8', '00059B0C',
               '00163A12'],
    'handle_top': ['0011DA0F', '001C7F2B'],
    'apex_hook': ['00090E5E'],
    'pinch_thick': ['000195B5', '00059B3F', '0013FF41'],
    'fingertip': ['0017A772'],
    # Too thick to pinch at an edge: carried flat on the palm.
    'tray': ['0006B165'],
}
READING = ['0008E739']
SIDE_HANDLE = []


def main(only=None):
    written = []
    for family, ids in ASSIGN.items():
        for spec_id in ids:
            if only and spec_id not in only:
                continue
            triangles, name = assets.load(spec_id)
            spec = FAMILIES[family](triangles)
            spec = {'form_id': spec_id, 'name': name, 'authored': f'manual family {family}', **spec}
            (SPECS / f'{spec_id}.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
            written.append(spec_id)
    for spec_id in READING:
        triangles, name = assets.load(spec_id)
        spec = {'form_id': spec_id, 'name': name, 'authored': 'manual family reading_loose',
                **reading_loose(triangles)}
        (SPECS / f'{spec_id}.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
        written.append(spec_id)
    for spec_id in SIDE_HANDLE:
        triangles, name = assets.load(spec_id)
        verts = triangles.reshape(-1, 3)
        centre = autospec.shape(triangles)[0]
        spec = autospec.side_handle_spec({'form_id': spec_id, 'name': name, 'authored': 'manual family side_handle'},
                                         verts, centre)
        if spec is None:
            raise SystemExit(f'{spec_id} {name}: no side handle found')
        (SPECS / f'{spec_id}.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
        written.append(spec_id)
    print(' '.join(written))


if __name__ == '__main__':
    main(set(sys.argv[1:]) or None)
