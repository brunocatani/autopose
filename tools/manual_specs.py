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

from autopose import assets, autospec, catalog

SPECS = autospec.SPECS
D = autospec.D
PINCH = autospec.PINCH
EDGE_UP = autospec.EDGE_UP
ALL5 = autospec.ALL5
ANY = {'thumb': 'any', 'index': 'any', 'middle': 'any', 'ring': 'any', 'pinky': 'any'}
axis, pt, power = autospec.axis, autospec.pt, autospec.power
WEB = [5.0, -1.3, -3.3]
# From the web to the thumb-index pinch: the handle rests in the web and runs out over the back of the hand.
UTENSIL_FORWARD = [round(float(c), 3) for c in (np.subtract(PINCH, WEB) / np.linalg.norm(np.subtract(PINCH, WEB)))]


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


def utensil(tri):
    """Eating grip (owner photo): the handle between the thumb pad and the side of the index
    finger, the middle finger under it, ring and pinky curled, bowl or tines forward and up."""
    v = surface(tri)
    centre, axes, dims, _ = autospec.shape(tri)
    e1, e2, e3 = axes
    t = (v - centre) @ e1
    wide = [np.percentile(np.abs((v - centre)[m] @ e2), 90) for m in (t < 0, t > 0)]
    forward = e1 if wide[1] > wide[0] else -e1
    s = (v - centre) @ forward
    length = float(s.max() - s.min())
    station, width = s.max() - 0.42 * length, max(0.3, length / 40)
    point = v[np.abs(s - station) < width].mean(0)
    # The bowl's rim stands above its middle on the concave side.
    bowl = v[s > s.max() - 0.3 * length]
    lateral = np.abs((bowl - bowl.mean(0)) @ e2)
    rim_up = (bowl[lateral > np.percentile(lateral, 70)] @ e3).mean() > (bowl[lateral < np.percentile(lateral, 30)] @ e3).mean()
    up = e3 if rim_up else -e3
    return dict(grip='utensil', intent='Eating grip: handle between thumb pad and index side, middle finger under it, '
                                       'ring and pinky curled, bowl forward and up.',
                fingers={'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'relaxed', 'pinky': 'relaxed'},
                relaxed_curl=0.3, contact_segments={'index': 'any', 'middle': 'any'}, palm='clear',
                axes=[axis(forward, UTENSIL_FORWARD, 20), axis(up, [0.0, 0.5, -0.87], 60)],
                anchor=pt(point), anchor_hand=PINCH, anchor_range=2.5,
                pins=[{'object_point': pt(point - forward * 5.5), 'hand_point': WEB, 'radius': 1.5}],
                prior=['pen'])


def knife(tri):
    """Cutting grip: fist on the handle, blade out of the thumb side."""
    spec = shaft(tri, 0.2, 'thick')
    centre, axes, _, _ = autospec.shape(tri)
    e1 = np.asarray(axes[0])
    handle = np.asarray(spec['anchor'])
    blade = e1 if np.dot(centre - handle, e1) > 0 else -e1
    spec['axes'] = [axis(blade, D, 20)]
    spec['intent'] = 'Cutting grip: fist around the handle, blade out of the thumb side.'
    return spec


def brim(tri):
    """Cap or hat held by the brim (owner photo): thumb on top, fingers under, crown hanging past.
    None when the lower band does not stand out past the crown (no brim)."""
    v = surface(tri)
    z = v[:, 2]
    z0, h = z.min(), np.ptp(z)
    low, mid = v[z < z0 + 0.2 * h], v[(z > z0 + 0.45 * h) & (z < z0 + 0.8 * h)]
    if len(mid) < 20 or len(low) < 20:
        return None
    crown = mid[:, :2].mean(0)
    r_low = np.linalg.norm(low[:, :2] - crown, axis=1)
    if np.percentile(r_low, 98) < 1.2 * np.percentile(np.linalg.norm(mid[:, :2] - crown, axis=1), 90):
        return None
    point = low[np.argmax(r_low)]
    radial = np.array([point[0] - crown[0], point[1] - crown[1], 0.0])
    radial /= np.linalg.norm(radial)
    centre = np.array([crown[0], crown[1], point[2]])
    spec = autospec.rim_pinch_spec({}, centre, radial, np.array([0.0, 0.0, 1.0]), 2 * float(np.linalg.norm(point - centre)))
    spec.update(grip='brim_pinch', intent='Brim pinched between the thumb on top and the fingers underneath, crown hanging past.',
                fingers={'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'relaxed', 'pinky': 'relaxed'},
                contact_segments={'middle': 'any'}, prior=['bowl'], prior_weight=0.3)
    spec['split']['b'] = ['index', 'middle']
    return spec


def tape_claw(tri):
    """Tape roll (owner photo): fingers clawed over the rim, thumb on the flat face."""
    spec = edge(tri)
    spec.update(grip='tape_claw', intent='Fingers clawed around the rim, thumb on the flat face.',
                fingers={'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'contact'},
                contact_segments=ANY, prior=['mug'])
    spec['split']['b'] = ['index', 'middle', 'ring']
    return spec


def stalk(tri):
    """Plants and bundles held by the stems (owner, 2026-09-29: razorgrain): fist around the
    thinnest band 15-40 % in from either end of any principal axis, not on the leaves or heads."""
    v = surface(tri)
    centre, axes, dims, _ = autospec.shape(tri)
    best = None
    for e, length in zip(axes, dims):
        if length < 8.0:
            continue
        t = (v - centre) @ e
        width = max(0.5, float(length) / 30)
        for side in (-1, 1):
            for f in np.linspace(0.15, 0.4, 6):
                station = (t.min() + f * length) if side < 0 else (t.max() - f * length)
                r, c = _band_radius(v, e, station + centre @ e, width)
                if r is not None and len(v[np.abs(t - station) < width]) >= 40 and (best is None or r < best[0]):
                    best = (r, c, e)
    r, c, e = best
    return dict(grip='shaft_power', intent='Fist around the stems, leaves and heads free.', fingers=ALL5, wrap=True,
                palm='contact', thumb_opposition=True, axes=[axis(e, D, 20, True)], anchor=pt(c),
                anchor_hand=power(min(r, 2.5)), anchor_range=2.0, prior=['knife'] if r < 1.5 else ['cylinder_bottle'])


def side_wrap(tri):
    """Upright round body too wide to close a fist on (owner thermos photo): palm flat on the side
    wall at mid-height, fingers spread around the body, thumb along the wall."""
    v = surface(tri)
    z = v[:, 2]
    mid = v[np.abs(z - (z.min() + z.max()) / 2) < max(0.5, np.ptp(z) / 20)]
    centre = mid.mean(0)
    radial = mid - centre
    radial[:, 2] = 0.0
    wall = mid[np.argmax(radial[:, 0])]                  # the +X wall; the left hand takes the far one
    return dict(grip='side_wrap', intent='Palm on the side wall, fingers spread around the body, thumb along the wall.',
                fingers=ALL5, palm='contact', thumb_opposition=False,
                axes=[axis([0, 0, 1], D, 25, True)], anchor=pt(wall), anchor_hand=[5.4, -1.5, -0.3], anchor_range=2.0,
                prior=['cylinder_bottle', 'mug'])


def _end_openings(v, centre, axes, dims):
    """Hollow ends: the slab at each end of each principal axis whose cross-section is a ring
    (armour legs, sleeves, helmet neck holes). Returns (hole radius, end direction, slab points)."""
    out = []
    # World up too: a helmet's neck hole faces down even when its principal axes are tilted.
    candidates = list(zip(axes, dims)) + [(np.array([0.0, 0.0, 1.0]), float(np.ptp(v[:, 2])))]
    for e, length in candidates:
        t = (v - centre) @ e
        width = max(1.5, 0.06 * float(length))
        for side in (1, -1):
            slab = v[(t * side) > (t * side).max() - width]
            if len(slab) < 60:
                continue
            flat = slab - slab.mean(0)
            flat -= np.outer(flat @ e, e)
            radius = np.linalg.norm(flat, axis=1)
            hole, outer = float(radius.min()), float(np.percentile(radius, 90))
            if hole > 2.0 and hole > 0.4 * outer:
                out.append((hole, e * side, slab))
    return out


def opening(tri):
    """Armour carried by an opening (owner, 2026-09-30: armour resting on the palm made no sense):
    fingers hooked inside the widest hollow end, thumb on the outer wall. Plates without an
    opening are held by the edge instead."""
    v = surface(tri)
    centre, axes, dims, _ = autospec.shape(tri)
    ends = _end_openings(v, centre, axes, dims)
    if not ends:
        spec = edge(tri)
        spec['intent'] = 'Armour plate held by its edge: thumb on the outside, fingers behind.'
        return spec
    hole, end, slab = max(ends, key=lambda o: o[0])
    middle = slab.mean(0)
    flat = slab - middle
    flat -= np.outer(flat @ end, end)
    k = int(np.argmax(np.linalg.norm(flat, axis=1)))
    radial = flat[k] / np.linalg.norm(flat[k])
    into = -end                                          # from the opening into the piece
    grip = slab[k] - radial * 0.4 + into * 1.0
    return dict(grip='rim_hook', intent='Carried by the opening: fingers hooked inside the rim, thumb on the outer wall.',
                fingers={'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'relaxed'},
                contact_segments=ANY, palm='free', thumb_opposition=True,
                axes=[axis(into, [1, 0, 0], 35), axis(radial, [0, -1, 0], 40)],
                anchor=pt(grip), anchor_hand=[6.0, -2.0, -2.5], anchor_range=3.0,
                split={'axis': pt(radial), 'point': pt(grip), 'a': ['thumb'], 'b': ['index', 'middle']},
                prior=['mug'], prior_weight=0.3)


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
    'edge': edge,
    'handle': handle,
    'handle_top': lambda v: handle(v, [0, 0, 1]),
    'apex_hook': apex_hook,
    'pinch_thick': lambda v: pinch_end(v, 'thick'),
    'fingertip': fingertip,
    'utensil': utensil,
    'stalk': stalk,
    'opening': opening,
    'side_wrap': side_wrap,
    'knife': knife,
    'brim': brim,
    'tape_claw': tape_claw,
    'tray': lambda tri: autospec.support_spec({}, tri.reshape(-1, 3), autospec.shape(tri)[0]),
}

ASSIGN = {
    # Upright vases and lamps: around the neck or body waist.
    'neck_vase': ['00061AF0', '00061AFB', '00061AB1', '00061AB6', '00061AD0', '00061ADF', '000AC8D9', '000AC8CF', '000AC8E0',
                  '0005E1AE', '0005E1B3', '000488CC', '0005E1AF', '0005E1B4', '000488BA', '000AC8EE', '000AC914', '000AC8EC',
                  '000AC909', '000AC8ED', '000AC913', '000AC8C8', '000AC8CA', '000AC8BF', '000AC8BE', '000AC8C0', '000B1647',
                  '0003F8C1', '00078309', '0007830A', '000EC8AD', '000488BC', '00061ABB', '00061AE0', '00061AFD', '000AC8C1', '000AC8CC', '000AC8E1', '000AC915', '000AC916', '000AC917'],
    'neck_bottle': ['000DF24D', '000DF221', '000DEDE1', '0004835A'],
    'neck_body': ['00176052', '00176053'],
    'neck_stem': ['0001D975', '000EC8B6'],
    'plant_stem': ['001EE1FF'],
    # Long tools by the handle.
    'shaft_thin': ['0005238F', '000E376A', '00059AEE', '001C9A67', '000AF88F', '000822CB', '00059B11'],
    'shaft_handle': ['00059B44', '000C9AD7', '00059B40'],
    'shaft_center': ['0023C85C'],
    # Open containers and armour by an opening's rim.
    'rim_top': ['0005E1B1', '0005E1B6', '000AC91B', '000AC918', '000AC91A', '0001A333', '0001A32F', '0011DA11',
                '0006D140', '000E3776', '000A81AF'],
    # Flat boxes, boards and sheets by an edge.
    'edge': ['0005821E', '00159F0D', '001A6396', '001D33D2', '000E1FF6', '000E3782', '001CC26F',
             '00034604', '001921D8', # Owner (2026-09-29): books by the side edge, thumb on the front cover, fingers behind.
             '0015799C', '0015799E'],
    # Handle bars.
    'handle': ['0005927E', '00059AD1', '000FCE33', '0004B273', '001C7F23', '000BA073', '00140C3B', '000754E4', '00059AEC', '0003D3A8', '00059B0C',
               '00163A12'],
    'handle_top': ['0011DA0F', '001C7F2B'],
    'apex_hook': ['00090E5E'],
    'pinch_thick': ['000195B5', '00059B3F', '0013FF41'],
    'fingertip': ['0017A772'],
    # Owner reference photos, 2026-09-29.
    'utensil': ['00059B10', '00140B29', '00060E8B'],
    'knife': ['00059AE1', '00140B2F'],
    'tape_claw': ['0004D1F2'],
    # Plants and bundles by the stems (owner, razorgrain).
    'stalk': ['000E0043', '000F742E', '001C4013', '001C400D', '000E34E9', '001C4011'],
    # Owner thermos photo (coffee tin approved 2026-09-30): round bodies too wide for a fist, palm on the side wall.
    'side_wrap': ['00020191', '0001D95B', '0001D95C', '00020194', '0003F8C0', '0004693B', '00060EA2', '000822D3', '0009BC88', '000A018C',
                  '000A018E', '000A0190', '000A50F5', '000A50F7', '000B91FF', '000BA3F7', '000BA3F8', '000DF265', '000EC8B8',
                  '000FAFEB', '0013A3E0', '00173B13', '001994AB', '001A7DA5', '001A7DA6', '001AB5ED', '001AB5EE', '001C0FC2',
                  '000488B8', '0005E1AD', '0005E1B2', '00061ABC', '00061AE1', '00061AFE', '000AC8C2', '000AC8CD', '000AC8E3',
                  '000AC8E6', '000AC8EA'],
    'brim': ['00248FDE', '000E3710', '001E5F6C', '000E517D', '000316D4', '00144F04', '000F6D89', '000F6D86', '000F6D85',
             '001FA250', '000A28D8', '000FC104', '001F9790', '000E5086', '000A36C0', '000B3F4D', '000A740E', '0014E58E',
             '00118865', '000FC396', '000E2E2E', '000DF457', '0012571C'],
    # Too thick to pinch at an edge: carried flat on the palm.
    'tray': ['0006B165'],
    # Armour and power armour carried by an opening or an edge (owner, 2026-09-30).
    'opening': [
               '00154AC2', '00154ABF', '00154ABD', '00154AC0', '00140C51', '00140C4E', '00140C4C', '00140C4F', '00140C42', '00140C4A',
               '00140C3D', '00140C3F', '00154AC8', '00154AC5', '00154AC3', '00154AC6', '00140C57', '00140C54', '00140C52', '00140C55',
               '00140C53', '00140C56', '00248FD3', '00248FD4', '00248FD6', '00248FD7', '00248FD8', '00248FD9', '00248FDA', '00248FDB',
               '00248FDC', '00248FDD', '00248FDF', '00248FE0', '00248FE1', '00248FE2', '00248FE3', '0013BCD1', '00023432', '000F6D8C',
               '0011D3C6', '0011E2C8', '0011D3C4', '0011D3C3', '000AF0EB', '000AF0EA', '000AF0EE', '000AF0F7', '000AF0F6', '000AF0E4',
               '001B5ACC', '0009C05B', '0018B210', '001C67B1', '001C67B4', '001C67B2', '001C67B3', '000DEDE9', '000DEDE7', '000E370E',
               '0004322C', '000D4166', '00042565', '001184C1', '0018B214', '000CEAC4', '001574C7', '000FFC21', '001153DB', '000E1AF8',
               '000E1AF6', '000E1A39', '001FE1A6', '000DEDEB', '0007B9C3', '000D415A', '0011E46D', '0004B933', '000787D3', '000536C2',
               '000536C4', '001C2214', '001C2216', '000E517B', '0001F17B', '000787D8', '000787DB', '000732B5', '0007239E', '000787EC',
               '0008158D', '000B2D8E', '000B2D8D', '0018E417', '0018E419', '0018E41B', '0018E411', '0018E40F', '0018E413', '0018E40D',
               '0018E415', '000AF0E2', '00117EB7', '000E4501', '000E44FF', '00136335', '0018796A', '00187976', '0018796C', '00187970',
               '00187974', '00156C0B', '000821B6'],
}
# Clipboards and folders: fingers flat behind, thumb in front.
READING = ['0008E739', '0022579F', '0001F92F', '0001CAD1']
SIDE_HANDLE = []


def main(only=None, unlock=False):
    locked = set() if unlock else {spec_id for spec_id, _ in catalog.locked()}   # a spec serves both hands
    written = []
    for family, ids in ASSIGN.items():
        for spec_id in ids:
            if only and spec_id not in only:
                continue
            if spec_id in locked:
                continue                                 # locked-poses.md: keep the approved spec
            triangles, name = assets.load(spec_id)
            spec = FAMILIES[family](triangles)
            if spec is None:
                print(f'{spec_id} {name}: no {family} found, spec left unchanged')
                continue
            spec = {'form_id': spec_id, 'name': name, 'authored': f'manual family {family}', **spec}
            (SPECS / f'{spec_id}.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')
            written.append(spec_id)
    for spec_id in READING:
        if spec_id in locked:
            continue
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
    args = [a for a in sys.argv[1:] if a != '--unlock']
    main(set(args) or None, '--unlock' in sys.argv[1:])
