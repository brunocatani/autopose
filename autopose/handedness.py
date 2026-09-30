"""Left-hand specs at a distinct place on the object.

Owner rule (2026-09-29): the left pose must not be the right pose's spot with the
hand mirrored; it holds the object at another place, preferably the opposite one.

A left hand is the right pose seen in a mirror. A rigid object cannot be mirrored,
so the mirror goes through the object's own best symmetry plane (the principal plane
through the mesh centre that maps the surface onto itself best). The mirrored pose
is then turned 180 degrees about an object axis through the centre:

- bodies, necks and shafts turn about their grip axis (the palm goes to the far
  side); long shafts also move one hand width along the shaft;
- flat and small items, rims and supports turn about their thin (or up) axis (the
  grip goes to the opposite edge or side);
- single functional features (one handle, a utensil's eating grip) keep the plain
  hand mirror: there is no second handle, and a flipped spoon or pen would point the
  wrong way. So does any object whose turned grip point is not on the same kind of
  surface (a cap's visor exists only at the front).

Every object-space field of the right spec goes through that map, and the right hand's
searched palm and finger directions go with it as axes, so the left search starts at,
and stays near, the mapped pose.
"""
import json

import numpy as np

from .autospec import shape
from .geometry import Mesh
from .rig import quat_to_matrix

GRIP_AXIS = {'power_wrap', 'shaft_power', 'bottle_neck', 'neck_wrap', 'side_wrap'}
THIN_AXIS = {'reading', 'edge_pinch', 'edge_grip', 'rim_pinch', 'pinch', 'box_pinch', 'box_end', 'tape_claw'}
UP_AXIS = {'support', 'fingertip', 'rim_hook', 'lug_hook', 'brim_pinch'}
MIRROR_ONLY = {'top_handle_hook', 'handle_power', 'handle_hook', 'handle_bar', 'top_handle', 'hook', 'utensil', 'tripod'}
LONG_SHAFT = 30.0            # game units; shorter shafts only change side
HAND_WIDTH = 8.0
PALM_TOLERANCE_DEG = 40
PALM_HAND = [0.0, 1.0, 0.0]  # hand-space direction from the held object toward the palm
FINGERS_HAND = [1.0, 0.0, 0.0]
SYMMETRY_SAMPLES = 700
OPPOSITE_TOLERANCE = 1.0      # game units; the turned grip point must sit as deep in the surface


def _surface(triangles, count, seed=0):
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) + 1e-12
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(triangles), size=count, p=area / area.sum())
    u, w = rng.random(count), rng.random(count)
    flip = u + w > 1
    u, w = np.where(flip, 1 - u, u), np.where(flip, 1 - w, w)
    return a[pick] + (b[pick] - a[pick]) * u[:, None] + (c[pick] - a[pick]) * w[:, None]


def _mesh(triangles):
    area = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
    return Mesh(triangles[area > 1e-9])                  # zero-area triangles break the closest-point query


def _mirror(triangles, mesh, center, principal, anchor):
    """Reflection across the principal plane (through the centre) the surface is most symmetric
    about. Planes within noise of the best (a box has three) prefer the one that keeps the grip
    point in place, so only the turn moves the grip."""
    points = _surface(triangles, SYMMETRY_SAMPLES) - center
    options = []
    for n in principal:
        reflect = np.eye(3) - 2.0 * np.outer(n, n)
        error = float(mesh.closest(center + points @ reflect.T)[0].mean())   # mirrored surface off the mesh
        moved = float(np.linalg.norm(reflect @ (anchor - center) - (anchor - center)))
        options.append((error, moved, reflect))
    best = min(o[0] for o in options)
    tied = [o for o in options if o[0] <= best + max(0.05, 0.2 * best)]
    return min(tied, key=lambda o: o[1])[2]


def left_spec(data, triangles, right_result):
    """Object-space data of the left spec (hand space is mirrored later by Spec)."""
    grip = data.get('grip')
    if grip in MIRROR_ONLY:
        return data
    if grip not in GRIP_AXIS | THIN_AXIS | UP_AXIS:
        raise ValueError(f'{data["form_id"]}: no left-hand placement rule for grip {grip!r}')
    if right_result is None:
        raise ValueError(f'{data["form_id"]}: the left spec needs the right hand searched first')
    triangles = np.asarray(triangles, float)
    center, principal, _, _ = shape(triangles)            # the same area-weighted frame the specs were built in
    if grip in GRIP_AXIS:
        axis = np.asarray(data['axes'][0]['object'], float)
    elif grip in THIN_AXIS:
        axis = np.asarray(principal[2], float)
    else:
        axis = np.array([0.0, 0.0, 1.0])
    axis /= np.linalg.norm(axis)
    turn = 2.0 * np.outer(axis, axis) - np.eye(3)          # 180 degrees about axis
    mesh = _mesh(triangles)
    anchor = np.asarray(data['anchor'], float)
    linear = turn @ _mirror(triangles, mesh, center, principal, anchor)   # a mirror, then the turn
    turned = center + linear @ (anchor - center)
    depth = mesh.closest(np.array([anchor, turned]))[0]
    if abs(float(depth[1] - depth[0])) > OPPOSITE_TOLERANCE:
        # The opposite place is not the same surface (a cap's visor exists only at the front):
        # the owner prefers opposite places, so this object keeps the plain hand mirror.
        return data
    vector = lambda v: [round(float(c), 4) for c in linear @ np.asarray(v, float)]
    point = lambda p: [round(float(c), 4) for c in center + linear @ (np.asarray(p, float) - center)]

    out = json.loads(json.dumps(data))
    out['anchor'] = point(data['anchor'])
    for a in out.get('axes', []):
        a['object'] = vector(a['object'])
    for key in ('threads', 'touch', 'keep_free'):
        for item in out.get(key, []):
            item['point'] = point(item['point'])
            side = item.get('side')
            if side:
                # Plane n.x = b maps to n'.x = b - n.c + n'.c with n' = L n (L orthogonal, pivot c).
                n0 = np.asarray(side['axis'], float) / np.linalg.norm(side['axis'])
                side['axis'] = vector(n0)
                shift = float(np.dot(np.asarray(side['axis']), center) - np.dot(n0, center))
                for bound in ('above', 'below'):
                    if bound in side:
                        side[bound] += shift
    for pin in out.get('pins', []):
        pin['object_point'] = point(pin['object_point'])
    if out.get('split'):
        out['split']['point'] = point(out['split']['point'])
        out['split']['axis'] = vector(out['split']['axis'])

    if grip == 'shaft_power':
        along = np.asarray(out['axes'][0]['object'], float)
        along /= np.linalg.norm(along)
        extent = triangles.reshape(-1, 3) @ along
        if extent.max() - extent.min() >= LONG_SHAFT:
            anchor = np.asarray(out['anchor'])
            toward_center = np.sign(np.dot(center - anchor, along)) or 1.0
            out['anchor'] = (anchor + along * toward_center * HAND_WIDTH).tolist()

    right = quat_to_matrix(np.asarray(right_result['rotation'], float)).T   # hand -> object directions
    out['axes'] = out.get('axes', []) + [
        {'object': vector(right @ np.asarray(direction)), 'hand': direction,
         'tolerance_deg': PALM_TOLERANCE_DEG, 'symmetric': False, 'role': 'left_side'}
        for direction in (PALM_HAND, FINGERS_HAND)]
    out['left_placement'] = f'mirrored through the best symmetry plane, turned 180 deg about {np.round(axis, 3).tolist()}'
    return out
