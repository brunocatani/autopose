"""Copy the owner's in-game poses onto similar objects.

The owner saved a comic (Taboo Tattoos) and a receipt (Surgery Receipt) in game on
2026-09-30 and asked that comics, magazines, newspapers, notes and receipts take the
same grip (RadAway too): one corner or end in a loose fist, thumb over the front, the item hanging
diagonally past the thumb and index side. Each target keeps the owner's exact hand
(finger joints included) at the matching corner of its own mesh:

    hand <- corner frame of the owner's object  ==  hand <- corner frame of the target

A corner frame has its origin at a corner of the item's principal rectangle, u along
the long edge and v along the short edge (both pointing inward) and n = u x v. Each
hand takes the corner at the owner's corner signs, so the two hands hold different
corners as the owner did. Books are excluded: they keep the side-edge grip.

    python tools/owner_templates.py --list      # show targets
    python tools/owner_templates.py --write     # write specs and results for every target
"""
import argparse
import json
import re
import sys

import numpy as np

from autopose import assets, autospec, catalog
from autopose.config import DATA, OFFSET_MAKER
from autopose.rig import matrix_to_quat, quat_to_matrix
from autopose.run import RESULTS, SPECS, grab_proxy

TEMPLATES = {'comic': '00184DA5', 'receipt': '000347D5'}
# Objects outside the paper rule that the owner asked to hold the same way.
EXTRA = {'00023742': 'comic'}          # RadAway bag (owner, 2026-09-30)
# Packaging boxes (owner, 2026-09-30: "like the magazine, but adapted"): the comic's hand placement
# at a box corner, then the fingers close onto the box (search), because a 4-10 unit box does not
# fit the fist the owner closed around a thin comic.
BOXES = ['00059A71', '001C9E96', '000E3760', '0002FBE4', '000E3768', '0008FCA8', '00159F0D', '0005821E',
         '0005821C', '000E376E', '000330B4', '000E3778', '0005821A', '000E3770', '000E3782', '000330F2',
         '000366BD', '000E3780', '0006B165', '000366B9']
STRIP_RATIO = 2.0                    # long/short edge; strips take the receipt, sheets the comic
# Boxes whose corner does not fit the owner's exact angle (short deep boxes, long cartons, the
# biggest boxes): the corner goes into the fist diagonally instead (the template taken in the
# comic's principal frame, which runs 45 degrees to its edges). Chosen by searched energy.
BOX_DIAGONAL = {'00159F0D', '0005821E', '0005821A', '000E3770', '0005821C', '000E376E', '000E3782', '0006B165'}
EXCLUDE = re.compile(r'holotape|holodisk|key\b|\bpen\b|pencil|textbook', re.I)   # books keep the side-edge grip


def _frame(tri):
    centre, axes, dims, _ = autospec.shape(np.asarray(tri, float))
    return centre, np.asarray(axes, float), np.asarray(dims, float)


def _box_frame(tri):
    """Frame of a box along its edges. On a nearly square box the principal axes run diagonally,
    so the in-plane edges come from the side faces: their normals, projected into the face plane,
    point along the edges (four-fold symmetric, hence the angle times four)."""
    tri = np.asarray(tri, float)
    _, axes, _ = _frame(tri)
    e3 = axes[2]
    normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    area = np.linalg.norm(normal, axis=1)
    keep = area > 1e-9
    normal, area = normal[keep] / area[keep, None], area[keep]
    side = np.abs(normal @ e3) < 0.3
    a, b = axes[0], np.cross(e3, axes[0])
    angle = np.arctan2(normal[side] @ b, normal[side] @ a)
    phase = np.angle(np.sum(area[side] * np.exp(4j * angle))) / 4
    edges = [np.cos(phase) * a + np.sin(phase) * b, -np.sin(phase) * a + np.cos(phase) * b]
    points = tri.reshape(-1, 3)
    low, high = [], []
    for e in edges + [e3]:
        d = points @ e
        low.append(d.min()); high.append(d.max())
    dims = np.array(high) - np.array(low)
    order = [0, 1] if dims[0] >= dims[1] else [1, 0]
    e1, e2 = edges[order[0]], edges[order[1]]
    if np.dot(np.cross(e1, e2), e3) < 0:
        e2 = -e2
    basis = np.array([e1, e2, e3])
    mid = (np.array(high) + np.array(low)) / 2
    centre = np.array(edges + [e3]).T @ mid
    return centre, basis, np.array([dims[order[0]], dims[order[1]], dims[2]])


def corner_frame(tri, s1, s2, box=False):
    """(origin, 3x3 columns u, v, n) of the corner at signs s1 (long axis), s2 (short axis)."""
    centre, (e1, e2, _), (l1, l2, _) = (_box_frame if box else _frame)(tri)
    origin = centre + s1 * e1 * l1 / 2 + s2 * e2 * l2 / 2
    u, v = -s1 * e1, -s2 * e2
    return origin, np.column_stack([u, v, np.cross(u, v)])


def owner_pose(form_id, hand):
    project = json.loads((OFFSET_MAKER / 'workspace' / f'Fallout4.esm_{form_id}.project.json').read_text(encoding='utf-8'))
    pose = project[hand]
    if not pose['reviewNote'].startswith('Owner pose'):
        raise SystemExit(f'{form_id} {hand} is not the owner pose ({pose["reviewNote"][:40]!r})')
    rotation = quat_to_matrix(np.array(pose['rotation'], float))
    origin = np.array(pose['translate'], float) + grab_proxy(hand)         # object origin in hand space
    return rotation, origin, pose['joints']


def held_corner(tri, rotation, origin, hand, box=False):
    """Signs of the corner nearest the hand's grab proxy."""
    proxy = rotation.T @ (grab_proxy(hand) - origin)                        # proxy in object space
    centre, (e1, e2, _), _ = (_box_frame if box else _frame)(tri)
    return (1.0 if np.dot(proxy - centre, e1) >= 0 else -1.0), (1.0 if np.dot(proxy - centre, e2) >= 0 else -1.0)


def template(kind, box=False):
    """Owner pose relative to the held corner. Papers use the principal frame (their installed
    poses were made with it); boxes use the edge frame, since the comic's principal axes run
    diagonally and only matched boxes whose axes happened to be diagonal too."""
    form_id = TEMPLATES[kind]
    spec_id = json.load(open(DATA / 'spec_map.json'))[form_id]
    tri, _ = assets.load(spec_id)
    out = {}
    for hand in ('right', 'left'):
        rotation, origin, joints = owner_pose(form_id, hand)
        signs = held_corner(tri, rotation, origin, hand, box)
        corner, frame = corner_frame(tri, *signs, box=box)
        out[hand] = {'signs': signs, 'hand_from_corner': (rotation @ frame, rotation @ corner + origin), 'joints': joints}
    return form_id, out


def targets():
    spec_map = json.load(open(DATA / 'spec_map.json'))
    chosen = {}
    for items in catalog.targets().values():
        for item in items:
            spec_id = spec_map.get(item['form_id'])
            name = item['name']
            if not spec_id or spec_id in chosen or EXCLUDE.search(name):
                continue
            if item['record_type'] not in ('BOOK', 'MISC', 'NOTE'):
                continue
            tri, _ = assets.load(spec_id)
            _, _, (l1, l2, l3) = _frame(tri)
            if l3 >= 4 or l1 < 7 or not (autospec.PAPER.search(name.lower()) or item['record_type'] == 'BOOK'):
                continue
            chosen[spec_id] = (name, 'receipt' if l1 / l2 >= STRIP_RATIO else 'comic')
    for spec_id, kind in EXTRA.items():
        chosen[spec_id] = (assets.load(spec_id)[1], kind)
    return chosen


def write(spec_id, name, kind, tpl):
    form_id, poses = tpl
    tri, _ = assets.load(spec_id)
    for hand in ('right', 'left'):
        p = poses[hand]
        # The owner's corner signs on this mesh's principal frame: the owner's own mesh (and the
        # forms sharing it) gets the owner's pose back exactly; the hands hold different corners.
        corner, frame = corner_frame(tri, *p['signs'], box=True)
        hand_rotation, hand_corner = p['hand_from_corner']
        rotation = hand_rotation @ frame.T
        origin = hand_corner - rotation @ corner
        spec = {'form_id': spec_id, 'name': name, 'grip': 'owner_corner', 'template': form_id,
                'intent': "Owner's in-game grip: corner in a loose fist, thumb over the front, item hanging past the thumb.",
                'anchor': corner.round(4).tolist(), 'anchor_hand': [0.0, 0.0, 0.0], 'axes': []}
        q = matrix_to_quat(rotation)
        result = {'form_id': spec_id, 'hand': hand, 'name': name, 'energy': 0.0, 'template': form_id,
                  'spec': spec, 'rotation': (q / np.linalg.norm(q)).tolist(), 'position': (rotation @ corner + origin).tolist(),
                  'joints': p['joints']}
        (RESULTS / f'{spec_id}.{hand}.json').write_text(json.dumps(result, indent=1), encoding='utf-8')
    spec = dict(spec); spec.pop('anchor_hand'); spec.pop('axes')
    (SPECS / f'{spec_id}.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')


def write_box(spec_id, tpl):
    """Searchable spec from the owner's right-hand comic corner: the corner frame and hand position
    as targets, fingers free. The left hand is derived like every other left pose (handedness.py:
    mirrored to the opposite corner, thumb still on the front): the owner's left fist sits too deep
    for a thick box."""
    form_id, poses = tpl
    tri, name = assets.load(spec_id)
    p = poses['right']
    corner, frame = corner_frame(tri, *p['signs'], box=True)
    hand_rotation, hand_corner = p['hand_from_corner']
    spec = {'form_id': spec_id, 'name': name, 'grip': 'owner_box_corner', 'template': form_id,
            'intent': "Owner's magazine grip adapted to a box: a corner in the hand, thumb on the front, fingers on the back.",
            'fingers': {'thumb': 'contact', 'index': 'contact', 'middle': 'contact', 'ring': 'contact', 'pinky': 'contact'},
            'contact_segments': {'index': 'any', 'middle': 'any', 'ring': 'any', 'pinky': 'any'}, 'palm': 'free',
            'thumb_opposition': True, 'prior': ['bowl'], 'prior_weight': 0.3,
            'anchor': corner.round(4).tolist(), 'anchor_hand': [float(c) for c in hand_corner], 'anchor_range': 3.5,
            'axes': [{'object': frame[:, 0].round(4).tolist(), 'hand': [float(c) for c in hand_rotation[:, 0]],
                      'tolerance_deg': 60, 'symmetric': False},
                     {'object': frame[:, 2].round(4).tolist(), 'hand': [float(c) for c in hand_rotation[:, 2]],
                      'tolerance_deg': 30, 'symmetric': False}],
            'split': {'axis': frame[:, 2].round(4).tolist(), 'point': corner.round(4).tolist(),
                      'a': ['thumb'], 'b': ['index', 'middle']}}
    (SPECS / f'{spec_id}.json').write_text(json.dumps(spec, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--write', action='store_true')
    parser.add_argument('--boxes', action='store_true', help='write the searchable box specs')
    args = parser.parse_args()
    if args.boxes:
        edge, diagonal = template('comic', box=True), template('comic')
        for spec_id in BOXES:
            write_box(spec_id, diagonal if spec_id in BOX_DIAGONAL else edge)
        print(f'{len(BOXES)} box specs written; search them with the GPU search')
        return
    chosen = targets()
    for spec_id, (name, kind) in sorted(chosen.items(), key=lambda kv: kv[1]):
        print(spec_id, kind.ljust(8), name)
    print(len(chosen), 'targets')
    if args.write:
        tpls = {kind: template(kind) for kind in TEMPLATES}
        for spec_id, (name, kind) in chosen.items():
            write(spec_id, name, kind, tpls[kind])
        print('written')


if __name__ == '__main__':
    main()
