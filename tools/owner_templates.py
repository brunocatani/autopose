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
STRIP_RATIO = 2.0                    # long/short edge; strips take the receipt, sheets the comic
EXCLUDE = re.compile(r'holotape|holodisk|key\b|\bpen\b|pencil|textbook', re.I)   # books keep the side-edge grip


def _frame(tri):
    centre, axes, dims, _ = autospec.shape(np.asarray(tri, float))
    return centre, np.asarray(axes, float), np.asarray(dims, float)


def corner_frame(tri, s1, s2):
    """(origin, 3x3 columns u, v, n) of the corner at signs s1 (long axis), s2 (short axis)."""
    centre, (e1, e2, _), (l1, l2, _) = _frame(tri)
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


def held_corner(tri, rotation, origin, hand):
    """Signs of the corner nearest the hand's grab proxy."""
    proxy = rotation.T @ (grab_proxy(hand) - origin)                        # proxy in object space
    centre, (e1, e2, _), _ = _frame(tri)
    return (1.0 if np.dot(proxy - centre, e1) >= 0 else -1.0), (1.0 if np.dot(proxy - centre, e2) >= 0 else -1.0)


def template(kind):
    form_id = TEMPLATES[kind]
    spec_id = json.load(open(DATA / 'spec_map.json'))[form_id]
    tri, _ = assets.load(spec_id)
    out = {}
    for hand in ('right', 'left'):
        rotation, origin, joints = owner_pose(form_id, hand)
        signs = held_corner(tri, rotation, origin, hand)
        corner, frame = corner_frame(tri, *signs)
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
        corner, frame = corner_frame(tri, *p['signs'])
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--write', action='store_true')
    args = parser.parse_args()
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
