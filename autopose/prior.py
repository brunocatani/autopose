"""Hand-pose prior learned from recorded human grasps (OakInk-Shape, CC BY-NC-SA 3.0).

Each grasp becomes 12 finger bend angles (knuckle, middle, tip for index,
middle, ring, pinky) in degrees from a flat hand. OakInk stores MANO poses as
axis-angle with flat_hand_mean=True; every finger joint is ~1-DOF, so the bend
is the projection on that joint's dominant rotation axis. A Gaussian per
object category (and one over everything) scores how human a FRIK pose is.

    python -m autopose.prior build     # data/prior.npz from data/external/oakink
"""
import json
import sys
from pathlib import Path

import numpy as np

from .config import DATA

OAKINK = DATA / 'external' / 'oakink'
PRIOR_PATH = DATA / 'prior.npz'
# MANO joint order: 1-3 index, 4-6 middle, 7-9 pinky, 10-12 ring, 13-15 thumb.
_MANO_FINGERS = [(1, 2, 3), (4, 5, 6), (10, 11, 12), (7, 8, 9)]   # index, middle, ring, pinky
_HANDOVER = '0004'


def _source(path):
    for d in (path.parent, path.parent.parent):
        p = d / 'source.txt'
        if p.exists():
            return p.read_text().strip()
    return ''


def build():
    poses = np.load(OAKINK / 'poses.npy')                       # (N, 16, 3) axis-angle
    files = [Path(f) for f in json.loads((OAKINK / 'pose_files.json').read_text())]
    intents = np.array([(_source(f).split('/')[1].split('_')[1] if _source(f) else '') for f in files])
    categories = np.array([f.parts[4] for f in files])
    bends = np.zeros((len(poses), 12))
    for i, joints in enumerate(_MANO_FINGERS):
        for k, j in enumerate(joints):
            v = poses[:, j]
            axis = np.linalg.svd(v, full_matrices=False)[2][0]
            flex = v @ axis
            if flex.mean() < 0:
                flex = -flex
            bends[:, i * 3 + k] = np.degrees(flex)
    keep = intents != _HANDOVER
    out = {}
    groups = {'all': keep}
    for cat in np.unique(categories):
        mask = keep & (categories == cat)
        if mask.sum() >= 40:
            groups[cat] = mask
    for name, mask in groups.items():
        x = bends[mask]
        mean = x.mean(0)
        cov = np.cov(x, rowvar=False) + np.eye(12) * 16.0          # 4 deg^2 floor per joint
        out[f'{name}__mean'] = mean
        out[f'{name}__precision'] = np.linalg.inv(cov)
        out[f'{name}__count'] = np.array(mask.sum())
    np.savez(PRIOR_PATH, **out)
    return {name: int(mask.sum()) for name, mask in groups.items()}


class HandPrior:
    def __init__(self, categories=None, path=PRIOR_PATH):
        data = np.load(path)
        names = [c for c in (categories or []) if f'{c}__mean' in data.files] or ['all']
        # Pool the chosen categories by count-weighted averaging of their moments.
        counts = np.array([float(data[f'{n}__count']) for n in names])
        means = np.array([data[f'{n}__mean'] for n in names])
        covs = np.array([np.linalg.inv(data[f'{n}__precision']) for n in names])
        w = counts / counts.sum()
        self.mean = (w[:, None] * means).sum(0)
        cov = (w[:, None, None] * (covs + np.einsum('ni,nj->nij', means - self.mean, means - self.mean))).sum(0)
        self.precision = np.linalg.inv(cov)
        self.categories = names

    def energy(self, bends_deg, active):
        """Squared Mahalanobis distance per active dimension (fingers flagged in `active`)."""
        idx = np.concatenate([np.arange(f * 3, f * 3 + 3) for f in range(4) if active[f]]) if any(active) else None
        if idx is None:
            return 0.0
        d = bends_deg[idx] - self.mean[idx]
        cov = np.linalg.inv(self.precision)[np.ix_(idx, idx)]
        return float(d @ np.linalg.solve(cov, d)) / len(idx)


def frik_bends(pos, mats):
    """Knuckle/middle/tip bend (degrees) of index..pinky from FRIK FK output, flexion positive.
    Holds for both hands: the left rig is a mirror, which flips both the chain and the axis."""
    out = np.zeros(12)
    z = np.array([0.0, 0.0, 1.0])
    for i, f in enumerate(range(1, 5)):
        meta = pos[f * 3].copy()
        meta[2] = 0.0
        dirs = [meta / np.linalg.norm(meta)] + [mats[f * 3 + k][:, 0] for k in range(3)]
        for k in range(3):
            a, b = dirs[k], dirs[k + 1]
            out[i * 3 + k] = -np.degrees(np.arctan2(np.dot(np.cross(a, b), z), np.dot(a, b)))
    return out


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] == 'build':
    print(json.dumps(build(), indent=1))
