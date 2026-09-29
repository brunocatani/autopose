"""Hand skin model learned from Offset Maker's rendered (skinned) hand.

The editor skins FRIK's hand mesh on the finger bones. Rather than parsing the
NIF, we sample posed hand meshes from the running editor and fit linear-blend
skinning weights per vertex (root + finger bones). The fitted model reproduces
the editor mesh for any joint set without the editor.
"""
import numpy as np

from . import editor
from .config import DATA
from .rig import Rig, axis_angle_quat, quat_mul, quat_to_matrix

def skin_path(hand):
    return DATA / f'hand_skin_{hand}.npz'


SKIN_PATH = skin_path('right')


def bone_matrices(rig, joints):
    """4x4 hand-space transforms: index 0 = hand root (identity), 1..15 = finger joints."""
    pos, rot = rig.forward(joints)
    m = np.tile(np.eye(4), (16, 1, 1))
    m[1:, :3, :3] = quat_to_matrix(rot)
    m[1:, :3, 3] = pos
    return m


def random_joints(rig, rng):
    values = rng.uniform(0.0, 1.6, 15)
    joints = rig.joints_from_scalars(values)
    for i in (0, 1, 2):
        joints[i] = quat_mul(joints[i], axis_angle_quat(rng.normal(0, 0.25, 3)))
    return joints


def _capture(joints):
    editor.edit('set_joints', {'joints': [{'index': i, 'rotation': list(map(float, joints[i]))} for i in range(15)]})
    return np.array(editor.call('meshes')['handTriangles'], float)


def _candidates(rest_vertices, joint_pos):
    """Root plus the three bones of the two nearest fingers."""
    d = np.linalg.norm(rest_vertices[:, None] - joint_pos[None], axis=-1)
    finger_d = d.reshape(len(rest_vertices), 5, 3).min(2)
    order = np.argsort(finger_d, 1)[:, :2]
    cands = [np.concatenate([[0], 1 + f0 * 3 + np.arange(3), 1 + f1 * 3 + np.arange(3)]) for f0, f1 in order]
    return np.array(cands)


def fit(samples=40, seed=11, hand='right'):
    """Sample the editor on the current (scratch) document and fit the skin. Never saves;
    the caller must discard the scratch document (close the editor without saving)."""
    rig = Rig(hand)
    editor.edit('select_hand', {'hand': hand})
    rng = np.random.default_rng(seed)
    ref_joints = rig.joints_from_scalars([1.0] * 15)
    corner_ref = _capture(ref_joints)
    rest, index = np.unique(np.round(corner_ref, 4), axis=0, return_inverse=True)
    index = index.reshape(-1)
    first = np.zeros(len(rest), int)
    first[index[::-1]] = np.arange(len(index))[::-1]
    ref_m = bone_matrices(rig, ref_joints)
    ref_inv = np.linalg.inv(ref_m)
    poses, targets = [], []
    for _ in range(samples):
        joints = random_joints(rig, rng)
        corners = _capture(joints)
        poses.append(bone_matrices(rig, joints))
        targets.append(corners[first])
    poses = np.array(poses)
    targets = np.array(targets)
    pos_ref, _ = rig.forward(ref_joints)
    cands = _candidates(rest, pos_ref)
    rest_h = np.concatenate([rest, np.ones((len(rest), 1))], 1)
    # Each candidate bone's prediction of every vertex in every sample.
    local = np.einsum('bij,vj->vbi', ref_inv, rest_h)                     # (V, 16, 4)
    pred = np.einsum('sbij,vbj->vsbi', poses, local)[..., :3]             # (V, S, 16, 3)
    weights = np.zeros((len(rest), 16))
    for v in range(len(rest)):
        c = list(cands[v])
        while True:
            a = pred[v][:, c, :].transpose(0, 2, 1).reshape(-1, len(c))   # (S*3, C)
            y = targets[:, v].reshape(-1)
            # Sum-to-one constraint: eliminate the last weight.
            a2 = a[:, :-1] - a[:, -1:]
            y2 = y - a[:, -1]
            w, *_ = np.linalg.lstsq(a2, y2, rcond=None)
            w = np.append(w, 1 - w.sum())
            if (w >= -1e-6).all() or len(c) == 1:
                break
            c.pop(int(np.argmin(w)))
        weights[v, c] = np.clip(w, 0, None) / max(np.clip(w, 0, None).sum(), 1e-9)
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez(skin_path(hand), rest=rest, weights=weights, ref_inv=ref_inv, corner_index=index,
             rig_hash=rig.source_hash)
    return rest, weights, ref_inv, poses, targets


class HandSkin:
    def __init__(self, hand='right'):
        data = np.load(skin_path(hand))
        self.hand = hand
        self.rig = Rig(hand)
        self.rest = data['rest']
        self.weights = data['weights']
        self.corner_index = data['corner_index']
        rest_h = np.concatenate([self.rest, np.ones((len(self.rest), 1))], 1)
        self.local = np.einsum('bij,vj->vbi', data['ref_inv'], rest_h)[..., :3]
        self.active = [np.nonzero(self.weights[:, b])[0] for b in range(16)]
        self.faces = self.corner_index.reshape(-1, 3)
        pos_ref, _ = self.rig.forward(self.rig.joints_from_scalars([1.0] * 15))
        # Segment ownership for reporting: nearest joint chain segment at the reference pose.
        self.owner = self._segment_owner(pos_ref)
        self._build_anchors(pos_ref)

    def _segment_owner(self, pos):
        tips = pos.copy()
        for f in range(5):
            d = pos[f * 3 + 2] - pos[f * 3 + 1]
            tips[f * 3 + 2] = pos[f * 3 + 2] + d * 0.9
        starts = pos
        ends = np.array([pos[i + 1] if i % 3 < 2 else tips[i] for i in range(15)])
        st = ends - starts
        v = self.rest
        t = np.clip(((v[:, None] - starts[None]) * st[None]).sum(-1) / (st * st).sum(-1), 0, 1)
        d = np.linalg.norm(v[:, None] - (starts[None] + st[None] * t[..., None]), axis=-1)
        owner = d.argmin(1)
        owner[d.min(1) > 1.6] = -1                                        # palm / wrist
        return owner

    def _build_anchors(self, pos):
        """Per-vertex point inside the hand used to test whether skin has crossed a surface:
        the vertex projected onto its owning finger bone, or onto the palm mid-plane."""
        _, rot = self.rig.forward(self.rig.joints_from_scalars([1.0] * 15))
        m = quat_to_matrix(rot)
        self.anchor_local = np.zeros_like(self.rest)
        ends = self._segment_ends(pos, rot)
        for v, s in enumerate(self.owner):
            if s < 0:
                self.anchor_local[v] = [self.rest[v, 0], -0.25, self.rest[v, 2]]
                continue
            a, b = pos[s], ends[s]
            t = np.clip(np.dot(self.rest[v] - a, b - a) / np.dot(b - a, b - a), 0, 1)
            self.anchor_local[v] = (a + (b - a) * t - pos[s]) @ m[s]

    def _segment_ends(self, pos, rot):
        from .rig import quat_rotate
        return np.array([pos[i + 1] if i % 3 < 2 else pos[i] + quat_rotate(rot[i], np.array([1.1, 0, 0])) for i in range(15)])

    def anchors(self, joints):
        pos, rot = self.rig.forward(joints)
        m = quat_to_matrix(rot)
        out = self.anchor_local.copy()
        finger = self.owner >= 0
        s = self.owner[finger]
        out[finger] = np.einsum('vij,vj->vi', m[s], self.anchor_local[finger]) + pos[s]
        return out

    def pose(self, joints):
        """Hand-space vertex positions for 15 joint quaternions."""
        pos, rot = self.rig.forward(joints)
        m = quat_to_matrix(rot)
        out = self.weights[:, :1] * self.local[:, 0]
        for b in range(1, 16):
            idx = self.active[b]
            if len(idx):
                out[idx] += self.weights[idx, b:b + 1] * (self.local[idx, b] @ m[b - 1].T + pos[b - 1])
        return out
