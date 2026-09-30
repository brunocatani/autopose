"""Grasp model: object placement + thumb base from the optimizer, finger curls by closure.

Hand space (Offset Maker / ROCK grab-proxy frame): +X along the fingers, -Y out of
the palm, -Z toward the thumb/index side. Objects are placed as
hand = R (v - anchor) + position.
"""
import json
import math

import numpy as np

from . import fastrig
from .geometry import Mesh
from .prior import PRIOR_PATH, HandPrior, frik_bends
from .rig import axis_angle_quat, quat_mul, quat_rotate, quat_to_matrix
from .skin import HandSkin

FINGERS = ('thumb', 'index', 'middle', 'ring', 'pinky')
CONTACT_TARGET = -0.12        # skin overlap aimed for (owner: touch + slight overlap)
MAX_OVERLAP = 0.30            # owner-confirmed maximum overlap (bottle reference)
CURL_RANGE = (0.0, 1.35)
THUMB_RANGE = (0.0, 1.8)
PALM_CENTER = np.array([5.13, -1.1, -0.02])


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def rotation_between(a, b):
    a, b = unit(a), unit(b)
    axis = np.cross(a, b)
    s = np.linalg.norm(axis)
    c = float(np.dot(a, b))
    if s < 1e-9:
        if c > 0:
            return np.array([0.0, 0.0, 0.0, 1.0])
        perp = unit(np.cross(a, [1, 0, 0] if abs(a[0]) < 0.9 else [0, 1, 0]))
        return np.append(perp, 0.0)
    return axis_angle_quat(axis / s * math.atan2(s, c))


def quat_to_rotvec(q):
    q = q if q[3] >= 0 else -q
    s = np.linalg.norm(q[:3])
    if s < 1e-9:
        return np.zeros(3)
    return q[:3] / s * 2 * math.atan2(s, q[3])


def mirror_hand_space(data):
    """Left-hand copy of a right-hand spec: hand space mirrors across z (the rig is mirrored)."""
    out = json.loads(json.dumps(data))
    flip = lambda v: [v[0], v[1], -v[2]]
    for axis in out.get('axes', []):
        axis['hand'] = flip(axis['hand'])
    out['anchor_hand'] = flip(out['anchor_hand'])
    for pin in out.get('pins', []):
        pin['hand_point'] = flip(pin['hand_point'])
    return out


class Spec:
    def __init__(self, data, hand='right'):
        self.hand = hand
        data = mirror_hand_space(data) if hand == 'left' else data
        self.data = data
        self.form_id = data['form_id']
        self.name = data.get('name', '')
        roles = data.get('fingers', {})
        self.role = [roles.get(f, 'contact') for f in FINGERS]
        self.relaxed_curl = data.get('relaxed_curl', 0.6)
        # Which segments must reach the contact target: 'distal' (default, the
        # fingertip pad) or 'any' (e.g. fingers hooked through a handle).
        seg = data.get('contact_segments', {})
        self.contact_segments = [seg.get(f, 'distal') for f in FINGERS]
        self.wrap = data.get('wrap', False)
        self.palm = data.get('palm', 'free')
        self.axes = data.get('axes', [])
        self.anchor = np.array(data['anchor'], float)
        self.anchor_hand = np.array(data['anchor_hand'], float)
        self.anchor_range = float(data.get('anchor_range', 2.5))
        self.threads = data.get('threads', [])
        self.touch = data.get('touch', [])
        self.keep_free = data.get('keep_free', [])
        self.opposition = data.get('thumb_opposition', False)
        # Object points pinned near hand-space points, e.g. a pen's back end in the thumb web.
        self.pins = data.get('pins', [])
        # Recorded-grasp categories (OakInk) whose finger-bend statistics this grip should follow.
        self.prior_categories = data.get('prior', [])
        # Thumb and fingers on opposite faces of a thin object (orientation-agnostic edge grips).
        self.split = data.get('split')
        # Support grips (object resting on an open hand) are rare in grasp data; they turn it down.
        self.prior_weight = float(data.get('prior_weight', 1.0))

    @staticmethod
    def load(path, hand='right'):
        return Spec(json.loads(path.read_text(encoding='utf-8')), hand)


class GraspModel:
    """Evaluates a parameter vector: [object rotvec(3), anchor position(3), thumb base rotvec(3),
    bend bias per finger thumb..pinky (5)]. Older 9-value vectors mean zero bias."""

    DIM = 14

    def __init__(self, triangles, spec, skin=None, mesh=None):
        self.mesh = mesh or Mesh(triangles)
        self.spec = spec
        self.skin = skin or HandSkin(spec.hand)
        self.rig = self.skin.rig
        owner = self.skin.owner
        self.finger_verts = [np.nonzero((owner >= 0) & (owner // 3 == f))[0] for f in range(5)]
        # Closure only needs each finger's closest skin point; a third of the vertices,
        # grouped per segment so the triangle prefilter stays tight, is enough.
        self.closure_groups = [[np.nonzero(owner == f * 3 + k)[0][::3] for k in range(3)] for f in range(5)]
        self.target_groups = [self.closure_groups[f][2:] if spec.contact_segments[f] == 'distal' else self.closure_groups[f]
                              for f in range(5)]
        self.segment_verts = [np.nonzero(owner == s)[0] for s in range(15)]
        self.palm_verts = np.nonzero(owner < 0)[0]
        self.base_rotation = self._initial_rotation()
        self._rest = np.ascontiguousarray(self.rig.rest)
        self._closed = np.ascontiguousarray(self.rig.closed)
        self._open = np.ascontiguousarray(self.rig.open)
        self._weights = np.ascontiguousarray(self.skin.weights)
        self._local = np.ascontiguousarray(self.skin.local)
        self._anchor_local = np.ascontiguousarray(self.skin.anchor_local)
        self._owner = np.ascontiguousarray(self.skin.owner.astype(np.int64))
        self._bias = np.zeros(5)
        self.prior = HandPrior(spec.prior_categories) if PRIOR_PATH.exists() else None

    # ------------------------------------------------------------------ setup
    def _initial_rotation(self):
        axes = self.spec.axes
        # A left spec carries the full target frame (handedness.py); start there, since symmetric
        # grip axes alone may start the search half a turn away from it.
        side = [a for a in axes if a.get('role') == 'left_side']
        axes = side or axes
        if not axes:
            return np.array([0.0, 0.0, 0.0, 1.0])
        q = rotation_between(axes[0]['object'], axes[0]['hand'])
        h0 = unit(axes[0]['hand'])
        for other in axes[1:]:
            # Twist about the first hand axis so the next usable object axis lands nearest its target;
            # an axis (nearly) parallel to the first one says nothing about the twist.
            o1 = quat_rotate(q, unit(other['object']))
            t1 = unit(other['hand'])
            o1p = o1 - h0 * np.dot(o1, h0)
            t1p = t1 - h0 * np.dot(t1, h0)
            if np.linalg.norm(o1p) < 0.3 or np.linalg.norm(t1p) < 0.3:
                continue
            o1p, t1p = unit(o1p), unit(t1p)
            angle = math.atan2(np.dot(np.cross(o1p, t1p), h0), np.dot(o1p, t1p))
            return quat_mul(axis_angle_quat(h0 * angle), q)
        return q

    def decode(self, x):
        q = quat_mul(axis_angle_quat(x[0:3]), self.base_rotation)
        position = self.spec.anchor_hand + x[3:6]
        thumb_base = axis_angle_quat(x[6:9])
        self._bias = np.asarray(x[9:14], float) if len(x) >= 14 else np.zeros(5)
        return q, position, thumb_base

    # ------------------------------------------------------------- hand pose
    def joints(self, curls, thumb_base):
        return fastrig.curl_joints(self._closed, self._open, np.asarray(curls, float), np.asarray(thumb_base, float),
                                   self._bias)

    def posed(self, curls, thumb_base, q, position):
        """Skin vertices and their in-hand anchors, in object space."""
        pos, _, mats = fastrig.forward(self._rest, self.joints(curls, thumb_base))
        return fastrig.skin(self._weights, self._local, self._anchor_local, self._owner, pos, mats,
                            quat_to_matrix(q), np.asarray(position, float), self.spec.anchor)

    def to_object(self, points, q, position):
        r = quat_to_matrix(q)
        return (points - position) @ r + self.spec.anchor

    def finger_min_sd(self, verts_obj, anchors_obj, fingers, groups=None):
        groups = groups or self.closure_groups
        out = {}
        for f in fingers:
            best = 9.0
            for idx in groups[f]:
                p = verts_obj[idx]
                near = np.linalg.norm(p - self.mesh.center, axis=1) < self.mesh.radius + 1.5
                if near.any():
                    sd, _, _ = self.work.signed_distance(p[near], anchors_obj[idx][near])
                    best = min(best, float(sd.min()))
            out[f] = best
        return out

    def close_fingers(self, q, position, thumb_base):
        """Bisect each contact finger to the most-open curl that reaches the contact target."""
        spec = self.spec
        contact = [f for f in range(5) if spec.role[f] == 'contact']
        lo = np.array([THUMB_RANGE[0] if f == 0 else CURL_RANGE[0] for f in range(5)])
        hi = np.array([THUMB_RANGE[1] if f == 0 else CURL_RANGE[1] for f in range(5)])
        curls = np.where(np.array(spec.role) == 'contact', hi, spec.relaxed_curl).astype(float)
        # Most-open first: already at target when open means the object sits in the finger.
        verts, anchors = self.posed(curls, thumb_base, q, position)
        closed, _ = self.posed(np.where(np.array(spec.role) == 'contact', lo, spec.relaxed_curl), thumb_base, q, position)
        both = np.concatenate([verts, closed])
        self.work = self.mesh.cull(both.min(0) - 1.5, both.max(0) + 1.5)
        m = self.finger_min_sd(verts, anchors, contact, self.target_groups)
        active = [f for f in contact if m[f] > CONTACT_TARGET]
        a = lo.copy()
        b = curls.copy()
        for _ in range(9):
            if not active:
                break
            mid = curls.copy()
            for f in active:
                mid[f] = (a[f] + b[f]) / 2
            verts, anchors = self.posed(mid, thumb_base, q, position)
            m = self.finger_min_sd(verts, anchors, active, self.target_groups)
            for f in active:
                if m[f] <= CONTACT_TARGET:
                    a[f] = mid[f]
                else:
                    b[f] = mid[f]
        for f in active:
            curls[f] = a[f] if a[f] > lo[f] else lo[f]
        # Relaxed fingers open until they stop entering the object.
        for f in range(5):
            if spec.role[f] != 'relaxed':
                continue
            for _ in range(8):
                verts, anchors = self.posed(curls, thumb_base, q, position)
                if self.finger_min_sd(verts, anchors, [f])[f] > -0.05 or curls[f] >= hi[f]:
                    break
                curls[f] = min(hi[f], curls[f] + 0.12)
        return curls

    # --------------------------------------------------------------- scoring
    def evaluate(self, x, detail=False):
        q, position, thumb_base = self.decode(x)
        curls = self.close_fingers(q, position, thumb_base)
        joints = self.joints(curls, thumb_base)
        verts, anchors = self.posed(curls, thumb_base, q, position)
        sd = np.full(len(verts), 9.0)
        normal = np.zeros_like(verts)
        near = np.linalg.norm(verts - self.mesh.center, axis=1) < self.mesh.radius + 1.5
        for group in self.segment_verts + [self.palm_verts]:
            g = group[near[group]]
            if len(g):
                s, _, nrm = self.work.signed_distance(verts[g], anchors[g])
                sd[g] = s
                normal[g] = nrm
        spec = self.spec
        terms = {}
        seg_min = np.array([sd[i].min() if len(i) else 9.0 for i in self.segment_verts])
        palm_min = float(sd[self.palm_verts].min())

        contact = [f for f in range(5) if spec.role[f] == 'contact']
        t = 0.0
        for f in contact:
            m = seg_min[f * 3 + 2] if spec.contact_segments[f] == 'distal' else seg_min[f * 3:f * 3 + 3].min()
            err = (m - CONTACT_TARGET) / 0.1
            t += err * err * (1.0 if -MAX_OVERLAP <= m <= 0.02 else 4.0)
        terms['contact'] = t

        t = 0.0
        if spec.wrap:
            for f in contact:
                if f == 0:
                    continue
                for s in (0, 1):
                    t += max(0.0, seg_min[f * 3 + s] - 0.35) ** 2
        terms['wrap'] = 3.0 * t

        deep = np.clip(-sd - MAX_OVERLAP, 0, None)
        terms['penetration'] = 40.0 * float((deep ** 2).sum()) + 10.0 * float(deep.max()) ** 2

        pos, _, mats = fastrig.forward(self._rest, joints)
        ends = np.array([pos[i + 1] if i % 3 < 2 else pos[i] + mats[i][:, 0] * 1.1 for i in range(15)])
        wrist = np.zeros((5, 3))
        p0 = self.to_object(np.concatenate([pos, wrist]), q, position)
        p1 = self.to_object(np.concatenate([ends, pos[0::3]]), q, position)
        terms['bone_crossing'] = 8.0 * float(self.work.segment_crossings(p0, p1).sum())

        if spec.palm == 'contact':
            terms['palm'] = ((palm_min - CONTACT_TARGET) / 0.15) ** 2
        elif spec.palm == 'clear':
            terms['palm'] = 5.0 * max(0.0, 0.3 - palm_min) ** 2
        else:
            terms['palm'] = 0.0

        r = quat_to_matrix(q)
        t = 0.0
        for axis in spec.axes:
            got = r @ unit(axis['object'])
            dot = float(np.dot(got, unit(axis['hand'])))
            if axis.get('symmetric', False):
                dot = abs(dot)
            angle = math.degrees(math.acos(max(-1.0, min(1.0, dot))))
            t += (max(0.0, angle - axis.get('tolerance_deg', 20)) / 10.0) ** 2
        terms['axes'] = t

        t = 0.0
        pos_obj = self.to_object(pos, q, position)
        ends_obj = self.to_object(ends, q, position)
        for thread in spec.threads:
            f = FINGERS.index(thread['finger'])
            target = np.array(thread['point'], float)
            dmin = min(_point_segment_distance(target, pos_obj[f * 3 + s], ends_obj[f * 3 + s]) for s in range(3))
            t += (max(0.0, dmin - thread.get('radius', 0.8)) / 0.5) ** 2
        terms['threads'] = t

        t = 0.0
        for touch in spec.touch:
            f = FINGERS.index(touch['finger'])
            idx = self.finger_verts[f]
            touching = idx[sd[idx] < 0.05]
            target = np.array(touch['point'], float)
            if len(touching) == 0:
                t += 4.0
                continue
            d = np.linalg.norm(verts[touching] - target, axis=1).min()
            t += (max(0.0, d - touch.get('radius', 1.0)) / 0.5) ** 2
            side = touch.get('side')
            if side:
                # Which face: the touching skin must lie above/below a plane through the object.
                along = verts[touching] @ unit(side['axis'])
                if 'above' in side:
                    t += (max(0.0, side['above'] - float(np.median(along))) / 0.2) ** 2
                if 'below' in side:
                    t += (max(0.0, float(np.median(along)) - side['below']) / 0.2) ** 2
        terms['touch'] = t

        if spec.split:
            axis_v = unit(spec.split['axis'])
            origin = np.array(spec.split['point'], float)
            sides = []
            for group in (spec.split['a'], spec.split['b']):
                idx = np.concatenate([self.finger_verts[FINGERS.index(f)] for f in group])
                touching = idx[sd[idx] < 0.05]
                sides.append(float(np.median((verts[touching] - origin) @ axis_v)) if len(touching) else None)
            if None in sides:
                terms['touch'] += 4.0
            else:
                terms['touch'] += (max(0.0, sides[0] * sides[1] + 0.05) / 0.2) ** 2

        t = 0.0
        if spec.pins:
            r = quat_to_matrix(q)
            for pin in spec.pins:
                hand_point = r @ (np.array(pin['object_point'], float) - spec.anchor) + position
                d = np.linalg.norm(hand_point - np.array(pin['hand_point'], float))
                t += (max(0.0, d - pin.get('radius', 1.0)) / 0.5) ** 2
        terms['pins'] = t

        t = 0.0
        for zone in spec.keep_free:
            d = np.linalg.norm(verts - np.array(zone['point'], float), axis=1)
            t += float((np.clip(zone['radius'] - d, 0, None) ** 2).sum())
        terms['keep_free'] = 2.0 * t

        t = 0.0
        if spec.opposition:
            thumb = self.finger_verts[0]
            others = np.concatenate([self.finger_verts[f] for f in (1, 2, 3, 4) if spec.role[f] == 'contact'] + [self.palm_verts])
            ti = thumb[sd[thumb] < 0.05]
            oi = others[sd[others] < 0.05]
            if len(ti) == 0 or len(oi) == 0:
                t = 4.0
            else:
                nt = unit(normal[ti].mean(0))
                no = unit(normal[oi].mean(0))
                t = (max(0.0, float(np.dot(nt, no)) + 0.2) / 0.3) ** 2
        terms['opposition'] = t

        c = curls[1:]
        roles = spec.role[1:]
        t = 0.0
        for i in range(3):
            if roles[i] == 'contact' and roles[i + 1] == 'contact':
                t += ((c[i] - c[i + 1]) / 0.25) ** 2
        t += max(0.0, np.linalg.norm(x[6:9]) - 0.7) ** 2 * 10
        # Human finger coordination from recorded grasps; the bias itself is only bounded.
        t += float(((np.clip(np.abs(self._bias) - 0.6, 0, None) / 0.1) ** 2).sum())
        if self.prior is not None:
            active = [spec.role[f] != 'relaxed' for f in range(1, 5)]
            terms['prior'] = spec.prior_weight * self.prior.energy(frik_bends(pos, mats), active)
        else:
            t += 0.3 * float(((self._bias / 0.35) ** 2).sum())
        if spec.wrap:
            t += sum((max(0.0, c[i] - 1.0) / 0.1) ** 2 for i in range(4) if roles[i] == 'contact')
        else:
            # Contact fingers may hyper-extend a little onto broad surfaces, not lie flat past open.
            t += sum((max(0.0, c[i] - 1.05) / 0.15) ** 2 for i in range(4) if roles[i] == 'contact')
            if spec.opposition and spec.role[0] == 'contact':
                # A wrapping thumb curls around the object instead of lying straight along it.
                t += (max(0.0, curls[0] - 0.85) / 0.1) ** 2
        t += (max(0.0, np.linalg.norm(x[3:6]) - spec.anchor_range) / 0.5) ** 2
        terms['natural'] = t

        total = float(sum(terms.values()))
        if not detail:
            return total
        return total, {
            'terms': {k: round(v, 3) for k, v in terms.items()},
            'curls': curls.round(3).tolist(),
            'segment_min_sd': seg_min.round(3).tolist(),
            'palm_min_sd': round(palm_min, 3),
            'rotation': q.tolist(),
            'position': position.tolist(),
            'joints': joints.tolist(),
            'bias': self._bias.round(3).tolist(),
        }


def _point_segment_distance(p, a, b):
    ab = b - a
    t = np.clip(np.dot(p - a, ab) / max(np.dot(ab, ab), 1e-12), 0, 1)
    return float(np.linalg.norm(p - (a + ab * t)))
