"""Compiled (numba) finger FK, scalar joints and linear-blend skinning.

Mirrors rig.py / skin.py exactly; those stay the readable reference and are
used for fitting. Quaternions are xyzw.
"""
import numpy as np
from numba import njit


@njit(cache=True, inline='always')
def _qmul(a0, a1, a2, a3, b0, b1, b2, b3):
    return (a3 * b0 + a0 * b3 + a1 * b2 - a2 * b1,
            a3 * b1 - a0 * b2 + a1 * b3 + a2 * b0,
            a3 * b2 + a0 * b1 - a1 * b0 + a2 * b3,
            a3 * b3 - a0 * b0 - a1 * b1 - a2 * b2)


@njit(cache=True)
def slerp_joints(closed, opened, values):
    """Offset Maker slerpExtended per joint: 0 closed, 1 open, up to 2."""
    out = np.empty((15, 4))
    for i in range(15):
        a = closed[i]
        b = opened[i].copy()
        t = values[i]
        dot = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]
        if dot < 0.0:
            b = -b
            dot = -dot
        if dot > 1.0:
            dot = 1.0
        if dot > 0.9995:
            q = a * (1.0 - t) + b * t
        else:
            ang = np.arccos(dot)
            s = np.sin(ang)
            q = a * (np.sin((1.0 - t) * ang) / s) + b * (np.sin(t * ang) / s)
        out[i] = q / np.sqrt((q * q).sum())
    return out


@njit(cache=True)
def curl_joints(closed, opened, curls, thumb_base, bias):
    """Per-finger curl plus a bend bias: proximal = curl - bias, distal = curl + bias
    (bias > 0 bends at the knuckle and keeps the tip straighter)."""
    values = np.empty(15)
    for f in range(5):
        top = 2.0 if f == 0 else 1.6
        for k in range(3):
            v = curls[f] + bias[f] * (k - 1)
            values[f * 3 + k] = min(max(v, 0.0), top)
    j = slerp_joints(closed, opened, values)
    q = _qmul(j[0, 0], j[0, 1], j[0, 2], j[0, 3], thumb_base[0], thumb_base[1], thumb_base[2], thumb_base[3])
    j[0, 0], j[0, 1], j[0, 2], j[0, 3] = q
    return j


@njit(cache=True)
def forward(rest, joints):
    """Joint positions (15, 3) and rotation matrices (15, 3, 3) in hand space."""
    pos = np.empty((15, 3))
    rot = np.empty((15, 4))
    mats = np.empty((15, 3, 3))
    for i in range(15):
        if i % 3 == 0:
            pos[i] = rest[i]
            rot[i] = joints[i]
        else:
            p = rot[i - 1]
            v = rest[i]
            # rotate v by p
            tx = 2.0 * (p[1] * v[2] - p[2] * v[1])
            ty = 2.0 * (p[2] * v[0] - p[0] * v[2])
            tz = 2.0 * (p[0] * v[1] - p[1] * v[0])
            pos[i, 0] = pos[i - 1, 0] + v[0] + p[3] * tx + (p[1] * tz - p[2] * ty)
            pos[i, 1] = pos[i - 1, 1] + v[1] + p[3] * ty + (p[2] * tx - p[0] * tz)
            pos[i, 2] = pos[i - 1, 2] + v[2] + p[3] * tz + (p[0] * ty - p[1] * tx)
            q = _qmul(p[0], p[1], p[2], p[3], joints[i, 0], joints[i, 1], joints[i, 2], joints[i, 3])
            rot[i, 0], rot[i, 1], rot[i, 2], rot[i, 3] = q
        x, y, z, w = rot[i, 0], rot[i, 1], rot[i, 2], rot[i, 3]
        mats[i, 0, 0] = 1 - 2 * (y * y + z * z)
        mats[i, 0, 1] = 2 * (x * y - z * w)
        mats[i, 0, 2] = 2 * (x * z + y * w)
        mats[i, 1, 0] = 2 * (x * y + z * w)
        mats[i, 1, 1] = 1 - 2 * (x * x + z * z)
        mats[i, 1, 2] = 2 * (y * z - x * w)
        mats[i, 2, 0] = 2 * (x * z - y * w)
        mats[i, 2, 1] = 2 * (y * z + x * w)
        mats[i, 2, 2] = 1 - 2 * (x * x + y * y)
    return pos, rot, mats


@njit(cache=True)
def skin(weights, local, anchor_local, owner, pos, mats, obj_rot, obj_pos, anchor):
    """Posed skin vertices and their inside-the-hand anchors, mapped to object space:
    object = R^T (hand - position) + anchor."""
    n = weights.shape[0]
    verts = np.empty((n, 3))
    anchors = np.empty((n, 3))
    for v in range(n):
        x = weights[v, 0] * local[v, 0, 0]
        y = weights[v, 0] * local[v, 0, 1]
        z = weights[v, 0] * local[v, 0, 2]
        for b in range(1, 16):
            w = weights[v, b]
            if w == 0.0:
                continue
            m = mats[b - 1]
            l0, l1, l2 = local[v, b, 0], local[v, b, 1], local[v, b, 2]
            x += w * (m[0, 0] * l0 + m[0, 1] * l1 + m[0, 2] * l2 + pos[b - 1, 0])
            y += w * (m[1, 0] * l0 + m[1, 1] * l1 + m[1, 2] * l2 + pos[b - 1, 1])
            z += w * (m[2, 0] * l0 + m[2, 1] * l1 + m[2, 2] * l2 + pos[b - 1, 2])
        s = owner[v]
        if s >= 0:
            m = mats[s]
            l0, l1, l2 = anchor_local[v, 0], anchor_local[v, 1], anchor_local[v, 2]
            ax = m[0, 0] * l0 + m[0, 1] * l1 + m[0, 2] * l2 + pos[s, 0]
            ay = m[1, 0] * l0 + m[1, 1] * l1 + m[1, 2] * l2 + pos[s, 1]
            az = m[2, 0] * l0 + m[2, 1] * l1 + m[2, 2] * l2 + pos[s, 2]
        else:
            ax, ay, az = anchor_local[v, 0], anchor_local[v, 1], anchor_local[v, 2]
        for out, px, py, pz in ((verts, x, y, z), (anchors, ax, ay, az)):
            dx, dy, dz = px - obj_pos[0], py - obj_pos[1], pz - obj_pos[2]
            out[v, 0] = obj_rot[0, 0] * dx + obj_rot[1, 0] * dy + obj_rot[2, 0] * dz + anchor[0]
            out[v, 1] = obj_rot[0, 1] * dx + obj_rot[1, 1] * dy + obj_rot[2, 1] * dz + anchor[1]
            out[v, 2] = obj_rot[0, 2] * dx + obj_rot[1, 2] * dy + obj_rot[2, 2] * dz + anchor[2]
    return verts, anchors
