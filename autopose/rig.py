"""Finger rig forward kinematics, mirroring Offset Maker's Pose.cpp.

Joint order is thumb..pinky, proximal..distal (index = finger * 3 + segment).
A base joint's rotation is relative to the hand root; child joints chain onto
their parent. Scalars follow ROCK/hFRIK flex units: 0 closed, 1 authored open,
up to 2 over-open (slerp extrapolation).
"""
import json

import numpy as np

from .config import RIG_PATH

HANDS = ('right', 'left')


def quat_mul(a, b):
    """Hamilton product of xyzw quaternions (broadcasts over leading axes)."""
    ax, ay, az, aw = np.moveaxis(a, -1, 0)
    bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz,
    ], -1)


def quat_rotate(q, v):
    """Rotate vectors v by xyzw quaternions q."""
    u = q[..., :3]
    w = q[..., 3:4]
    t = 2.0 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def quat_to_matrix(q):
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def matrix_to_quat(m):
    m = np.asarray(m, float)
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.array(q)
    return q / np.linalg.norm(q)


def axis_angle_quat(rotvec):
    rotvec = np.asarray(rotvec, float)
    angle = np.linalg.norm(rotvec, axis=-1, keepdims=True)
    safe = np.where(angle < 1e-9, 1.0, angle)
    axis = rotvec / safe
    half = angle / 2
    return np.concatenate([axis * np.sin(half), np.cos(half)], -1)


def slerp_extended(a, b, t):
    """Offset Maker slerpExtended: t=0 -> a (closed), t=1 -> b (open), t in [0, 2]."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    dot = float(np.dot(a, b))
    if dot < 0:
        b, dot = -b, -dot
    dot = min(max(dot, -1.0), 1.0)
    if dot > 0.9995:
        q = a * (1 - t) + b * t
        return q / np.linalg.norm(q)
    angle = np.arccos(dot)
    q = a * (np.sin((1 - t) * angle) / np.sin(angle)) + b * (np.sin(t * angle) / np.sin(angle))
    return q / np.linalg.norm(q)


def _ni_rows_to_quat(rows):
    # Pose.cpp fromNiRows(stride 4): m(c, r) = rows[r * 4 + c], i.e. the transpose.
    r = np.array(rows, float).reshape(3, 4)[:, :3]
    return matrix_to_quat(r.T)


class Rig:
    def __init__(self, hand='right', path=RIG_PATH):
        root = json.loads(path.read_text(encoding='utf-8'))
        self.source_hash = root['sourceHash']
        prefix = 'RArm_Finger' if hand == 'right' else 'LArm_Finger'
        bones = {b['name']: b for b in root['bones']}
        self.rest = np.zeros((15, 3))
        self.closed = np.zeros((15, 4))
        self.open = np.zeros((15, 4))
        for i in range(15):
            b = bones[f'{prefix}{i // 3 + 1}{i % 3 + 1}']
            self.rest[i] = b['translate']
            self.closed[i] = _ni_rows_to_quat(b['closed'])
            self.open[i] = _ni_rows_to_quat(b['open'])

    def scalar_joint(self, index, value):
        return slerp_extended(self.closed[index], self.open[index], float(value))

    def joints_from_scalars(self, values):
        return np.array([self.scalar_joint(i, v) for i, v in enumerate(values)])

    def forward(self, joints):
        """World (hand-space) position and rotation of each of the 15 joints."""
        pos = np.zeros((15, 3))
        rot = np.zeros((15, 4))
        for i in range(15):
            if i % 3 == 0:
                pos[i] = self.rest[i]
                rot[i] = joints[i]
            else:
                pos[i] = pos[i - 1] + quat_rotate(rot[i - 1], self.rest[i])
                rot[i] = quat_mul(rot[i - 1], joints[i])
        return pos, rot
