"""Offline checks that need neither the editor nor game assets: python -m unittest"""
import unittest

import numpy as np

from autopose import cmaes, handedness, template
from autopose.geometry import Mesh
from autopose.rig import axis_angle_quat, matrix_to_quat, quat_mul, quat_rotate, quat_to_matrix, slerp_extended


def cube(size=2.0):
    s = size / 2
    v = np.array([[x, y, z] for x in (-s, s) for y in (-s, s) for z in (-s, s)])
    faces = [(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1),
             (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)]
    return v[np.array(faces)]


class GeometryTest(unittest.TestCase):
    def test_signed_distance_cube(self):
        mesh = Mesh(cube())
        p = np.array([[0, 0, 0], [0, 0, 1.5], [3, 0, 0]], float)
        sd, _, _ = mesh.signed_distance(p)
        np.testing.assert_allclose(sd, [-1.0, 0.5, 2.0], atol=1e-6)

    def test_shallow_penetration_needs_anchor_crossing(self):
        mesh = Mesh(cube())
        p = np.array([[0.9, 0.1, 0.2], [1.1, 0.1, 0.2]], float)
        anchors = np.array([[1.6, 0.1, 0.2], [1.6, 0.1, 0.2]], float)
        sd, _, _ = mesh.signed_distance(p, anchors)
        np.testing.assert_allclose(sd, [-0.1, 0.1], atol=1e-6)

    def test_open_shell_wall_penetration(self):
        # Four walls of a box without lid or floor: a single-sided open container.
        tris = cube()[4:12]
        mesh = Mesh(tris)
        sd, _, _ = mesh.signed_distance(np.array([[0.1, 0.9, 0.2]]), np.array([[0.1, 1.5, 0.2]]))
        self.assertLess(sd[0], 0)

    def test_culled_mesh_matches_full(self):
        mesh = Mesh(cube())
        p = np.array([[0, 0, 0.2], [0.95, 0.1, 0.1]], float)
        full, _, _ = mesh.signed_distance(p)
        part, _, _ = mesh.cull(np.array([0.5, -2, -2]), np.array([2, 2, 2])).signed_distance(p)
        full, _, _ = mesh.signed_distance(p)
        np.testing.assert_allclose(full, part, atol=1e-6)

    def test_segment_crossings(self):
        mesh = Mesh(cube())
        n = mesh.segment_crossings(np.array([[-3, 0.1, 0.2], [2, 0, 0]], float), np.array([[3, 0.1, 0.2], [3, 0, 0]], float))
        self.assertEqual(n.tolist(), [2, 0])


class RotationTest(unittest.TestCase):
    def test_quaternion_round_trip(self):
        q = axis_angle_quat(np.array([0.3, -0.7, 0.2]))
        np.testing.assert_allclose(np.abs(matrix_to_quat(quat_to_matrix(q))), np.abs(q), atol=1e-9)
        v = np.array([1.0, 2.0, 3.0])
        np.testing.assert_allclose(quat_rotate(q, v), quat_to_matrix(q) @ v, atol=1e-9)
        np.testing.assert_allclose(quat_mul(q, np.array([0, 0, 0, 1.0])), q, atol=1e-12)

    def test_slerp_extended_endpoints(self):
        a = axis_angle_quat(np.array([0, 0, 0.0]))
        b = axis_angle_quat(np.array([0, 0, 1.0]))
        np.testing.assert_allclose(slerp_extended(a, b, 0), a, atol=1e-9)
        np.testing.assert_allclose(slerp_extended(a, b, 1), b, atol=1e-9)
        np.testing.assert_allclose(slerp_extended(a, b, 2), axis_angle_quat(np.array([0, 0, 2.0])), atol=1e-9)


class CmaesTest(unittest.TestCase):
    def test_minimizes_shifted_quadratic(self):
        target = np.array([1.0, -2.0, 0.5])
        x, fx = cmaes.minimize(lambda x: float(((x - target) ** 2).sum()), np.zeros(3), 1.0, iterations=200,
                               rng=np.random.default_rng(1))
        np.testing.assert_allclose(x, target, atol=1e-3)


class TemplateTest(unittest.TestCase):
    @staticmethod
    def tapered_bar():
        tris = cube(2.0) * np.array([5.0, 2.0, 1.5])
        thin = tris[..., 0] > 0
        tris[..., 1] = np.where(thin, tris[..., 1] * 0.5, tris[..., 1])
        tris[..., 2] = np.where(thin, tris[..., 2] * 0.5, tris[..., 2])
        return tris

    def test_transfer_follows_heading_and_scale(self):
        a = self.tapered_bar()
        yaw = np.radians(30.0)
        rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        offset = np.array([3.0, -2.0, 1.0])
        b = (a * 1.5) @ rz.T + offset
        rotation = quat_to_matrix(axis_angle_quat(np.array([0.3, -0.2, 0.5])))
        anchor = np.array([4.0, 0.5, 0.2])
        result = {'form_id': 'A', 'name': 'bar', 'energy': 0.0, 'rotation': matrix_to_quat(rotation).tolist(),
                  'position': [6.0, -2.0, -0.5], 'x': [0.0] * 14, 'spec': {'form_id': 'A', 'anchor': anchor.tolist()}}
        record = template._record(result, template.signature(a, 'bar'))
        sig_b = template.signature(b, 'bar')
        self.assertEqual(sig_b['ambiguity'], 'none')
        got_rotation, got_anchor, _, _ = template.variants(record, sig_b)[0]
        np.testing.assert_allclose(got_anchor, rz @ (anchor * 1.5) + offset, atol=1e-6)
        np.testing.assert_allclose(got_rotation, rotation @ rz.T, atol=1e-6)


class HandednessTest(unittest.TestCase):
    RIGHT = {'rotation': [0.0, 0.0, 0.0, 1.0]}                   # object +Y faced the right palm

    def spec(self, grip, anchor, axis_object):
        return {'form_id': 'X', 'grip': grip, 'anchor': anchor, 'anchor_hand': [0, 0, 0],
                'axes': [{'object': axis_object, 'hand': [0.34, 0, -0.94], 'symmetric': True}]}

    def test_body_grip_keeps_anchor_and_faces_the_far_side(self):
        tri = cube() * [1, 1.5, 4]              # a square section has diagonal symmetry axes
        left = handedness.left_spec(self.spec('power_wrap', [0, 0, 0.5], [0, 0, 1]), tri, self.RIGHT)
        np.testing.assert_allclose(left['anchor'], [0, 0, 0.5], atol=0.1)
        # 12-triangle boxes give slightly tilted principal axes, so only the facing is checked.
        self.assertLess(left['axes'][-2]['object'][1], -0.9)                               # palm on the far side
        self.assertGreater(left['axes'][-1]['object'][0], 0.9)                             # mirrored, then turned

    def test_flat_grip_moves_to_the_opposite_edge(self):
        tri = cube() * [6, 4, 0.2]
        left = handedness.left_spec(self.spec('edge_pinch', [2.5, 0, 0], [0, 0, 1]), tri, self.RIGHT)
        np.testing.assert_allclose(left['anchor'], [-2.5, 0, 0], atol=0.05)   # centroid PCA of 12 triangles tilts slightly

    def test_single_handle_keeps_the_mirror(self):
        data = self.spec('handle_bar', [1, 0, 0], [0, 0, 1])
        self.assertIs(handedness.left_spec(data, cube(), None), data)

    def test_left_needs_the_right_search(self):
        with self.assertRaises(ValueError):
            handedness.left_spec(self.spec('power_wrap', [0, 0, 0], [0, 0, 1]), cube(), None)


if __name__ == '__main__':
    unittest.main()
