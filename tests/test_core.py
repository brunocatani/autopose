"""Offline checks that need neither the editor nor game assets: python -m unittest"""
import unittest

import numpy as np

from autopose import cmaes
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


if __name__ == '__main__':
    unittest.main()
