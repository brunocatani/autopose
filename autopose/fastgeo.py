"""Compiled (numba) point/segment vs triangle kernels used by geometry.Mesh."""
import numpy as np
from numba import njit, prange


@njit(cache=True, inline='always')
def _closest_on_triangle(px, py, pz, ax, ay, az, bx, by, bz, cx, cy, cz):
    abx, aby, abz = bx - ax, by - ay, bz - az
    acx, acy, acz = cx - ax, cy - ay, cz - az
    apx, apy, apz = px - ax, py - ay, pz - az
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0.0 and d2 <= 0.0:
        return ax, ay, az
    bpx, bpy, bpz = px - bx, py - by, pz - bz
    d3 = abx * bpx + aby * bpy + abz * bpz
    d4 = acx * bpx + acy * bpy + acz * bpz
    if d3 >= 0.0 and d4 <= d3:
        return bx, by, bz
    vc = d1 * d4 - d3 * d2
    if vc <= 0.0 and d1 >= 0.0 and d3 <= 0.0:
        v = d1 / (d1 - d3)
        return ax + v * abx, ay + v * aby, az + v * abz
    cpx, cpy, cpz = px - cx, py - cy, pz - cz
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0.0 and d5 <= d6:
        return cx, cy, cz
    vb = d5 * d2 - d1 * d6
    if vb <= 0.0 and d2 >= 0.0 and d6 <= 0.0:
        w = d2 / (d2 - d6)
        return ax + w * acx, ay + w * acy, az + w * acz
    va = d3 * d6 - d5 * d4
    if va <= 0.0 and (d4 - d3) >= 0.0 and (d5 - d6) >= 0.0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return bx + w * (cx - bx), by + w * (cy - by), bz + w * (cz - bz)
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return ax + abx * v + acx * w, ay + aby * v + acy * w, az + abz * v + acz * w


@njit(cache=True, parallel=False)
def closest(points, a, b, c, centroid, radius):
    """Closest point on the mesh for each point; skips triangles by bounding sphere."""
    n = points.shape[0]
    m = a.shape[0]
    dist = np.empty(n)
    qout = np.empty((n, 3))
    index = np.empty(n, np.int64)
    for i in range(n):
        px, py, pz = points[i, 0], points[i, 1], points[i, 2]
        best = 1e30
        bi = 0
        bqx = bqy = bqz = 0.0
        for t in range(m):
            dx = px - centroid[t, 0]
            dy = py - centroid[t, 1]
            dz = pz - centroid[t, 2]
            lower = np.sqrt(dx * dx + dy * dy + dz * dz) - radius[t]
            if lower > 0.0 and lower * lower >= best:
                continue
            qx, qy, qz = _closest_on_triangle(px, py, pz, a[t, 0], a[t, 1], a[t, 2], b[t, 0], b[t, 1], b[t, 2],
                                              c[t, 0], c[t, 1], c[t, 2])
            d2 = (px - qx) ** 2 + (py - qy) ** 2 + (pz - qz) ** 2
            if d2 < best:
                best = d2
                bi = t
                bqx, bqy, bqz = qx, qy, qz
        dist[i] = np.sqrt(best)
        qout[i, 0], qout[i, 1], qout[i, 2] = bqx, bqy, bqz
        index[i] = bi
    return dist, qout, index


@njit(cache=True)
def segment_crossings(p0, p1, a, b, c, tlo, thi):
    """Number of triangle crossings of each segment p0[i] -> p1[i]."""
    n = p0.shape[0]
    m = a.shape[0]
    out = np.zeros(n, np.int64)
    for i in range(n):
        sx, sy, sz = p0[i, 0], p0[i, 1], p0[i, 2]
        ex, ey, ez = p1[i, 0], p1[i, 1], p1[i, 2]
        lox, hix = min(sx, ex), max(sx, ex)
        loy, hiy = min(sy, ey), max(sy, ey)
        loz, hiz = min(sz, ez), max(sz, ez)
        dx, dy, dz = ex - sx, ey - sy, ez - sz
        count = 0
        for t in range(m):
            if thi[t, 0] < lox or tlo[t, 0] > hix or thi[t, 1] < loy or tlo[t, 1] > hiy or thi[t, 2] < loz or tlo[t, 2] > hiz:
                continue
            e1x, e1y, e1z = b[t, 0] - a[t, 0], b[t, 1] - a[t, 1], b[t, 2] - a[t, 2]
            e2x, e2y, e2z = c[t, 0] - a[t, 0], c[t, 1] - a[t, 1], c[t, 2] - a[t, 2]
            hx = dy * e2z - dz * e2y
            hy = dz * e2x - dx * e2z
            hz = dx * e2y - dy * e2x
            det = e1x * hx + e1y * hy + e1z * hz
            if abs(det) < 1e-9:
                continue
            inv = 1.0 / det
            s0x, s0y, s0z = sx - a[t, 0], sy - a[t, 1], sz - a[t, 2]
            u = (s0x * hx + s0y * hy + s0z * hz) * inv
            if u < 0.0 or u > 1.0:
                continue
            qx = s0y * e1z - s0z * e1y
            qy = s0z * e1x - s0x * e1z
            qz = s0x * e1y - s0y * e1x
            v = (dx * qx + dy * qy + dz * qz) * inv
            if v < 0.0 or u + v > 1.0:
                continue
            tt = (e2x * qx + e2y * qy + e2z * qz) * inv
            if 0.0 < tt < 1.0:
                count += 1
        out[i] = count
    return out
