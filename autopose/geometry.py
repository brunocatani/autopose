"""Point/segment queries against an object triangle mesh (numpy, no external deps)."""
import numpy as np


class Mesh:
    def __init__(self, triangles):
        self.tri = np.asarray(triangles, float)
        self.a, self.b, self.c = self.tri[:, 0], self.tri[:, 1], self.tri[:, 2]
        n = np.cross(self.b - self.a, self.c - self.a)
        area = np.linalg.norm(n, axis=1, keepdims=True)
        self.normal = n / np.where(area < 1e-12, 1.0, area)
        self.lo = self.tri.reshape(-1, 3).min(0)
        self.hi = self.tri.reshape(-1, 3).max(0)
        self.center = (self.lo + self.hi) / 2
        pts = self.tri.reshape(-1, 3)
        self.radius = np.linalg.norm(pts - self.center, axis=1).max()
        self._build_solid()

    # ------------------------------------------------------------ solid model
    def _build_solid(self):
        """Voxel exterior flood fill: game meshes have no reliable face orientation
        and are often open (cans, cups), so 'inside' means unreachable from outside.
        Face normals are then re-oriented toward the exterior; faces with exterior
        on both sides are thin sheets and never report penetration."""
        extent = (self.hi - self.lo).max()
        h = max(0.15, extent / 110.0)
        self.voxel = h
        self.grid_lo = self.lo - 2 * h
        shape = np.ceil((self.hi - self.lo) / h).astype(int) + 5
        surface = np.zeros(shape, bool)
        for tri in self.tri:
            edge = max(np.linalg.norm(tri[1] - tri[0]), np.linalg.norm(tri[2] - tri[0]), np.linalg.norm(tri[2] - tri[1]))
            k = int(np.ceil(edge / (h * 0.5))) + 1
            u, v = np.meshgrid(np.linspace(0, 1, k), np.linspace(0, 1, k))
            m = (u + v) <= 1
            p = tri[0] + np.outer(u[m], tri[1] - tri[0]) + np.outer(v[m], tri[2] - tri[0])
            idx = np.floor((p - self.grid_lo) / h).astype(int)
            surface[idx[:, 0], idx[:, 1], idx[:, 2]] = True
        wall = _dilate(surface)
        exterior = np.zeros(shape, bool)
        exterior[0, :, :] = exterior[-1, :, :] = exterior[:, 0, :] = exterior[:, -1, :] = True
        exterior[:, :, 0] = exterior[:, :, -1] = True
        exterior &= ~wall
        while True:
            grown = _dilate(exterior) & ~wall
            if grown.sum() == exterior.sum():
                break
            exterior = grown
        self.exterior = exterior
        centroid = self.tri.mean(1)
        out_plus = self._exterior_at(centroid + self.normal * 2.5 * h)
        out_minus = self._exterior_at(centroid - self.normal * 2.5 * h)
        flip = out_minus & ~out_plus
        self.normal = np.where(flip[:, None], -self.normal, self.normal)
        self.sheet = out_plus & out_minus

    def _exterior_at(self, p):
        idx = np.floor((p - self.grid_lo) / self.voxel).astype(int)
        idx = np.clip(idx, 0, np.array(self.exterior.shape) - 1)
        return self.exterior[idx[:, 0], idx[:, 1], idx[:, 2]]

    def cull(self, lo, hi):
        """Sub-mesh of triangles whose bounds overlap the box [lo, hi]."""
        tlo = self.tri.min(1)
        thi = self.tri.max(1)
        keep = np.all((thi >= lo) & (tlo <= hi), axis=1)
        if keep.all():
            return self
        sub = Mesh.__new__(Mesh)
        sub.tri = self.tri[keep]
        sub.a, sub.b, sub.c = self.a[keep], self.b[keep], self.c[keep]
        sub.normal = self.normal[keep]
        sub.sheet = self.sheet[keep]
        sub.voxel, sub.grid_lo, sub.exterior = self.voxel, self.grid_lo, self.exterior
        sub.lo, sub.hi, sub.center, sub.radius = self.lo, self.hi, self.center, self.radius
        sub.parent = self
        return sub

    def _bounds(self):
        if not hasattr(self, '_centroid'):
            self._centroid = self.tri.mean(1)
            self._tri_radius = np.linalg.norm(self.tri - self._centroid[:, None], axis=-1).max(1)
        return self._centroid, self._tri_radius

    def closest(self, p):
        """Unsigned distance, closest point and triangle index for points p (N, 3)."""
        best_d = np.full(len(p), np.inf)
        best_q = np.zeros_like(p)
        best_i = np.zeros(len(p), int)
        if len(self.a) == 0 or len(p) == 0:
            return best_d, best_q, best_i
        # Bounding-sphere prefilter: a triangle can only win for a point if its
        # lower bound beats that point's best upper bound.
        centroid, radius = self._bounds()
        dc = np.linalg.norm(p[:, None] - centroid[None], axis=-1)
        upper = (dc + radius[None]).min(1)
        candidates = np.nonzero(((dc - radius[None]) <= upper[:, None]).any(0))[0]
        a_all, b_all, c_all = self.a[candidates], self.b[candidates], self.c[candidates]
        step = max(1, 200000 // len(p))
        for s in range(0, len(candidates), step):
            a, b, c = a_all[None, s:s + step], b_all[None, s:s + step], c_all[None, s:s + step]
            q = _closest_point_on_triangles(p[:, None], a, b, c)
            d = np.linalg.norm(p[:, None] - q, axis=-1)
            j = d.argmin(1)
            dm = d[np.arange(len(p)), j]
            m = dm < best_d
            best_d[m] = dm[m]
            best_q[m] = q[np.arange(len(p)), j][m]
            best_i[m] = candidates[s + j[m]]
        return best_d, best_q, best_i

    def winding(self, p):
        w = np.zeros(len(p))
        step = max(1, 200000 // max(len(p), 1))
        for s in range(0, len(self.a), step):
            a = self.a[None, s:s + step] - p[:, None]
            b = self.b[None, s:s + step] - p[:, None]
            c = self.c[None, s:s + step] - p[:, None]
            la, lb, lc = (np.linalg.norm(x, axis=-1) for x in (a, b, c))
            det = (a * np.cross(b, c)).sum(-1)
            den = la * lb * lc + (a * b).sum(-1) * lc + (b * c).sum(-1) * la + (c * a).sum(-1) * lb
            w += 2 * np.arctan2(det, den).sum(1)
        return w / (4 * np.pi)

    def signed_distance(self, p, anchors=None, margin=1.5):
        """Signed distance (negative = penetrating), closest point, outward normal.

        Game meshes are often open, single-sided sheets with arbitrary face
        winding, so penetration is decided two ways: a point is inside when the
        segment from its anchor (a point inside the hand, e.g. on the finger
        bone) to the point crosses the surface, or when it lies deep inside the
        voxel solid. A culled mesh is exact only within its margin, so farther
        points are re-queried on the full mesh.
        """
        full = getattr(self, 'parent', self)
        d, q, i = self.closest(p)
        n = self.normal[i] if len(self.a) else np.zeros_like(p)
        if full is not self:
            redo = d > margin
            if redo.any():
                d2, q2, i2 = full.closest(p[redo])
                d[redo], q[redo], n[redo] = d2, q2, full.normal[i2]
        inside = (d > 2.5 * self.voxel) & ~self._exterior_at(p)
        if anchors is not None and len(self.a):
            inside |= self.segment_crossings(anchors, p) > 0
        return np.where(inside, -d, d), q, n

    def segment_crossings(self, p0, p1):
        """Number of triangle crossings of each segment p0->p1 (M, 3)."""
        e1 = self.b - self.a
        e2 = self.c - self.a
        d = p1 - p0
        h = np.cross(d[:, None], e2[None])
        det = (e1[None] * h).sum(-1)
        ok = np.abs(det) > 1e-9
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = p0[:, None] - self.a[None]
        u = (s * h).sum(-1) * inv
        qv = np.cross(s, e1[None])
        v = (d[:, None] * qv).sum(-1) * inv
        t = (e2[None] * qv).sum(-1) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0) & (t < 1)
        return hit.sum(1)


def _closest_point_on_triangles(p, a, b, c):
    ab, ac, ap = b - a, c - a, p - a
    d1 = (ab * ap).sum(-1)
    d2 = (ac * ap).sum(-1)
    bp = p - b
    d3 = (ab * bp).sum(-1)
    d4 = (ac * bp).sum(-1)
    cp = p - c
    d5 = (ab * cp).sum(-1)
    d6 = (ac * cp).sum(-1)
    va = d3 * d6 - d5 * d4
    vb = d5 * d2 - d1 * d6
    vc = d1 * d4 - d3 * d2
    den = va + vb + vc
    den = np.where(np.abs(den) < 1e-12, 1e-12, den)
    v = vb / den
    w = vc / den
    face = a + ab * v[..., None] + ac * w[..., None]
    inside = (va >= 0) & (vb >= 0) & (vc >= 0)

    def seg(s, e):
        se = e - s
        t = np.clip(((p - s) * se).sum(-1) / np.maximum((se * se).sum(-1), 1e-12), 0, 1)
        return s + se * t[..., None]

    best = seg(a, b)
    best_d = ((p - best) ** 2).sum(-1)
    for q in (seg(b, c), seg(c, a)):
        dq = ((p - q) ** 2).sum(-1)
        m = dq < best_d
        best = np.where(m[..., None], q, best)
        best_d = np.where(m, dq, best_d)
    return np.where(inside[..., None], face, best)


def _dilate(mask):
    out = mask.copy()
    out[1:] |= mask[:-1]
    out[:-1] |= mask[1:]
    out[:, 1:] |= mask[:, :-1]
    out[:, :-1] |= mask[:, 1:]
    out[:, :, 1:] |= mask[:, :, :-1]
    out[:, :, :-1] |= mask[:, :, 1:]
    return out
