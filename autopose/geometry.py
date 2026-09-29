"""Point/segment queries against an object triangle mesh (numpy, no external deps)."""
import numpy as np

from . import fastgeo

SURFACE_EPS = 1e-3        # below this distance a point counts as on the surface (face normal used)


class Mesh:
    def __init__(self, triangles):
        self.tri = np.asarray(triangles, float)
        self.a, self.b, self.c = (np.ascontiguousarray(self.tri[:, k]) for k in range(3))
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
        sub.a, sub.b, sub.c = (np.ascontiguousarray(x[keep]) for x in (self.a, self.b, self.c))
        sub.normal = self.normal[keep]
        sub.sheet = self.sheet[keep]
        sub.voxel, sub.grid_lo, sub.exterior = self.voxel, self.grid_lo, self.exterior
        sub.lo, sub.hi, sub.center, sub.radius = self.lo, self.hi, self.center, self.radius
        sub.box_lo, sub.box_hi = np.asarray(lo, float), np.asarray(hi, float)
        sub.parent = self
        return sub

    def _box_slack(self, p):
        """Distance from each point to the cull box boundary; negative outside the box."""
        return np.minimum(p - self.box_lo, self.box_hi - p).min(1)

    def _bounds(self):
        if not hasattr(self, '_centroid'):
            self._centroid = self.tri.mean(1)
            self._tri_radius = np.linalg.norm(self.tri - self._centroid[:, None], axis=-1).max(1)
        return self._centroid, self._tri_radius

    def closest(self, p):
        """Unsigned distance, closest point and triangle index for points p (N, 3)."""
        if len(self.a) == 0 or len(p) == 0:
            return np.full(len(p), np.inf), np.zeros_like(p), np.zeros(len(p), int)
        centroid, radius = self._bounds()
        return fastgeo.closest(np.ascontiguousarray(p, float), self.a, self.b, self.c, centroid, radius)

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

    def signed_distance(self, p, anchors=None):
        """Signed distance (negative = penetrating), closest point, outward direction.

        Game meshes are often open, single-sided sheets with arbitrary face
        winding, so penetration is decided two ways: a point is inside when the
        segment from its anchor (a point inside the hand, e.g. on the finger
        bone) to the point crosses the surface, or when it lies deep inside the
        voxel solid. Every triangle a cull dropped lies wholly outside its box,
        so a culled answer is exact only when it is nearer than the box boundary;
        other points (and every point outside the box) are re-queried on the
        full mesh. Relaxed fingers that open past the cull box depend on this.
        """
        full = getattr(self, 'parent', self)
        d, q, i = self.closest(p)
        n = self.normal[i] if len(self.a) else np.zeros_like(p)
        if full is not self:
            redo = d > self._box_slack(p)
            if redo.any():
                d2, q2, i2 = full.closest(p[redo])
                d[redo], q[redo], n[redo] = d2, q2, full.normal[i2]
        inside = (d > 2.5 * self.voxel) & ~self._exterior_at(p)
        if anchors is not None:
            inside |= self.segment_crossings(anchors, p) > 0
        # Outward direction of the distance field: from the surface point toward p, flipped for
        # penetrating points. Unlike a face normal it has no tie at shared edges and corners;
        # the face normal remains for points on the surface itself.
        direction = (p - q) / np.maximum(d, 1e-12)[:, None]
        direction = np.where(inside[:, None], -direction, direction)
        n = np.where((d > SURFACE_EPS)[:, None], direction, n)
        return np.where(inside, -d, d), q, n

    def segment_crossings(self, p0, p1):
        """Number of triangle crossings of each segment p0->p1 (M, 3). On a culled mesh a
        segment leaving the (convex) cull box is counted on the full mesh."""
        out = self._crossings(p0, p1)
        full = getattr(self, 'parent', self)
        if full is not self:
            leaves = (self._box_slack(p0) < 0) | (self._box_slack(p1) < 0)
            if leaves.any():
                out[leaves] = full._crossings(p0[leaves], p1[leaves])
        return out

    def _crossings(self, p0, p1):
        if len(self.a) == 0:
            return np.zeros(len(p0), int)
        if not hasattr(self, '_tlo'):
            self._tlo = self.tri.min(1)
            self._tri_hi = self.tri.max(1)
        return fastgeo.segment_crossings(np.ascontiguousarray(p0, float), np.ascontiguousarray(p1, float),
                                         self.a, self.b, self.c, self._tlo, self._tri_hi)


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
