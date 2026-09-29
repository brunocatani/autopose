"""Triton kernels: closest triangle and anchor-segment crossings for many points at once.

GPU counterpart of fastgeo.closest + fastgeo.segment_crossings, fused so each
triangle tile is loaded once per point tile. Several meshes share one launch:
each point block belongs to one mesh (callers pad per-mesh point runs to
BLOCK_P) and walks only that mesh's tiles. Triangles are sorted along a Morton
curve at upload so a tile is spatially compact; a tile is skipped when its
bounding sphere cannot beat any point's current best distance and its box
misses every segment of the point block.
"""
import torch
import triton
import triton.language as tl

BLOCK_P = 64
BLOCK_T = 32


@triton.jit
def _query_kernel(pts, anc, valid, block_mesh, mesh_tile_start, mesh_tile_count, mesh_tri_count,
                  tri, tile_c, tile_r, tile_lo, tile_hi, out_d2, out_idx, out_cross,
                  CROSSINGS: tl.constexpr, BLOCK_P: tl.constexpr, BLOCK_T: tl.constexpr):
    pid = tl.program_id(0)
    rows = pid * BLOCK_P + tl.arange(0, BLOCK_P)
    pmask = tl.load(valid + rows) != 0
    mesh = tl.load(block_mesh + pid)
    first_tile = tl.load(mesh_tile_start + mesh)
    n_tiles = tl.load(mesh_tile_count + mesh)
    n_tris = tl.load(mesh_tri_count + mesh)
    px = tl.load(pts + rows * 3 + 0, mask=pmask, other=0.0)
    py = tl.load(pts + rows * 3 + 1, mask=pmask, other=0.0)
    pz = tl.load(pts + rows * 3 + 2, mask=pmask, other=0.0)
    if CROSSINGS:
        sx = tl.load(anc + rows * 3 + 0, mask=pmask, other=0.0)
        sy = tl.load(anc + rows * 3 + 1, mask=pmask, other=0.0)
        sz = tl.load(anc + rows * 3 + 2, mask=pmask, other=0.0)
        seg_lox = tl.min(tl.where(pmask, tl.minimum(px, sx), 1e30), 0)
        seg_loy = tl.min(tl.where(pmask, tl.minimum(py, sy), 1e30), 0)
        seg_loz = tl.min(tl.where(pmask, tl.minimum(pz, sz), 1e30), 0)
        seg_hix = tl.max(tl.where(pmask, tl.maximum(px, sx), -1e30), 0)
        seg_hiy = tl.max(tl.where(pmask, tl.maximum(py, sy), -1e30), 0)
        seg_hiz = tl.max(tl.where(pmask, tl.maximum(pz, sz), -1e30), 0)
        dx = px - sx
        dy = py - sy
        dz = pz - sz
    best = tl.full((BLOCK_P,), 1e30, tl.float32)
    best_i = tl.zeros((BLOCK_P,), tl.int32)
    cross = tl.zeros((BLOCK_P,), tl.int32)
    for tile in range(first_tile, first_tile + n_tiles):
        cx = tl.load(tile_c + tile * 3 + 0)
        cy = tl.load(tile_c + tile * 3 + 1)
        cz = tl.load(tile_c + tile * 3 + 2)
        cr = tl.load(tile_r + tile)
        lower = tl.sqrt((px - cx) * (px - cx) + (py - cy) * (py - cy) + (pz - cz) * (pz - cz)) - cr
        lower = tl.maximum(lower, 0.0)
        need_closest = tl.max(tl.where(pmask & (lower * lower < best), 1, 0), 0) > 0
        if CROSSINGS:
            need_cross = (tl.load(tile_hi + tile * 3 + 0) >= seg_lox) & (tl.load(tile_lo + tile * 3 + 0) <= seg_hix) & \
                         (tl.load(tile_hi + tile * 3 + 1) >= seg_loy) & (tl.load(tile_lo + tile * 3 + 1) <= seg_hiy) & \
                         (tl.load(tile_hi + tile * 3 + 2) >= seg_loz) & (tl.load(tile_lo + tile * 3 + 2) <= seg_hiz)
            go = need_closest | need_cross
        else:
            need_cross = need_closest
            go = need_closest
        if go:
            cols = tile * BLOCK_T + tl.arange(0, BLOCK_T)
            tmask = (tile - first_tile) * BLOCK_T + tl.arange(0, BLOCK_T) < n_tris
            ax = tl.load(tri + cols * 9 + 0, mask=tmask, other=0.0)[None, :]
            ay = tl.load(tri + cols * 9 + 1, mask=tmask, other=0.0)[None, :]
            az = tl.load(tri + cols * 9 + 2, mask=tmask, other=0.0)[None, :]
            bx = tl.load(tri + cols * 9 + 3, mask=tmask, other=0.0)[None, :]
            by = tl.load(tri + cols * 9 + 4, mask=tmask, other=0.0)[None, :]
            bz = tl.load(tri + cols * 9 + 5, mask=tmask, other=0.0)[None, :]
            cxx = tl.load(tri + cols * 9 + 6, mask=tmask, other=0.0)[None, :]
            cyy = tl.load(tri + cols * 9 + 7, mask=tmask, other=0.0)[None, :]
            czz = tl.load(tri + cols * 9 + 8, mask=tmask, other=0.0)[None, :]
            abx = bx - ax
            aby = by - ay
            abz = bz - az
            acx = cxx - ax
            acy = cyy - ay
            acz = czz - az
            if need_closest:
                # Ericson's closest point on a triangle, branch-free: (s, t) with q = a + s*ab + t*ac.
                apx = px[:, None] - ax
                apy = py[:, None] - ay
                apz = pz[:, None] - az
                d1 = abx * apx + aby * apy + abz * apz
                d2 = acx * apx + acy * apy + acz * apz
                bpx = px[:, None] - bx
                bpy = py[:, None] - by
                bpz = pz[:, None] - bz
                d3 = abx * bpx + aby * bpy + abz * bpz
                d4 = acx * bpx + acy * bpy + acz * bpz
                cpx = px[:, None] - cxx
                cpy = py[:, None] - cyy
                cpz = pz[:, None] - czz
                d5 = abx * cpx + aby * cpy + abz * cpz
                d6 = acx * cpx + acy * cpy + acz * cpz
                va = d3 * d6 - d5 * d4
                vb = d5 * d2 - d1 * d6
                vc = d1 * d4 - d3 * d2
                den = va + vb + vc
                den = tl.where(tl.abs(den) < 1e-20, 1e-20, den)
                s = vb / den
                t = vc / den
                e6 = (d4 - d3) + (d5 - d6)
                w6 = (d4 - d3) / tl.where(tl.abs(e6) < 1e-20, 1e-20, e6)
                r6 = (va <= 0.0) & ((d4 - d3) >= 0.0) & ((d5 - d6) >= 0.0)
                s = tl.where(r6, 1.0 - w6, s)
                t = tl.where(r6, w6, t)
                e5 = d2 - d6
                r5 = (vb <= 0.0) & (d2 >= 0.0) & (d6 <= 0.0)
                s = tl.where(r5, 0.0, s)
                t = tl.where(r5, d2 / tl.where(tl.abs(e5) < 1e-20, 1e-20, e5), t)
                r4 = (d6 >= 0.0) & (d5 <= d6)
                s = tl.where(r4, 0.0, s)
                t = tl.where(r4, 1.0, t)
                e3 = d1 - d3
                r3 = (vc <= 0.0) & (d1 >= 0.0) & (d3 <= 0.0)
                s = tl.where(r3, d1 / tl.where(tl.abs(e3) < 1e-20, 1e-20, e3), s)
                t = tl.where(r3, 0.0, t)
                r2 = (d3 >= 0.0) & (d4 <= d3)
                s = tl.where(r2, 1.0, s)
                t = tl.where(r2, 0.0, t)
                r1 = (d1 <= 0.0) & (d2 <= 0.0)
                s = tl.where(r1, 0.0, s)
                t = tl.where(r1, 0.0, t)
                qx = apx - s * abx - t * acx
                qy = apy - s * aby - t * acy
                qz = apz - s * abz - t * acz
                dist2 = qx * qx + qy * qy + qz * qz
                dist2 = tl.where(tmask[None, :], dist2, 1e30)
                tile_best = tl.min(dist2, 1)
                tile_arg = tl.argmin(dist2, 1).to(tl.int32) + tile * BLOCK_T
                better = tile_best < best
                best = tl.where(better, tile_best, best)
                best_i = tl.where(better, tile_arg, best_i)
            if CROSSINGS:
                if need_cross:
                    # Moller-Trumbore on the open segment anchor -> point (fastgeo.segment_crossings).
                    hx = dy[:, None] * acz - dz[:, None] * acy
                    hy = dz[:, None] * acx - dx[:, None] * acz
                    hz = dx[:, None] * acy - dy[:, None] * acx
                    det = abx * hx + aby * hy + abz * hz
                    ok = tl.abs(det) >= 1e-9
                    inv = 1.0 / tl.where(ok, det, 1.0)
                    s0x = sx[:, None] - ax
                    s0y = sy[:, None] - ay
                    s0z = sz[:, None] - az
                    u = (s0x * hx + s0y * hy + s0z * hz) * inv
                    q0 = s0y * abz - s0z * aby
                    q1 = s0z * abx - s0x * abz
                    q2 = s0x * aby - s0y * abx
                    v = (dx[:, None] * q0 + dy[:, None] * q1 + dz[:, None] * q2) * inv
                    tt = (acx * q0 + acy * q1 + acz * q2) * inv
                    hit = ok & (u >= 0.0) & (u <= 1.0) & (v >= 0.0) & (u + v <= 1.0) & (tt > 0.0) & (tt < 1.0)
                    hit = hit & tmask[None, :]
                    cross += tl.sum(hit.to(tl.int32), 1)
    tl.store(out_d2 + rows, best, mask=pmask)
    tl.store(out_idx + rows, best_i, mask=pmask)
    if CROSSINGS:
        tl.store(out_cross + rows, cross, mask=pmask)


def _morton(points, bits=10):
    lo = points.min(0).values
    span = (points.max(0).values - lo).clamp_min(1e-6)
    q = ((points - lo) / span * (2 ** bits - 1)).long()
    code = torch.zeros(len(points), dtype=torch.long, device=points.device)
    for b in range(bits):
        for k in range(3):
            code |= ((q[:, k] >> b) & 1) << (3 * b + k)
    return code


class TriangleSets:
    """Several meshes' triangles on the GPU in one padded, tiled layout.

    Triangle slots are global: mesh m owns slots [start[m] * BLOCK_T, ...) sorted along
    a Morton curve; `source[slot]` is the triangle's index in its own mesh and
    `normal[slot]` / `triangle[slot]` hold its data (padding slots repeat a real one
    and are masked out in the kernel)."""

    def __init__(self, meshes, device='cuda'):
        tris, sources, tile_start, tile_count, tri_count = [], [], [], [], []
        start = 0
        for mesh_triangles in meshes:
            tri = torch.as_tensor(mesh_triangles, dtype=torch.float32, device=device).reshape(-1, 3, 3)
            order = torch.argsort(_morton(tri.mean(1)))
            n = len(tri)
            tiles = (n + BLOCK_T - 1) // BLOCK_T
            pad = tiles * BLOCK_T - n
            order = torch.cat([order, order[-1:].expand(pad)]) if pad else order
            tris.append(tri[order])
            sources.append(order)
            tile_start.append(start)
            tile_count.append(tiles)
            tri_count.append(n)
            start += tiles
        self.device = device
        self.triangle = torch.cat(tris)                                   # (slots, 3, 3)
        self.source = torch.cat(sources)
        self.tri = self.triangle.reshape(-1, 9).contiguous()
        tiles = self.triangle.reshape(-1, BLOCK_T * 3, 3)
        self.tile_lo = tiles.min(1).values.contiguous()
        self.tile_hi = tiles.max(1).values.contiguous()
        self.tile_c = ((self.tile_lo + self.tile_hi) / 2).contiguous()
        self.tile_r = (tiles - self.tile_c[:, None]).norm(dim=-1).max(1).values.contiguous()
        self.tile_start = torch.tensor(tile_start, dtype=torch.int32, device=device)
        self.tile_count = torch.tensor(tile_count, dtype=torch.int32, device=device)
        self.tri_count = torch.tensor(tri_count, dtype=torch.int32, device=device)
        self.slot_start = [s * BLOCK_T for s in tile_start]

    def query(self, points, anchors, valid, block_mesh):
        """points/anchors (N, 3) laid out so block b (BLOCK_P rows) belongs to mesh block_mesh[b];
        valid (N,) marks real rows. Returns squared distance, global triangle slot and the
        crossing count of each open segment anchor -> point (anchors=None skips crossings)."""
        n = len(points)
        d2 = torch.empty(n, dtype=torch.float32, device=self.device)
        slot = torch.empty(n, dtype=torch.int32, device=self.device)
        cross = torch.zeros(n, dtype=torch.int32, device=self.device)
        if n:
            anc = anchors if anchors is not None else points
            _query_kernel[(n // BLOCK_P,)](points, anc, valid, block_mesh, self.tile_start, self.tile_count,
                                           self.tri_count, self.tri, self.tile_c, self.tile_r, self.tile_lo,
                                           self.tile_hi, d2, slot, cross, CROSSINGS=anchors is not None,
                                           BLOCK_P=BLOCK_P, BLOCK_T=BLOCK_T)
        return d2, slot.long(), cross
