"""Batched GPU twin of grasp.GraspModel.evaluate for many mesh/spec pairs at once.

One call scores candidates of several pairs of the same hand: each pair's spec
becomes padded tensors (roles, axes, threads, touches, split, pins, keep-free
zones, prior) and its mesh joins a shared triangle layout, so the thousands of
small tensor operations of one scoring pass are paid once for every pair.
Every term mirrors grasp.py; grasp.py stays the reference and tests/test_gpu.py
checks agreement. Geometry runs in float32 (the CPU path is float64).
"""
import numpy as np
import torch

from ..geometry import SURFACE_EPS
from ..grasp import CONTACT_TARGET, CURL_RANGE, FINGERS, MAX_OVERLAP, THUMB_RANGE, GraspModel, unit
from ..prior import PRIOR_PATH, HandPrior
from ..skin import HandSkin
from .kernels import BLOCK_P, BLOCK_T, TriangleSets

F32 = torch.float32
PALM_FREE, PALM_CONTACT, PALM_CLEAR = 0, 1, 2


def qmul(a, b):
    ax, ay, az, aw = a.unbind(-1)
    bx, by, bz, bw = b.unbind(-1)
    return torch.stack([aw * bx + ax * bw + ay * bz - az * by,
                        aw * by - ax * bz + ay * bw + az * bx,
                        aw * bz + ax * by - ay * bx + az * bw,
                        aw * bw - ax * bx - ay * by - az * bz], -1)


def axis_angle(v):
    angle = v.norm(dim=-1, keepdim=True)
    small = angle < 1e-12
    axis = torch.where(small, torch.zeros_like(v), v / torch.where(small, torch.ones_like(angle), angle))
    return torch.cat([axis * torch.sin(angle / 2), torch.cos(angle / 2)], -1)


def quat_matrix(q):
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def masked_median(values, mask):
    """Per-row median over masked entries (the lower middle on even counts); NaN when empty."""
    v = torch.where(mask, values, torch.full_like(values, float('nan')))
    return torch.nanmedian(v, dim=-1).values


def _pad(rows, width):
    """Per-pair lists of equal-length records -> (P, max(1, longest), width) array and validity."""
    size = max(1, max((len(r) for r in rows), default=0))
    out = np.zeros((len(rows), size, width))
    valid = np.zeros((len(rows), size), bool)
    for p, r in enumerate(rows):
        for k, v in enumerate(r):
            out[p, k] = v
            valid[p, k] = True
    return out, valid


class MultiGraspModel:
    """Scores candidates of several (mesh, spec) pairs of one hand at once."""

    def __init__(self, pairs, device='cuda'):
        """pairs: list of (geometry.Mesh, grasp.Spec); every spec of one hand."""
        self.device = device
        self.specs = [spec for _, spec in pairs]
        hands = {spec.hand for spec in self.specs}
        assert len(hands) == 1, 'one hand per model'
        self.hand = hands.pop()
        self.P = len(pairs)
        dev = lambda a, dtype=F32: torch.as_tensor(np.asarray(a), dtype=dtype, device=device)
        self._dev = dev
        meshes = [m for m, _ in pairs]

        # ------------------------------------------------------------ meshes
        self.tris = TriangleSets([m.tri for m in meshes], device)
        slot_mesh = torch.repeat_interleave(torch.arange(self.P, device=device), self.tris.tile_count.long() * BLOCK_T)
        self.slot_normal = torch.empty(len(self.tris.source), 3, device=device)
        for p, m in enumerate(meshes):
            sel = slot_mesh == p
            self.slot_normal[sel] = dev(m.normal)[self.tris.source[sel]]
        grids = [torch.as_tensor(m.exterior, device=device).reshape(-1) for m in meshes]
        self.grid = torch.cat(grids)
        self.grid_offset = dev(np.cumsum([0] + [len(g) for g in grids[:-1]]), torch.long)
        self.grid_dims = dev([m.exterior.shape for m in meshes], torch.long)
        self.grid_lo = dev([m.grid_lo for m in meshes])
        self.voxel = dev([m.voxel for m in meshes])
        self.center = dev([m.center for m in meshes])
        self.near_radius = dev([m.radius + 1.5 for m in meshes])

        # ------------------------------------------------------------ hand
        skin = HandSkin(self.hand)
        rig = skin.rig
        self.rest = dev(rig.rest)
        self.closed = dev(rig.closed)
        self.open = dev(rig.open)
        self.weights = dev(skin.weights)
        self.local = dev(skin.local)
        self.anchor_local = dev(skin.anchor_local)
        owner = skin.owner
        self.owner = dev(owner, torch.long)
        self.n_verts = len(owner)
        self.all_verts = torch.arange(self.n_verts, device=device)
        finger = np.where(owner >= 0, owner // 3, -1)
        self.finger_of = dev(finger, torch.long)
        self.segment_index = dev(np.where(owner >= 0, owner, 15), torch.long)                  # palm = 15
        self.palm_mask = dev(owner < 0, torch.bool)
        closure, cl_finger, cl_distal = [], [], []
        for f in range(5):
            for k in range(3):
                v = np.nonzero(owner == f * 3 + k)[0][::3]
                closure.append(v)
                cl_finger += [f] * len(v)
                cl_distal += [k == 2] * len(v)
        self.closure = dev(np.concatenate(closure), torch.long)
        cl_finger = np.array(cl_finger)
        cl_distal = np.array(cl_distal)
        self.cl_finger = dev(cl_finger, torch.long)
        self.cl_distal = dev(cl_distal, torch.bool)
        self.finger_closure = [dev(np.concatenate(closure[f * 3:f * 3 + 3]), torch.long) for f in range(5)]
        self.levels = [torch.arange(k, 15, 3, device=device) for k in range(3)]
        self.lo = dev([THUMB_RANGE[0]] + [CURL_RANGE[0]] * 4)
        self.hi = dev([THUMB_RANGE[1]] + [CURL_RANGE[1]] * 4)
        self.top = dev([2.0, 1.6, 1.6, 1.6, 1.6])
        self.z_axis = dev([0.0, 0.0, 1.0])
        self.xy_only = dev([1.0, 1.0, 0.0])
        self.k_offsets = dev([-1.0, 0.0, 1.0])

        # ------------------------------------------------------------ specs
        S = self.specs
        role = lambda r: dev([[s.role[f] == r for f in range(5)] for s in S], torch.bool)
        self.contact = role('contact')
        self.relaxed = role('relaxed')
        self.relaxed_any = [any(s.role[f] == 'relaxed' for s in S) for f in range(5)]
        self.distal = dev([[s.contact_segments[f] == 'distal' for f in range(5)] for s in S], torch.bool)
        self.relaxed_curl = dev([s.relaxed_curl for s in S])
        self.wrap = dev([bool(s.wrap) for s in S], torch.bool)
        self.palm_mode = dev([{'contact': PALM_CONTACT, 'clear': PALM_CLEAR}.get(s.palm, PALM_FREE) for s in S], torch.long)
        self.opposition = dev([bool(s.opposition) for s in S], torch.bool)
        self.thumb_curl_limit = dev([bool(s.opposition) and s.role[0] == 'contact' and not s.wrap for s in S], torch.bool)
        self.anchor = dev([s.anchor for s in S])
        self.anchor_hand = dev([s.anchor_hand for s in S])
        self.anchor_range = dev([s.anchor_range for s in S])
        self.base_rotation = dev([GraspModel._initial_rotation(_SpecHolder(s)) for s in S])
        # Neighbouring contact fingers curl alike (index-middle, middle-ring, ring-pinky).
        self.neighbours = dev([[s.role[i] == 'contact' and s.role[i + 1] == 'contact' for i in range(1, 4)] for s in S], torch.bool)

        assert PRIOR_PATH.exists(), 'the GPU path mirrors the prior-enabled CPU model'
        mean = np.zeros((self.P, 12))
        prec = np.zeros((self.P, 12, 12))
        count = np.ones(self.P)
        weight = np.zeros(self.P)
        for p, s in enumerate(S):
            prior = HandPrior(s.prior_categories)
            active = [s.role[f] != 'relaxed' for f in range(1, 5)]
            if any(active):
                sel = np.concatenate([np.arange(f * 3, f * 3 + 3) for f in range(4) if active[f]])
                cov = np.linalg.inv(prior.precision)[np.ix_(sel, sel)]
                prec[p][np.ix_(sel, sel)] = np.linalg.inv(cov)
                mean[p] = prior.mean
                count[p] = len(sel)
                weight[p] = s.prior_weight
        self.prior_mean, self.prior_prec, self.prior_count, self.prior_weight = dev(mean), dev(prec), dev(count), dev(weight)

        ax, valid = _pad([[list(unit(a['object'])) + list(unit(a['hand']))
                           + [float(a.get('symmetric', False)), a.get('tolerance_deg', 20)] for a in s.axes] for s in S], 8)
        ax = dev(ax)
        self.ax_obj, self.ax_hand, self.ax_sym, self.ax_tol = ax[..., 0:3], ax[..., 3:6], ax[..., 6] > 0.5, ax[..., 7]
        self.ax_valid = dev(valid, torch.bool)
        th, valid = _pad([[[FINGERS.index(t['finger'])] + list(t['point']) + [t.get('radius', 0.8)] for t in s.threads] for s in S], 5)
        th = dev(th)
        self.th_finger, self.th_point, self.th_radius = th[..., 0].long(), th[..., 1:4], th[..., 4]
        self.th_valid = dev(valid, torch.bool)
        rows = []
        for s in S:
            r = []
            for t in s.touch:
                side = t.get('side') or {}
                r.append([FINGERS.index(t['finger'])] + list(t['point']) + [t.get('radius', 1.0), float(bool(side))]
                         + (list(unit(side['axis'])) if side else [0.0, 0.0, 0.0])
                         + [float('above' in side), side.get('above', 0.0), float('below' in side), side.get('below', 0.0)])
            rows.append(r)
        to, valid = _pad(rows, 13)
        to = dev(to)
        self.to_finger, self.to_point, self.to_radius = to[..., 0].long(), to[..., 1:4], to[..., 4]
        self.to_side, self.to_axis = to[..., 5] > 0.5, to[..., 6:9]
        self.to_has_above, self.to_above = to[..., 9] > 0.5, to[..., 10]
        self.to_has_below, self.to_below = to[..., 11] > 0.5, to[..., 12]
        self.to_valid = dev(valid, torch.bool)
        self.sp_on = dev([bool(s.split) for s in S], torch.bool)
        self.sp_axis = dev([unit(s.split['axis']) if s.split else [1.0, 0.0, 0.0] for s in S])
        self.sp_point = dev([s.split['point'] if s.split else [0.0, 0.0, 0.0] for s in S])
        self.sp_a = dev([[bool(s.split) and FINGERS[f] in s.split['a'] for f in range(5)] for s in S], torch.bool)
        self.sp_b = dev([[bool(s.split) and FINGERS[f] in s.split['b'] for f in range(5)] for s in S], torch.bool)
        pi, valid = _pad([[list(q['object_point']) + list(q['hand_point']) + [q.get('radius', 1.0)] for q in s.pins] for s in S], 7)
        pi = dev(pi)
        self.pin_obj, self.pin_hand, self.pin_radius = pi[..., 0:3], pi[..., 3:6], pi[..., 6]
        self.pin_valid = dev(valid, torch.bool)
        kf, valid = _pad([[list(z['point']) + [z['radius']] for z in s.keep_free] for s in S], 4)
        kf = dev(kf)
        self.kf_point, self.kf_radius = kf[..., 0:3], kf[..., 3]
        self.kf_valid = dev(valid, torch.bool)
        self._layouts = {}

    # ---------------------------------------------------------------- layout
    def _layout(self, counts, n):
        """Kernel point order: each pair's run of candidates x n points, padded to BLOCK_P."""
        key = (counts, n)
        if key not in self._layouts:
            src, blocks, start = [], [], 0
            for p, c in enumerate(counts):
                m = c * n
                padded = -(-m // BLOCK_P) * BLOCK_P
                src.append(np.concatenate([np.arange(start, start + m), np.full(padded - m, -1)]))
                blocks += [p] * (padded // BLOCK_P)
                start += m
            src = np.concatenate(src) if src else np.zeros(0, int)
            valid = src >= 0
            self._layouts[key] = (self._dev(np.maximum(src, 0), torch.long), self._dev(valid, torch.int32),
                                  self._dev(np.nonzero(valid)[0], torch.long), self._dev(blocks, torch.int32))
        return self._layouts[key]

    def _query(self, points, anchors, counts):
        """(B, n, 3) points (+ anchors) -> squared distance, triangle slot, crossings, each (B, n)."""
        b, n = points.shape[:2]
        gather, valid, back, blocks = self._layout(counts, n)
        flat = points.reshape(-1, 3)[gather].contiguous()
        anc = anchors.reshape(-1, 3)[gather].contiguous() if anchors is not None else None
        d2, slot, cross = self.tris.query(flat, anc, valid, blocks)
        return d2[back].reshape(b, n), slot[back].reshape(b, n), cross[back].reshape(b, n)

    # ------------------------------------------------------------------ rig
    def joints(self, curls, thumb_base, bias):
        values = (curls[:, :, None] + bias[:, :, None] * self.k_offsets).clamp(min=0.0)
        values = torch.minimum(values, self.top[None, :, None]).reshape(-1, 15)
        a = self.closed.expand(len(curls), 15, 4)
        b = self.open.expand(len(curls), 15, 4)
        dot = (a * b).sum(-1, keepdim=True)
        b = torch.where(dot < 0, -b, b)
        dot = dot.abs().clamp(max=1.0)
        t = values[..., None]
        ang = torch.acos(dot)
        s = torch.sin(ang)
        s_safe = torch.where(s < 1e-9, torch.ones_like(s), s)
        slerp = a * (torch.sin((1 - t) * ang) / s_safe) + b * (torch.sin(t * ang) / s_safe)
        q = torch.where(dot > 0.9995, a * (1 - t) + b * t, slerp)
        q = q / q.norm(dim=-1, keepdim=True)
        return torch.cat([qmul(q[:, 0], thumb_base)[:, None], q[:, 1:]], 1)

    def forward(self, joints):
        """Finger chains one knuckle level at a time (all five fingers per step)."""
        n = len(joints)
        pos = torch.empty(n, 15, 3, device=self.device, dtype=F32)
        rot = torch.empty(n, 15, 4, device=self.device, dtype=F32)
        l0 = self.levels[0]
        pos[:, l0] = self.rest[l0]
        rot[:, l0] = joints[:, l0]
        for k in (1, 2):
            parent, child = self.levels[k - 1], self.levels[k]
            p = rot[:, parent]
            pos[:, child] = pos[:, parent] + _rotate(p, self.rest[child].expand(n, 5, 3))
            rot[:, child] = qmul(p, joints[:, child])
        return pos, quat_matrix(rot)

    def skin(self, vidx, pos, mats, rotation, position, anchor):
        n = len(pos)
        eye = torch.eye(3, device=self.device, dtype=F32).expand(n, 1, 3, 3)
        m16 = torch.cat([eye, mats], 1)
        p16 = torch.cat([torch.zeros(n, 1, 3, device=self.device, dtype=F32), pos], 1)
        w = self.weights[vidx]
        hand = torch.einsum('vb,nbij,vbj->nvi', w, m16, self.local[vidx]) + torch.einsum('vb,nbi->nvi', w, p16)
        own = self.owner[vidx]
        s = own.clamp(min=0)
        al = self.anchor_local[vidx]
        anc = torch.einsum('nvij,vj->nvi', mats[:, s], al) + pos[:, s]
        anc = torch.where((own >= 0)[None, :, None], anc, al.expand(n, -1, 3))
        to_obj = lambda h: torch.einsum('nvi,nij->nvj', h - position[:, None], rotation) + anchor[:, None]
        return to_obj(hand), to_obj(anc)

    # ------------------------------------------------------------- geometry
    def signed_distance(self, p, anchors, pid, counts):
        """grasp.GraspModel semantics: points beyond the mesh's reach report 9.0."""
        d2, slot, cross = self._query(p, anchors, counts)
        d = d2.sqrt()
        idx = torch.floor((p - self.grid_lo[pid][:, None]) / self.voxel[pid][:, None, None]).long()
        dims = self.grid_dims[pid][:, None]
        idx = torch.minimum(idx.clamp(min=0), dims - 1)
        flat = self.grid_offset[pid][:, None] + (idx[..., 0] * dims[..., 1] + idx[..., 1]) * dims[..., 2] + idx[..., 2]
        inside = ((d > 2.5 * self.voxel[pid][:, None]) & ~self.grid[flat]) | (cross > 0)
        sd = torch.where(inside, -d, d)
        near = (p - self.center[pid][:, None]).norm(dim=-1) < self.near_radius[pid][:, None]
        sd = torch.where(near, sd, torch.full_like(sd, 9.0))
        return sd, (d, slot, inside, near)

    def normals(self, p, geo):
        """geometry.Mesh.signed_distance directions: distance-field direction, face normal on the surface."""
        d, slot, inside, near = geo
        q = _closest_on_triangles(p, self.tris.triangle[slot])
        direction = (p - q) / d.clamp(min=1e-12)[..., None]
        direction = torch.where(inside[..., None], -direction, direction)
        normal = torch.where((d > SURFACE_EPS)[..., None], direction, self.slot_normal[slot])
        return torch.where(near[..., None], normal, torch.zeros_like(p))

    def _pose_sd(self, vidx, curls, thumb_base, bias, frame, pid, counts):
        rotation, position, anchor = frame
        pos, mats = self.forward(self.joints(curls, thumb_base, bias))
        verts, anchors = self.skin(vidx, pos, mats, rotation, position, anchor)
        return self.signed_distance(verts, anchors, pid, counts)[0]

    def _contact_min(self, curls, thumb_base, bias, frame, pid, counts):
        sd = self._pose_sd(self.closure, curls, thumb_base, bias, frame, pid, counts)
        index = self.cl_finger.expand(len(sd), -1)
        any_min = _scatter_min(sd, index, 5)
        distal_min = _scatter_min(torch.where(self.cl_distal, sd, torch.full_like(sd, 9.0)), index, 5)
        return torch.where(self.distal[pid], distal_min, any_min)

    def close_fingers(self, frame, thumb_base, bias, pid, counts):
        """grasp.GraspModel.close_fingers with fixed iteration counts (masked, so results match)."""
        n = len(pid)
        contact = self.contact[pid]
        curls = torch.where(contact, self.hi.expand(n, 5), self.relaxed_curl[pid][:, None].expand(n, 5))
        m = self._contact_min(curls, thumb_base, bias, frame, pid, counts)
        active = contact & (m > CONTACT_TARGET)
        a = self.lo.expand(n, 5).clone()
        b = curls.clone()
        for _ in range(9):
            mid = torch.where(active, (a + b) / 2, curls)
            m = self._contact_min(mid, thumb_base, bias, frame, pid, counts)
            reach = m <= CONTACT_TARGET
            a = torch.where(active & reach, mid, a)
            b = torch.where(active & ~reach, mid, b)
        curls = torch.where(active, torch.where(a > self.lo, a, self.lo.expand(n, 5)), curls)
        for f in range(5):
            if not self.relaxed_any[f]:
                continue
            done = ~self.relaxed[pid, f]
            for _ in range(8):
                sd = self._pose_sd(self.finger_closure[f], curls, thumb_base, bias, frame, pid, counts)
                done = done | (sd.min(1).values > -0.05) | (curls[:, f] >= self.hi[f])
                bumped = torch.clamp(curls[:, f] + 0.12, max=float(self.hi[f]))
                curls = curls.clone()
                curls[:, f] = torch.where(done, curls[:, f], bumped)
        return curls

    # --------------------------------------------------------------- scoring
    def evaluate(self, x, counts):
        """x (B, 14): pair p's candidates are rows sum(counts[:p]) .. + counts[p].
        Returns float64 totals (B,) and the terms dict."""
        counts = tuple(int(c) for c in counts)
        x = torch.as_tensor(x, dtype=F32, device=self.device)
        n = len(x)
        pid = torch.repeat_interleave(torch.arange(self.P, device=self.device), torch.tensor(counts, device=self.device))
        q = qmul(axis_angle(x[:, 0:3]), self.base_rotation[pid])
        position = self.anchor_hand[pid] + x[:, 3:6]
        thumb_base = axis_angle(x[:, 6:9])
        bias = x[:, 9:14]
        rotation = quat_matrix(q)
        anchor = self.anchor[pid]
        frame = (rotation, position, anchor)
        curls = self.close_fingers(frame, thumb_base, bias, pid, counts)
        pos, mats = self.forward(self.joints(curls, thumb_base, bias))
        verts, anchors = self.skin(self.all_verts, pos, mats, rotation, position, anchor)
        sd, geo = self.signed_distance(verts, anchors, pid, counts)
        normal = self.normals(verts, geo)
        zeros = torch.zeros(n, device=self.device, dtype=F32)
        per_segment = _scatter_min(sd, self.segment_index.expand(n, -1), 16)
        seg_min, palm_min = per_segment[:, :15], per_segment[:, 15]
        contact = self.contact[pid]
        rows = torch.arange(n, device=self.device)
        terms = {}

        finger_seg = seg_min.reshape(n, 5, 3)
        m = torch.where(self.distal[pid], finger_seg[:, :, 2], finger_seg.min(2).values)
        err = (m - CONTACT_TARGET) / 0.1
        factor = torch.where((m >= -MAX_OVERLAP) & (m <= 0.02), 1.0, 4.0)
        terms['contact'] = (err * err * factor * contact).sum(1)

        wrap_parts = ((finger_seg[:, 1:, 0:2] - 0.35).clamp(min=0) ** 2).sum(2)
        terms['wrap'] = 3.0 * torch.where(self.wrap[pid], (wrap_parts * contact[:, 1:]).sum(1), zeros)

        deep = (-sd - MAX_OVERLAP).clamp(min=0)
        terms['penetration'] = 40.0 * (deep ** 2).sum(1) + 10.0 * deep.max(1).values ** 2

        ends = torch.empty_like(pos)
        ends[:, self.levels[0]] = pos[:, self.levels[1]]
        ends[:, self.levels[1]] = pos[:, self.levels[2]]
        ends[:, self.levels[2]] = pos[:, self.levels[2]] + mats[:, self.levels[2], :, 0] * 1.1
        to_obj = lambda h: torch.einsum('nvi,nij->nvj', h - position[:, None], rotation) + anchor[:, None]
        wrist = torch.zeros(n, 5, 3, device=self.device, dtype=F32)
        p0 = to_obj(torch.cat([pos, wrist], 1))
        p1 = to_obj(torch.cat([ends, pos[:, self.levels[0]]], 1))
        terms['bone_crossing'] = 8.0 * self._query(p1, p0, counts)[2].sum(1).to(F32)

        mode = self.palm_mode[pid]
        terms['palm'] = torch.where(mode == PALM_CONTACT, ((palm_min - CONTACT_TARGET) / 0.15) ** 2,
                                    torch.where(mode == PALM_CLEAR, 5.0 * (0.3 - palm_min).clamp(min=0) ** 2, zeros))

        got = torch.einsum('nij,naj->nai', rotation, self.ax_obj[pid])
        dot = (got * self.ax_hand[pid]).sum(-1)
        dot = torch.where(self.ax_sym[pid], dot.abs(), dot)
        angle = torch.rad2deg(torch.acos(dot.clamp(-1.0, 1.0)))
        terms['axes'] = ((((angle - self.ax_tol[pid]).clamp(min=0) / 10.0) ** 2) * self.ax_valid[pid]).sum(1)

        pos_obj = to_obj(pos).reshape(n, 5, 3, 3)
        ends_obj = to_obj(ends).reshape(n, 5, 3, 3)
        f = self.th_finger[pid]                                                     # (n, T)
        seg_a = pos_obj[rows[:, None], f]                                           # (n, T, 3, 3)
        seg_b = ends_obj[rows[:, None], f]
        target = self.th_point[pid][:, :, None]
        ab = seg_b - seg_a
        t = (((target - seg_a) * ab).sum(-1) / (ab * ab).sum(-1).clamp(min=1e-12)).clamp(0, 1)
        dmin = (target - (seg_a + ab * t[..., None])).norm(dim=-1).min(2).values
        terms['threads'] = ((((dmin - self.th_radius[pid]).clamp(min=0) / 0.5) ** 2) * self.th_valid[pid]).sum(1)

        touching_v = sd < 0.05                                                      # (n, V)
        finger_of = self.finger_of
        tf = self.to_finger[pid]                                                    # (n, T)
        mask = touching_v[:, None, :] & (finger_of[None, None, :] == tf[:, :, None])
        dist = (verts[:, None, :, :] - self.to_point[pid][:, :, None]).norm(dim=-1)
        dmin = torch.where(mask, dist, torch.full_like(dist, 1e30)).min(2).values
        part = ((dmin - self.to_radius[pid]).clamp(min=0) / 0.5) ** 2
        along = masked_median(torch.einsum('nvi,nti->ntv', verts, self.to_axis[pid]), mask)
        part = part + torch.where(self.to_side[pid] & self.to_has_above[pid],
                                  ((self.to_above[pid] - along).clamp(min=0) / 0.2) ** 2, 0.0)
        part = part + torch.where(self.to_side[pid] & self.to_has_below[pid],
                                  ((along - self.to_below[pid]).clamp(min=0) / 0.2) ** 2, 0.0)
        part = torch.where(mask.any(2), part, torch.full_like(part, 4.0))
        touch = (part * self.to_valid[pid]).sum(1)
        rel = torch.einsum('nvi,ni->nv', verts - self.sp_point[pid][:, None], self.sp_axis[pid])
        in_group = lambda group: group[pid][:, finger_of.clamp(min=0)] & (finger_of >= 0)
        side_a = masked_median(rel, in_group(self.sp_a) & touching_v)
        side_b = masked_median(rel, in_group(self.sp_b) & touching_v)
        missing = torch.isnan(side_a) | torch.isnan(side_b)
        split = torch.where(missing, torch.full_like(side_a, 4.0), ((side_a * side_b + 0.05).clamp(min=0) / 0.2) ** 2)
        terms['touch'] = touch + torch.where(self.sp_on[pid], split, zeros)

        hand_point = torch.einsum('nij,npj->npi', rotation, self.pin_obj[pid] - anchor[:, None]) + position[:, None]
        d = (hand_point - self.pin_hand[pid]).norm(dim=-1)
        terms['pins'] = ((((d - self.pin_radius[pid]).clamp(min=0) / 0.5) ** 2) * self.pin_valid[pid]).sum(1)

        d = (verts[:, None] - self.kf_point[pid][:, :, None]).norm(dim=-1)
        inside_zone = (self.kf_radius[pid][:, :, None] - d).clamp(min=0) ** 2
        terms['keep_free'] = 2.0 * (inside_zone.sum(2) * self.kf_valid[pid]).sum(1)

        thumb_v = (finger_of == 0)[None] & touching_v
        other_v = (self.palm_mask[None] | (contact[:, finger_of.clamp(min=0)] & (finger_of >= 1)[None])) & touching_v
        nt = (normal * thumb_v[..., None]).sum(1)
        no = (normal * other_v[..., None]).sum(1)
        nt = nt / nt.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        no = no / no.norm(dim=-1, keepdim=True).clamp(min=1e-12)
        part = (((nt * no).sum(-1) + 0.2).clamp(min=0) / 0.3) ** 2
        part = torch.where(thumb_v.any(1) & other_v.any(1), part, torch.full_like(part, 4.0))
        terms['opposition'] = torch.where(self.opposition[pid], part, zeros)

        c = curls[:, 1:]
        t = ((((c[:, :3] - c[:, 1:]) / 0.25) ** 2) * self.neighbours[pid]).sum(1)
        t = t + (x[:, 6:9].norm(dim=-1) - 0.7).clamp(min=0) ** 2 * 10
        t = t + (((bias.abs() - 0.6).clamp(min=0) / 0.1) ** 2).sum(1)
        dvec = _frik_bends(pos, mats, self.z_axis, self.xy_only) - self.prior_mean[pid]
        terms['prior'] = self.prior_weight[pid] * torch.einsum('ni,nij,nj->n', dvec, self.prior_prec[pid], dvec) / self.prior_count[pid]
        over = torch.where(self.wrap[pid][:, None], ((c - 1.0).clamp(min=0) / 0.1) ** 2, ((c - 1.05).clamp(min=0) / 0.15) ** 2)
        t = t + (over * contact[:, 1:]).sum(1)
        t = t + torch.where(self.thumb_curl_limit[pid], ((curls[:, 0] - 0.85).clamp(min=0) / 0.1) ** 2, zeros)
        t = t + ((x[:, 3:6].norm(dim=-1) - self.anchor_range[pid]).clamp(min=0) / 0.5) ** 2
        terms['natural'] = t

        total = sum(terms.values())
        return total.double(), {k: v.double() for k, v in terms.items()}


def _scatter_min(values, index, size):
    """Per-row minimum of values grouped by index (groups without members stay 9.0, as on the CPU)."""
    out = torch.full((len(values), size), 9.0, device=values.device, dtype=values.dtype)
    return out.scatter_reduce(1, index, values, reduce='amin', include_self=True)


class _SpecHolder:
    """GraspModel._initial_rotation reads only .spec."""

    def __init__(self, spec):
        self.spec = spec


def _rotate(q, v):
    u = q[..., :3]
    w = q[..., 3:]
    t = 2 * torch.cross(u, v, dim=-1)
    return v + w * t + torch.cross(u, t, dim=-1)


def _closest_on_triangles(p, tri):
    """Closest point on each point's own triangle (Ericson; same regions as fastgeo)."""
    a, b, c = tri[..., 0, :], tri[..., 1, :], tri[..., 2, :]
    ab, ac = b - a, c - a
    dot = lambda u, v: (u * v).sum(-1)
    ap, bp, cp = p - a, p - b, p - c
    d1, d2, d3, d4, d5, d6 = dot(ab, ap), dot(ac, ap), dot(ab, bp), dot(ac, bp), dot(ab, cp), dot(ac, cp)
    va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
    safe = lambda x: torch.where(x.abs() < 1e-20, torch.full_like(x, 1e-20), x)
    den = safe(va + vb + vc)
    s, t = vb / den, vc / den
    r6 = (va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0)
    w6 = (d4 - d3) / safe((d4 - d3) + (d5 - d6))
    s, t = torch.where(r6, 1 - w6, s), torch.where(r6, w6, t)
    r5 = (vb <= 0) & (d2 >= 0) & (d6 <= 0)
    s, t = torch.where(r5, torch.zeros_like(s), s), torch.where(r5, d2 / safe(d2 - d6), t)
    r4 = (d6 >= 0) & (d5 <= d6)
    s, t = torch.where(r4, torch.zeros_like(s), s), torch.where(r4, torch.ones_like(t), t)
    r3 = (vc <= 0) & (d1 >= 0) & (d3 <= 0)
    s, t = torch.where(r3, d1 / safe(d1 - d3), s), torch.where(r3, torch.zeros_like(t), t)
    r2 = (d3 >= 0) & (d4 <= d3)
    s, t = torch.where(r2, torch.ones_like(s), s), torch.where(r2, torch.zeros_like(t), t)
    r1 = (d1 <= 0) & (d2 <= 0)
    s, t = torch.where(r1, torch.zeros_like(s), s), torch.where(r1, torch.zeros_like(t), t)
    return a + ab * s[..., None] + ac * t[..., None]


def _frik_bends(pos, mats, z, xy_only):
    """prior.frik_bends for a batch: knuckle/middle/tip bends of index..pinky in degrees."""
    out = []
    for f in range(1, 5):
        meta = pos[:, f * 3] * xy_only
        dirs = [meta / meta.norm(dim=-1, keepdim=True)] + [mats[:, f * 3 + k, :, 0] for k in range(3)]
        for k in range(3):
            a, b = dirs[k], dirs[k + 1]
            out.append(-torch.rad2deg(torch.atan2((torch.cross(a, b, dim=-1) * z).sum(-1), (a * b).sum(-1))))
    return torch.stack(out, 1)
