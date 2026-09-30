"""GPU grasp search: waves of mesh/hand pairs advance together, one batched scoring call per
generation for every restart of every pair in the wave. Same starts, CMA-ES and result
files as run.search (CPU), so either path resumes the other's work. CPU workers build the
next wave's meshes (voxel solids) while the GPU runs the current one.

    .\\docker\\gpu.ps1 python -m autopose.gpu.search --all --hands right left [--force]
    .\\docker\\gpu.ps1 python -m autopose.gpu.search 0001F90A --hands left
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import torch

from .. import assets, catalog, run
from ..geometry import Mesh
from ..grasp import GraspModel
from .model import MultiGraspModel

WAVE = 48


class BatchCma:
    """cmaes.minimize split into ask/tell (identical arithmetic and random stream)."""

    def __init__(self, x0, sigma, rng, popsize=None):
        self.rng = rng
        n = self.n = len(x0)
        self.lam = popsize or 4 + int(3 * np.log(n))
        self.mu = self.lam // 2
        w = np.log(self.mu + 0.5) - np.log(np.arange(1, self.mu + 1))
        self.w = w / w.sum()
        self.mueff = 1 / (self.w ** 2).sum()
        self.cc = (4 + self.mueff / n) / (n + 4 + 2 * self.mueff / n)
        self.cs = (self.mueff + 2) / (n + self.mueff + 5)
        self.c1 = 2 / ((n + 1.3) ** 2 + self.mueff)
        self.cmu = min(1 - self.c1, 2 * (self.mueff - 2 + 1 / self.mueff) / ((n + 2) ** 2 + self.mueff))
        self.damps = 1 + 2 * max(0, np.sqrt((self.mueff - 1) / (n + 1)) - 1) + self.cs
        self.chin = np.sqrt(n) * (1 - 1 / (4 * n) + 1 / (21 * n * n))
        self.mean = np.array(x0, float)
        self.scale = np.broadcast_to(np.asarray(sigma, float), (n,)).copy()
        self.sigma_g = 1.0
        self.c = np.eye(n)
        self.pc = np.zeros(n)
        self.ps = np.zeros(n)
        self.gen = 0
        self.best_x, self.best_f = self.mean.copy(), None
        self.done = False

    def ask(self):
        vals, vecs = np.linalg.eigh(self.c)
        self._vals = np.maximum(vals, 1e-20)
        self._vecs = vecs
        bd = vecs * np.sqrt(self._vals)
        z = self.rng.standard_normal((self.lam, self.n))
        self._y = z @ bd.T
        return self.mean + self.sigma_g * self._y * self.scale

    def tell(self, xs, fs):
        order = np.argsort(fs)
        if fs[order[0]] < self.best_f:
            self.best_f, self.best_x = float(fs[order[0]]), xs[order[0]].copy()
        y = self._y
        yw = (self.w[:, None] * y[order[:self.mu]]).sum(0)
        self.mean = self.mean + self.sigma_g * yw * self.scale
        invsqrt = self._vecs @ np.diag(1 / np.sqrt(self._vals)) @ self._vecs.T
        self.ps = (1 - self.cs) * self.ps + np.sqrt(self.cs * (2 - self.cs) * self.mueff) * invsqrt @ yw
        hsig = np.linalg.norm(self.ps) / np.sqrt(1 - (1 - self.cs) ** (2 * (self.gen + 1))) / self.chin < 1.4 + 2 / (self.n + 1)
        self.pc = (1 - self.cc) * self.pc + hsig * np.sqrt(self.cc * (2 - self.cc) * self.mueff) * yw
        yk = y[order[:self.mu]]
        self.c = ((1 - self.c1 - self.cmu) * self.c
                  + self.c1 * (np.outer(self.pc, self.pc) + (1 - hsig) * self.cc * (2 - self.cc) * self.c)
                  + self.cmu * (self.w[:, None] * yk).T @ yk)
        self.sigma_g *= np.exp((self.cs / self.damps) * (np.linalg.norm(self.ps) / self.chin - 1))
        self.gen += 1
        if self.sigma_g * self.scale.max() < 1e-4:
            self.done = True


def _prepare(job):
    """CPU worker: the pair's spec and voxelized mesh."""
    spec_id, hand = job
    triangles, name = assets.load(spec_id)
    return spec_id, hand, run.load_spec(spec_id, hand, triangles), Mesh(triangles), triangles, name


def _starts(restarts, seed):
    runs = []
    for r in range(restarts):
        rng = np.random.default_rng(seed * 1000 + r)
        x0 = np.concatenate([rng.normal(0, 0.25, 3), rng.normal(0, 0.6, 3), rng.normal(0, 0.15, 3), rng.normal(0, 0.1, 5)])
        runs.append(BatchCma(x0, run.SIGMA, rng))
    return runs


def search_wave(prepared, restarts=12, iterations=150, seed=0):
    """Best parameter vector per prepared pair (all of one hand)."""
    model = MultiGraspModel([(mesh, spec) for _, _, spec, mesh, _, _ in prepared])
    runs = [_starts(restarts, seed) for _ in prepared]
    with torch.no_grad():
        first = model.evaluate(np.array([c.mean for pair in runs for c in pair]), [restarts] * len(runs))[0].cpu().numpy()
        for c, f in zip([c for pair in runs for c in pair], first):
            c.best_f = float(f)
        for _ in range(iterations):
            live = [[c for c in pair if not c.done] for pair in runs]
            if not any(live):
                break
            asks = [[c.ask() for c in pair] for pair in live]
            counts = [sum(len(a) for a in pair) for pair in asks]
            flat = [a for pair in asks for a in pair]
            fs = model.evaluate(np.concatenate(flat), counts)[0].cpu().numpy()
            start = 0
            for c, xs in zip([c for pair in live for c in pair], flat):
                c.tell(xs, fs[start:start + len(xs)])
                start += len(xs)
    return [min(pair, key=lambda c: c.best_f).best_x for pair in runs]


def _save(spec_id, hand, spec, mesh, triangles, name, x):
    """run._save with the prepared mesh: the stored energy and details come from the CPU reference."""
    model = GraspModel(triangles, spec, mesh=mesh)
    energy, detail = model.evaluate(x, detail=True)
    result = {'form_id': spec_id, 'hand': hand, 'name': name, 'energy': energy, 'x': x.tolist(),
              'spec': spec.data, **detail}
    run.RESULTS.mkdir(parents=True, exist_ok=True)
    run.result_path(spec_id, hand).write_text(json.dumps(result, indent=1), encoding='utf-8')
    return result


def _existing_energy(spec_id, hand):
    path = run.result_path(spec_id, hand)
    return json.loads(path.read_text(encoding='utf-8'))['energy'] if path.exists() else float('inf')


def search(spec_ids, hands=run.HANDS, restarts=12, iterations=150, seed=0, force=False, workers=8, wave=WAVE,
           keep_better=False, log=print, unlock=False):
    """keep_better: search even where a result exists, but replace it only with a lower energy
    (another seed's restarts for poses stuck in a poor local minimum)."""
    pairs = [(s, h) for s, h in catalog.unlocked(spec_ids, hands, unlock, log)
             if force or keep_better or not run.result_path(s, h).exists()]
    # Similar mesh sizes per wave keep the kernel's per-block work even; one hand per wave.
    size = {s: len(np.load(assets.object_path(s))['triangles']) for s, _ in pairs}
    pairs.sort(key=lambda p: (p[1], size[p[0]]))
    waves = []
    for hand in hands:
        group = [p for p in pairs if p[1] == hand]
        waves += [group[i:i + wave] for i in range(0, len(group), wave)]
    started, done = time.time(), 0
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures = [pool.map(_prepare, w) for w in waves[:1]]
        for k, w in enumerate(waves):
            prepared = list(futures.pop(0))
            if k + 1 < len(waves):
                futures.append(pool.map(_prepare, waves[k + 1]))
            try:
                best = search_wave(prepared, restarts, iterations, seed)
            except Exception as error:                               # one bad wave must not stop the run
                log(f'wave {k + 1}/{len(waves)} failed: {error!r}')
                continue
            for item, x in zip(prepared, best):
                done += 1
                previous = _existing_energy(item[0], item[1]) if keep_better else float('inf')
                model = GraspModel(item[4], item[2], mesh=item[3])
                if keep_better and model.evaluate(x) >= previous:
                    log(f'{item[0]} {item[1]} kept {done}/{len(pairs)} energy {previous:.2f}')
                    continue
                result = _save(*item, x)
                log(f'{item[0]} {item[1]} done {done}/{len(pairs)} energy {result["energy"]:.2f} '
                    f'({time.time() - started:.0f}s)')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('ids', nargs='*')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--hands', nargs='+', default=['right'], choices=run.HANDS)
    parser.add_argument('--restarts', type=int, default=12)
    parser.add_argument('--iterations', type=int, default=150)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--wave', type=int, default=WAVE)
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--force', action='store_true')
    parser.add_argument('--unlock', action='store_true', help='also search specs listed in locked-poses.md')
    parser.add_argument('--keep-better', action='store_true', help='replace a result only with a lower energy')
    args = parser.parse_args()
    ids = args.ids
    if args.all:
        ids = sorted({p.stem for p in run.SPECS.glob('*.json')} | {p.stem for p in run.AUTO_SPECS.glob('*.json')})
    log = lambda m: print(m, flush=True)
    search(ids, args.hands, args.restarts, args.iterations, args.seed, args.force, args.workers, args.wave,
           args.keep_better, log, args.unlock)


if __name__ == '__main__':
    main()
