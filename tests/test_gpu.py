"""GPU scoring must agree with the CPU reference (grasp.GraspModel.evaluate).

Runs only where CUDA is available (the docker/gpu.ps1 container). Random
parameter vectors around each spec's placement are scored both ways, with all
benchmark pairs of a hand in one multi-pair call; float32 geometry allows
small differences, so agreement is judged per pair on the median and on the
share of close samples.
"""
import unittest
from pathlib import Path

import numpy as np

try:
    import torch
    CUDA = torch.cuda.is_available()
except ImportError:
    CUDA = False

ROOT = Path(__file__).resolve().parents[1]
SPECS = ['0001F90A', '000211C4', '00140D99', '00059B14', '0003D3A5', '00059A80']
SAMPLES = 32


@unittest.skipUnless(CUDA, 'needs CUDA')
class GpuAgreementTest(unittest.TestCase):
    def test_energy_matches_cpu(self):
        from autopose import assets
        from autopose.gpu.model import MultiGraspModel
        from autopose.grasp import GraspModel, Spec
        rng = np.random.default_rng(3)
        for hand in ('right', 'left'):
            cpus, xs = [], []
            for spec_id in SPECS:
                spec = Spec.load(ROOT / 'specs' / f'{spec_id}.json', hand)
                triangles, _ = assets.load(spec_id)
                cpus.append((spec_id, GraspModel(triangles, spec)))
                xs.append(np.concatenate([rng.normal(0, 0.25, (SAMPLES, 3)), rng.normal(0, 0.6, (SAMPLES, 3)),
                                          rng.normal(0, 0.15, (SAMPLES, 3)), rng.normal(0, 0.1, (SAMPLES, 5))], 1))
            gpu = MultiGraspModel([(cpu.mesh, cpu.spec) for _, cpu in cpus])
            ours = gpu.evaluate(np.concatenate(xs), [SAMPLES] * len(xs))[0].cpu().numpy().reshape(len(xs), SAMPLES)
            for (spec_id, cpu), x, got in zip(cpus, xs, ours):
                ref = np.array([cpu.evaluate(v) for v in x])
                rel = np.abs(got - ref) / np.maximum(1.0, np.abs(ref))
                with self.subTest(spec=spec_id, hand=hand):
                    self.assertLess(float(np.median(rel)), 0.01)
                    self.assertGreater(float((rel < 0.05).mean()), 0.9)


if __name__ == '__main__':
    unittest.main()
