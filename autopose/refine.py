"""Retry generated specs whose search failed with the next template stage.

A generated spec is a guess from the mesh's name and shape; when its best pose
still has a high energy (a wrong handle, an impossible axis), the name-free
shape template and then palm support are tried. A retry is kept only if it
lowers the worst-hand energy; otherwise the original spec and results return.

    python -m autopose.refine --hands right left [--threshold 5]
"""
import argparse
import json

from . import assets, autospec
from .run import AUTO_SPECS, result_path, search

LAST_STAGE = 2


def _worst(spec_id, hands):
    energies = [json.loads(result_path(spec_id, h).read_text())['energy'] for h in hands if result_path(spec_id, h).exists()]
    return max(energies) if len(energies) == len(hands) else None


def refine(hands, threshold=5.0, restarts=12, iterations=150, log=print):
    candidates = []
    for path in sorted(AUTO_SPECS.glob('*.json')):
        worst = _worst(path.stem, hands)
        if worst is not None and worst > threshold and json.loads(path.read_text()).get('stage', 0) < LAST_STAGE:
            candidates.append(path.stem)
    log(f'{len(candidates)} specs above energy {threshold}')
    for spec_id in candidates:
        path = AUTO_SPECS / f'{spec_id}.json'
        original = path.read_text()
        spec = json.loads(original)
        before = _worst(spec_id, hands)
        saved = {h: result_path(spec_id, h).read_text() for h in hands}
        triangles, _ = assets.load(spec_id)
        stage = spec.get('stage', 0)
        while stage < LAST_STAGE:
            stage += 1
            retry = autospec.generate(spec_id, spec['name'], triangles, stage)
            if retry['grip'] == spec['grip'] and stage < LAST_STAGE:
                continue                                        # same template again; go straight to the next stage
            path.write_text(json.dumps(retry, indent=2), encoding='utf-8')
            search([spec_id], hands, restarts, iterations, force=True, log=lambda m: None)
            after = _worst(spec_id, hands)
            if after is not None and after < before:
                log(f'{spec_id} {spec["name"]}: {spec["grip"]} {before:.1f} -> {retry["grip"]} {after:.1f}')
                break
            path.write_text(original, encoding='utf-8')
            for h, text in saved.items():
                result_path(spec_id, h).write_text(text, encoding='utf-8')
        else:
            log(f'{spec_id} {spec["name"]}: kept {spec["grip"]} {before:.1f}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--hands', nargs='+', default=['right', 'left'])
    parser.add_argument('--threshold', type=float, default=5.0)
    args = parser.parse_args()
    refine(args.hands, args.threshold, log=lambda m: print(m, flush=True))


if __name__ == '__main__':
    main()
