"""Export every catalog mesh (one representative form per model) from the running editor."""
import json
import sys
import time

from autopose import assets, catalog, editor


def main():
    groups = catalog.targets()
    failures = {}
    started = time.time()
    for n, (model, items) in enumerate(groups.items()):
        rep = items[0]['form_id']
        if assets.object_path(rep).exists():
            continue
        try:
            tri = assets.harvest(rep, items[0]['plugin'])
            if len(tri) == 0:
                failures[rep] = 'empty mesh'
        except Exception as error:
            failures[rep] = repr(error)
            if editor.call('status')['dirty']:
                print('editor left dirty; stopping', flush=True)
                break
        if n % 50 == 0:
            print(f'{n}/{len(groups)} ({time.time() - started:.0f}s) failures {len(failures)}', flush=True)
    (assets.OBJECTS.parent / 'harvest_failures.json').write_text(json.dumps(failures, indent=1))
    print('done', len(failures), 'failures', flush=True)


if __name__ == '__main__':
    sys.exit(main())
