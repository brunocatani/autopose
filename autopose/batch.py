"""Push search results into every catalog form's Offset Maker project.

Each form uses its mesh's spec (data/spec_map.json from autospec). Resumable:
data/pushed.json records the result file time each form/hand was pushed from, so
only newer search results are pushed again; protected and owner-reviewed poses
are skipped, and one failing form never stops the batch.
"""
import json
import time

from . import catalog, editor
from .config import DATA
from .run import push, result_path

LEDGER = DATA / 'pushed.json'
FAILURES = DATA / 'push_failures.json'
LAST_PUSH = DATA / 'pushed_last.json'      # forms changed by the latest run, for export stage --changed


def _load(path, default):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def push_catalog(hands=('right', 'left'), approve=False, log=print):
    spec_map = _load(DATA / 'spec_map.json', None)
    if spec_map is None:
        raise SystemExit('run python -m autopose.autospec first')
    done = _load(LEDGER, {})
    if isinstance(done, list):                        # first ledger format: pushed before it was written
        done = dict.fromkeys(done, LEDGER.stat().st_mtime)
    failures = _load(FAILURES, {})
    protected = catalog.protected()
    forms = [i['form_id'] for items in catalog.targets().values() for i in items]
    started, pushed, changed = time.time(), 0, set()
    for n, form_id in enumerate(forms, 1):
        spec_id = spec_map.get(form_id)
        for hand in hands:
            key = f'{form_id}.{hand}'
            if (form_id, hand) in protected:
                continue
            if spec_id is None or not result_path(spec_id, hand).exists():
                failures[key] = 'no search result'
                continue
            stamp = result_path(spec_id, hand).stat().st_mtime
            if done.get(key, -1.0) >= stamp:
                continue
            try:
                push(form_id, hand, spec_id=spec_id, approve=approve)
                done[key] = stamp
                changed.add(form_id)
                failures.pop(key, None)
                pushed += 1
            except editor.EditorError as error:
                failures[key] = str(error)
                if editor.call('status').get('dirty'):
                    # Never carry a half-written pose into the next item.
                    raise SystemExit(f'{key}: editor left dirty after failure ({error}); stopping')
        if n % 25 == 0 or n == len(forms):
            LEDGER.write_text(json.dumps(done, sort_keys=True), encoding='utf-8')
            FAILURES.write_text(json.dumps(failures, indent=1), encoding='utf-8')
            log(f'{n}/{len(forms)} forms, pushed {pushed}, failures {len(failures)} ({time.time() - started:.0f}s)')
    LEDGER.write_text(json.dumps(done, sort_keys=True), encoding='utf-8')
    FAILURES.write_text(json.dumps(failures, indent=1), encoding='utf-8')
    LAST_PUSH.write_text(json.dumps(sorted(changed)), encoding='utf-8')
    return pushed, failures
