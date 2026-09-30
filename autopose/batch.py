"""Batch-approve search results into every catalog form's Offset Maker project.

Each form uses its mesh's spec (data/spec_map.json from autospec). The editor's
apply_batch command writes the projects and ROCK exports directly, without loading
meshes or rendering review views: these poses carry the owner's blanket approval
(2026-09-29), and the editor replaces a hand only when its note shows autopose wrote
it, so reviewed, imported and in-game poses stay. data/pushed.json records the result file time each form/hand was pushed
from, so only newer search results are sent; protected drafts are never sent.
"""
import json
import time

from . import catalog, editor
from .config import DATA
from .run import AUTOPOSE_APPROVAL, AUTOPOSE_DRAFT, approval_note, editor_placement, result_path

LEDGER = DATA / 'pushed.json'
FAILURES = DATA / 'push_failures.json'
CHUNK = 400                                   # stays well under the editor's 4 MB request limit


def _load(path, default):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else default


def push_catalog(hands=('right', 'left'), log=print):
    spec_map = _load(DATA / 'spec_map.json', None)
    if spec_map is None:
        raise SystemExit('run python -m autopose.autospec first')
    done = _load(LEDGER, {})
    failures = _load(FAILURES, {})
    protected = catalog.protected()
    pending = []
    for items in catalog.targets().values():
        for item in items:
            form_id = item['form_id']
            spec_id = spec_map.get(form_id)
            for hand in hands:
                key = f'{form_id}.{hand}'
                if (form_id, hand) in protected:
                    continue
                if spec_id is None or not result_path(spec_id, hand).exists():
                    failures[key] = 'no search result'
                    continue
                stamp = result_path(spec_id, hand).stat().st_mtime
                if done.get(key, -1.0) < stamp:
                    pending.append((key, form_id, hand, spec_id, stamp))
    started, applied, exported = time.time(), 0, 0
    for start in range(0, len(pending), CHUNK):
        chunk = pending[start:start + CHUNK]
        batch = []
        for key, form_id, hand, spec_id, _ in chunk:
            result = json.loads(result_path(spec_id, hand).read_text(encoding='utf-8'))
            translate, rotation = editor_placement(result)
            batch.append({'id': form_id, 'hand': hand, 'translate': translate, 'rotation': rotation,
                          'joints': result['joints'], 'note': approval_note(result)})
        reply = editor.call('apply_batch', {'items': batch, 'approvalPrefix': AUTOPOSE_APPROVAL,
                                            'ownedNotePrefixes': [AUTOPOSE_DRAFT], 'export': True})
        skipped = reply['skipped']
        for key, *_, stamp in chunk:
            if key.upper() in {k.upper() for k in skipped}:
                continue
            done[key] = stamp
            failures.pop(key, None)
        for key, reason in skipped.items():
            failures[key] = reason
        applied, exported = applied + reply['applied'], exported + reply['exported']
        LEDGER.write_text(json.dumps(done, sort_keys=True), encoding='utf-8')
        FAILURES.write_text(json.dumps(failures, indent=1), encoding='utf-8')
        log(f'{start + len(chunk)}/{len(pending)} poses, applied {applied}, exports {exported}, '
            f'failures {len(failures)} ({time.time() - started:.0f}s)')
    return applied, failures
