"""Export approved catalog poses from Offset Maker and install them as ROCK saved grab offsets.

    python -m autopose.export stage      # Offset Maker export_both per form -> offset_maker/exports
    python -m autopose.export install    # copy staged files into ROCK's SavedGrabOffsets folder

A form is staged only when both hands are offline_reviewed or are owner-protected
drafts, so empty or unfinished documents never reach the game. Install replaces
only files it installed itself and that are unchanged since (data/installed.json
keeps their hashes); poses saved in game and other files are never touched.
Resumable: staging skips forms whose export already exists unless --force.
"""
import argparse
import ctypes
import hashlib
import json
import shutil
import time
from ctypes import wintypes
from pathlib import Path

from . import catalog, editor
from .config import DATA, OFFSET_MAKER

STAGING = OFFSET_MAKER / 'exports'
MANIFEST = DATA / 'installed.json'
READY_STATES = ('offline_reviewed',)


def rock_offsets_dir():
    """Documents\\My Games\\Fallout4VR\\Mods_Config\\ROCK\\SavedGrabOffsets via the Documents known folder."""
    buffer = ctypes.create_unicode_buffer(wintypes.MAX_PATH)
    ctypes.windll.shell32.SHGetFolderPathW(None, 5, None, 0, buffer)                   # CSIDL_PERSONAL
    return Path(buffer.value) / 'My Games' / 'Fallout4VR' / 'Mods_Config' / 'ROCK' / 'SavedGrabOffsets'


VIEWS = ('palm', 'back', 'side', 'opposite_side', 'iso', 'iso_reverse')


def _hand_ready(form_id, hand, protected):
    """Approved, or an owner-protected draft that the blanket approval covers: that draft is
    review-approved as it stands (six fresh renders, no pose change) so the editor can export it."""
    editor.edit('select_hand', {'hand': hand})
    if editor.call('status')['review'] in READY_STATES:
        return True
    if (form_id, hand) not in protected:
        return False
    for view in VIEWS:
        editor.call('render', {'view': view, 'zoom': 1.4})
    editor.edit('set_review_state', {'state': 'offline_reviewed', 'note':
        'Owner-liked draft, unchanged; approved under the owner blanket approval of 2026-09-29.'})
    editor.call('save')
    return True


def stage(force=False, log=print):
    protected = catalog.protected()
    forms = [(i['form_id'], i.get('plugin', 'Fallout4.esm')) for items in catalog.targets().values() for i in items]
    skipped, staged, started = {}, 0, time.time()
    for n, (form_id, plugin) in enumerate(forms, 1):
        target = STAGING / f'{plugin}_{form_id}.json'
        if target.exists() and not force:
            continue
        if editor.call('status')['dirty']:
            raise SystemExit('Offset Maker has unsaved edits; refusing to switch items')
        editor.call('open_item', {'id': form_id})
        if not all(_hand_ready(form_id, h, protected) for h in ('right', 'left')):
            skipped[form_id] = 'not every hand approved'
            editor.call('save')
            continue
        try:
            editor.edit('export_both', {})
        except editor.EditorError as error:                      # one form must not stop the batch
            skipped[form_id] = str(error)
            continue
        staged += 1
        if n % 100 == 0:
            log(f'{n}/{len(forms)} forms, staged {staged}, skipped {len(skipped)} ({time.time() - started:.0f}s)')
    (DATA / 'export_skipped.json').write_text(json.dumps(skipped, indent=1), encoding='utf-8')
    log(f'done: staged {staged}, skipped {len(skipped)}')


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def install(log=print):
    """Copy staged exports into ROCK's folder. A file is replaced only while it still holds exactly
    what autopose installed (data/installed.json keeps its hash); a file changed since, such as a
    pose the owner saved in game, and any file autopose never installed, is left alone."""
    target = rock_offsets_dir()
    target.mkdir(parents=True, exist_ok=True)
    wanted = {f'{i.get("plugin", "Fallout4.esm")}_{i["form_id"]}.json'
              for items in catalog.targets().values() for i in items}
    ours = json.loads(MANIFEST.read_text(encoding='utf-8')) if MANIFEST.exists() else {}
    if isinstance(ours, list):                          # first manifest: names of the 2026-09-30 install
        ours = {name: _digest(STAGING / name) for name in ours if (STAGING / name).exists()}
    copied, kept, changed = 0, 0, []
    for source in sorted(STAGING.glob('*.json')):
        if source.name not in wanted:
            continue
        destination = target / source.name
        if destination.exists():
            if source.name not in ours:
                kept += 1
                continue
            if _digest(destination) != ours[source.name]:
                changed.append(source.name)
                ours.pop(source.name)                   # changed outside autopose: no longer ours
                continue
        json.loads(source.read_text(encoding='utf-8'))                      # never install a malformed file
        shutil.copy2(source, destination)
        ours[source.name] = _digest(destination)
        copied += 1
    MANIFEST.write_text(json.dumps(ours, indent=0, sort_keys=True), encoding='utf-8')
    log(f'installed {copied} into {target}; kept {kept} files autopose did not install')
    if changed:
        log(f'kept {len(changed)} files changed since autopose installed them: {", ".join(changed)}')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('command', choices=('stage', 'install'))
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    log = lambda m: print(m, flush=True)
    install(log) if args.command == 'install' else stage(args.force, log)


if __name__ == '__main__':
    main()
