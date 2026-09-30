"""ROCK vanilla grab catalog: eligible non-weapon forms grouped by the mesh they share.

Mirrors Offset Maker's CATALOG_TARGETS rule: eligible group members that are not
WEAP records and not routed to the gun/melee weapon-grip pipeline. Forms that
share a model share one search (the mesh is identical); each form still gets
its own draft.
"""
import json
import re
from collections import OrderedDict

from .config import CATALOG_PATH, DATA, OFFSET_MAKER

LOCKS_PATH = CATALOG_PATH.parent / 'locked-poses.md'


def targets():
    catalog = json.loads(CATALOG_PATH.read_text(encoding='utf-8'))
    items = {item['form_id']: item for item in catalog['items']}
    groups = OrderedDict()
    for group in catalog['groups']:
        for form_id in group.get('eligible_member_ids', []):
            item = items.get(form_id)
            if not item or item.get('record_type') == 'WEAP':
                continue
            if 'gun_or_melee_separate_weapon_grip_pipeline' in item.get('notes', []):
                continue
            groups.setdefault(item['group_model'].casefold(), []).append(item)
    return groups


def protected():
    """(form_id, hand) pairs autopose must never overwrite."""
    rules = json.loads((OFFSET_MAKER / 'mcp' / 'authoring_rules.json').read_text(encoding='utf-8'))
    out = set()
    for entry in rules['current_user_authorized_batch'].get('protected_drafts', []):
        for hand in entry['hands']:
            out.add((entry['form_id'], hand))
    return out


def locked():
    """(spec id, hand) pairs of every row in locked-poses.md: the owner's poses and the objects
    sharing an approved fix. A row whose third column is 'right' or 'left' locks that hand only;
    any other row locks both. Ids are mapped to their mesh's representative spec."""
    spec_map = json.loads((DATA / 'spec_map.json').read_text(encoding='utf-8'))
    out = set()
    for form_id, third in re.findall(r'^\| ([0-9A-F]{8}) \|[^|]*\|([^|]*)\|', LOCKS_PATH.read_text(encoding='utf-8'), re.M):
        hands = [third.strip()] if third.strip() in ('right', 'left') else ['right', 'left']
        out |= {(spec_map.get(form_id, form_id), hand) for hand in hands}
    return out


def unlocked(spec_ids, hands, unlock=False, log=print):
    """(spec_ids, hands) pairs to search, without locked ones unless unlock."""
    pairs = [(s, h) for s in spec_ids for h in hands]
    if unlock:
        return pairs
    lock = locked()
    skipped = [f'{s}.{h}' for s, h in pairs if (s, h) in lock]
    if skipped:
        log(f'skipping {len(skipped)} locked poses (locked-poses.md): {" ".join(skipped[:10])}{" ..." if len(skipped) > 10 else ""}')
    return [p for p in pairs if p not in lock]
