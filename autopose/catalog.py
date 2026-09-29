"""ROCK vanilla grab catalog: eligible non-weapon forms grouped by the mesh they share.

Mirrors Offset Maker's CATALOG_TARGETS rule: eligible group members that are not
WEAP records and not routed to the gun/melee weapon-grip pipeline. Forms that
share a model share one search (the mesh is identical); each form still gets
its own draft.
"""
import json
from collections import OrderedDict

from .config import CATALOG_PATH, OFFSET_MAKER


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
