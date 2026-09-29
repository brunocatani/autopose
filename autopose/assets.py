"""Object meshes exported from the running editor in object-local space.

Opening an item only reads it; nothing here edits or saves a document. The
editor places the object at grab proxy + translate with its stored rotation,
so the harvested hand-space triangles are mapped back to object space.
"""
import json

import numpy as np

from . import editor
from .config import DATA, OFFSET_MAKER
from .rig import quat_to_matrix

OBJECTS = DATA / 'objects'
GRAB_PROXY = np.array([5.630167, -1.25, -0.0218333])


def benchmark_targets():
    rules = json.loads((OFFSET_MAKER / 'mcp' / 'authoring_rules.json').read_text(encoding='utf-8'))
    return rules['current_user_authorized_batch']['benchmark_targets']


def object_path(form_id):
    return OBJECTS / f'{form_id}.npz'


def harvest(form_id, plugin='Fallout4.esm'):
    status = editor.call('status')
    if status['dirty']:
        raise editor.EditorError('Current document has unsaved edits; refusing to switch items')
    editor.call('open_item', {'id': form_id})
    pose = editor.call('get_pose')['right']
    tris = np.array(editor.call('meshes')['objectTriangles'], float)
    after = editor.call('status')
    if after['dirty']:
        raise editor.EditorError(f'{form_id} opened dirty (imported offset?); close the editor without saving')
    r = quat_to_matrix(np.array(pose['rotation'], float))
    scale = float(pose.get('scale', 1.0))
    local = ((tris - GRAB_PROXY - np.array(pose['translate'], float)) @ r) / scale
    OBJECTS.mkdir(parents=True, exist_ok=True)
    np.savez(object_path(form_id), triangles=local.reshape(-1, 3, 3), plugin=plugin, form_id=form_id,
             name=after['name'])
    return local.reshape(-1, 3, 3)


def load(form_id):
    data = np.load(object_path(form_id))
    return data['triangles'], str(data['name'])
