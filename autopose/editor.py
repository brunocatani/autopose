"""Named-pipe client for the running Offset Maker editor (same protocol as its MCP server)."""
import json

from .config import PIPE_NAME

_PIPE = '\\\\.\\pipe\\' + PIPE_NAME


class EditorError(RuntimeError):
    pass


def call(method, params=None, expected_revision=None):
    request = {'method': method, 'params': params or {}}
    if expected_revision is not None:
        request['expectedRevision'] = expected_revision
    with open(_PIPE, 'r+b', buffering=0) as pipe:
        pipe.write(json.dumps(request, allow_nan=False).encode() + b'\n')
        buffer = bytearray()
        while not buffer.endswith(b'\n'):
            part = pipe.read(65536)
            if not part:
                raise EditorError('Editor disconnected before completing ' + method)
            buffer.extend(part)
    result = json.loads(buffer)
    if not result.get('ok'):
        raise EditorError(result.get('error', 'Editor rejected ' + method))
    return result


def revision():
    return call('status')['revision']


def edit(method, params):
    """Run a revision-checked edit against the current document."""
    return call(method, params, revision())
