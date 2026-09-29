"""Load third-party pickles without allowing code execution.

A pickle can only run code by resolving a global (module.name) and calling it.
This unpickler resolves exactly the numpy array-reconstruction globals that
plain numpy data needs and rejects everything else, following the "Restricting
Globals" guidance in the Python pickle documentation.
"""
import io
import pickle
import pickletools

import numpy as np

_ALLOWED = {
    ('numpy.core.multiarray', '_reconstruct'): np.core.multiarray._reconstruct,
    ('numpy._core.multiarray', '_reconstruct'): np.core.multiarray._reconstruct,
    ('numpy', 'ndarray'): np.ndarray,
    ('numpy', 'dtype'): np.dtype,
}


class _NumpyOnly(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            return _ALLOWED[(module, name)]
        except KeyError:
            raise pickle.UnpicklingError(f'blocked global {module}.{name}') from None


def referenced_globals(data):
    """Static scan (no execution) of the globals a pickle would resolve."""
    found, strings = set(), []
    for op, arg, _ in pickletools.genops(data):
        if op.name in ('SHORT_BINUNICODE', 'BINUNICODE', 'UNICODE', 'SHORT_BINSTRING', 'BINSTRING'):
            strings.append(arg)
        elif op.name == 'GLOBAL':
            found.add(tuple(arg.split(' ', 1)))
        elif op.name == 'STACK_GLOBAL':
            found.add(tuple(strings[-2:]))
    return found


def load(path):
    data = path.read_bytes() if hasattr(path, 'read_bytes') else open(path, 'rb').read()
    return _NumpyOnly(io.BytesIO(data), encoding='latin1').load()
