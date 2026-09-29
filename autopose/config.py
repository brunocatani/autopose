import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
# The GPU container mounts these elsewhere (docker/Dockerfile sets the variables).
OFFSET_MAKER = Path(os.environ.get('AUTOPOSE_OFFSET_MAKER', 'F:/fo4dev/personal_devtools/offset_maker'))
RIG_PATH = OFFSET_MAKER / 'local' / 'frik-rig.json'
CATALOG_PATH = Path(os.environ.get('AUTOPOSE_CATALOG',
                                   'F:/fo4dev/PROJECT_ROCK_V2/Docs/ROCK/docs/vanilla-grab-catalog/catalog.json'))
PIPE_NAME = 'OffsetMaker.local'
