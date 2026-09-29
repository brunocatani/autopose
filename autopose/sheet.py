"""Contact sheets of pushed drafts for review.

    python -m autopose.sheet 0001F90A 000211C4 --views iso side
    python -m autopose.sheet --all

Pushes each result into the running editor (as a needs_review draft), crops
the renders around the hand and tiles them with captions into data/sheets/.
"""
import argparse
import json
import time

from PIL import Image, ImageDraw

from .config import DATA
from .run import RESULTS, VIEWS, push

SHEETS = DATA / 'sheets'
CROP = (330, 280, 1130, 980)
TILE = 360


def build(form_ids, views, name, hand='right'):
    rows = []
    for form_id in form_ids:
        result = json.loads((RESULTS / f'{form_id}.{hand}.json').read_text(encoding='utf-8'))
        paths = dict(zip(VIEWS, push(form_id, hand)))
        caption = f"{form_id} {hand} {result['name']}  E={result['energy']:.2f}  curls={[round(c, 2) for c in result['curls']]}"
        rows.append((caption, [paths[v] for v in views]))
    width = TILE * len(views)
    sheet = Image.new('RGB', (width, len(rows) * (TILE + 22)), (30, 30, 30))
    draw = ImageDraw.Draw(sheet)
    for r, (caption, paths) in enumerate(rows):
        y = r * (TILE + 22)
        draw.text((6, y + 4), caption, fill=(230, 230, 230))
        for c, path in enumerate(paths):
            tile = Image.open(path).convert('RGB').crop(CROP).resize((TILE, int(TILE * (CROP[3] - CROP[1]) / (CROP[2] - CROP[0]))))
            sheet.paste(tile, (c * TILE, y + 22))
    SHEETS.mkdir(parents=True, exist_ok=True)
    out = SHEETS / f'{name}.png'
    sheet.save(out)
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('form_ids', nargs='*')
    parser.add_argument('--all', action='store_true')
    parser.add_argument('--views', nargs='+', default=['iso', 'side', 'palm'])
    parser.add_argument('--per-sheet', type=int, default=4)
    parser.add_argument('--hand', default='right', choices=('right', 'left'))
    args = parser.parse_args()
    ids = sorted({p.name.split('.')[0] for p in RESULTS.glob(f'*.{args.hand}.json')}) if args.all else args.form_ids
    stamp = time.strftime('%H%M%S')
    for i in range(0, len(ids), args.per_sheet):
        print(build(ids[i:i + args.per_sheet], args.views, f'sheet_{stamp}_{args.hand}_{i // args.per_sheet:02d}', args.hand))


if __name__ == '__main__':
    main()
