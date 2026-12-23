"""The director's eye: sheets from the blocks.  look.py ID [ID ...] [--n 8] [--w 480] -> scratch sheet, one row (or two) a shot"""
import sys, pathlib, cv2, numpy as np
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE / 'common')]
import clock
OUT = HERE.parents[1] / 'out/shift'; a = sys.argv[1:]
def opt(n, d): return a[a.index(n) + 1] if n in a else d
n, w, out = int(opt('--n', 8)), int(opt('--w', 480)), opt('--out', str(OUT / 'wip/look.png')); cols = int(opt('--cols', 4)); h = w * 9 // 16; ids = [x for x in a if x in clock.ID]; rows = []
for i in ids:
    c = cv2.VideoCapture(str(OUT / f'block/{i}.mp4')); N = int(c.get(7)); cells = []
    for k in range(n):
        j = round((k + .5) / n * N) if '--mid' in a else round(k * (N - 1) / (n - 1)); c.set(1, j); ok, x = c.read(); x = cv2.resize(x, (w, h), interpolation=cv2.INTER_AREA) if ok else np.zeros((h, w, 3), np.uint8)
        b = np.full((16, w, 3), 236, np.uint8); cv2.putText(b, f'{i} {j / 24:.2f}s', (4, 12), cv2.FONT_HERSHEY_SIMPLEX, .4, (20, 20, 20), 1, cv2.LINE_AA); cells.append(np.vstack([b, x]))
    while len(cells) % cols: cells.append(np.full_like(cells[0], 236))
    rows += [np.hstack(cells[k:k + cols]) for k in range(0, len(cells), cols)]
cv2.imwrite(out, np.vstack(rows)); print(out, np.vstack(rows).shape)
