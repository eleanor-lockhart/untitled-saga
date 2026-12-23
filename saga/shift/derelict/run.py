"""run.py D4 2.0 24 x y w h [scale] [cols] [every] [name]: consecutive frames at 1280, one piece of the picture"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
import film, cv2, numpy as np
a = sys.argv[1:]; i, t, n, x, y, w, h = a[0], float(a[1]), int(a[2]), *(int(q) for q in a[3:7]); k = float(a[7]) if len(a) > 7 else 1.; c = int(a[8]) if len(a) > 8 else 6; ev = int(a[9]) if len(a) > 9 else 1; name = a[10] if len(a) > 10 else 'run'; out = []; f0 = round(t * 24)
for j in range(n): f = f0 + j * ev; im = getattr(film, i)(f / 24, 1280, 720)[y:y + h, x:x + w]; im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_NEAREST); cv2.putText(im, f'{f / 24:.2f}', (5, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 120, 120), 1, cv2.LINE_AA); out.append(im)
out += [out[0] * 0] * (-len(out) % c); print(film.save(film.WIP / f'derelict/{name}.png', np.vstack([np.hstack(out[r:r + c]) for r in range(0, len(out), c)])))
