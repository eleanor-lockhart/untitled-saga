"""crop.py NAME x y w h k cols D4:1.9 D4:5 ...: one piece of several frames at 1280, enlarged k times"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
import film, cv2, numpy as np
n, x, y, w, h, k, c = sys.argv[1], *(int(q) for q in sys.argv[2:8]); out = []
for q in sys.argv[8:]: i, t = q.split(':'); im = getattr(film, i)(round(float(t) * 24) / 24, 1280, 720)[y:y + h, x:x + w]; im = cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_NEAREST); cv2.putText(im, q, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, .5, (230, 120, 120), 1, cv2.LINE_AA); out.append(im)
out += [out[0] * 0] * (-len(out) % c); print(film.save(film.WIP / f'derelict/{n}.png', np.vstack([np.hstack(out[r:r + c]) for r in range(0, len(out), c)])))
