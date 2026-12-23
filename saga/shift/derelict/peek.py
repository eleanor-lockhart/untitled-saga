"""Any frames of my shots on one sheet, in one process: peek.py D4:1.0 D4:2.4 D7:9.1 [--w 640] [--cols 3] [--o name] -> out/shift/wip/derelict/<name>.png"""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
import film, render, time
a = sys.argv[1:]; opt = lambda k, d: a[a.index(k) + 1] if k in a else d; w = int(opt('--w', 640)); c = int(opt('--cols', 3)); n = opt('--o', 'peek'); fr = [q for q in a if ':' in q]; ims = []; ms = []
for q in fr:
    i, t = q.split(':'); t = float(t); j = round(t * 24); t0 = time.time(); im = getattr(film, i)(j / 24, w, w * 9 // 16); ims.append(im); ms.append(f'{i} {j / 24:.2f} s #{j}  {time.time() - t0:.1f}s  black {(im.max(2) < 30).mean() * 100:.0f}%')
print(render.sheet(ims, ms, c, film.WIP / f'derelict/{n}.png')); print('\n'.join(ms))
