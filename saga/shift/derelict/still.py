"""still.py D7:14.9 [W]: one frame at full size -> out/shift/wip/derelict/still_D7_14.9_1920.png, with the seconds it took"""
import sys, pathlib, time
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent)]
import film
q = sys.argv[1]; W = int(sys.argv[2]) if len(sys.argv) > 2 else 1920; i, t = q.split(':'); getattr(film, i)(0., 320, 180); a = time.time(); im = getattr(film, i)(round(float(t) * 24) / 24, W, W * 9 // 16); b = time.time() - a
print(film.save(film.WIP / f'derelict/still_{i}_{t}_{W}.png', im), '%.1f s' % b, 'black %.0f%%' % ((im.max(2) < 30).mean() * 100))
