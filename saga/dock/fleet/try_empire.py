"""a look at the four machines:  out/dock/slot .venv/bin/python saga/dock/fleet/try_empire.py [W] [which]"""
import sys, pathlib, time
D = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(D), str(D / 'common'), str(D.parent / 'kit'), str(D.parent)]
import crimson, empire as E, numpy as np
from burin import Cam
W = int(sys.argv[1]) if len(sys.argv) > 1 else 960; H = W * 9 // 16; which = sys.argv[2] if len(sys.argv) > 2 else 'abcdef'; o = []; t0 = time.time()
def add(n, im): global t0; E.save(D.parents[1] / f'out/dock/wip/fleet/emp_{n}.png', im); print(n, '%.1f s' % (time.time() - t0), flush=True); t0 = time.time()
F = E.turn(-90); S = [E.sun((-.5, -.8, .5), .8)]
if 'a' in which: add('a', E.draw([E.warship((0, 0, 0), F)], E.framed((0, 0, 0), (0, 1, 0), 900, 131, .5, .36), S, W, H, behind=E.night()))
if 'b' in which: add('b', E.draw([E.warship((0, 0, 0), F, E.left(gone=range(0, 96, 1)))], E.framed((0, 0, 0), (.55, .80, .12), 900, 50, .30, .45), [E.sun((-.6, -.3, .7), 1.)], W, H, behind=E.night()))
if 'c' in which: add('c', E.draw([E.warship((0, 0, 0), F, E.left(gone=range(0, 30)))], E.framed((0, 0, 0), (.3, .9, -.2), 700, 50, .40, .45), [E.sun((-.6, -.3, .7), .9)], W, H, behind=E.night()))
if 'd' in which: add('d', E.draw([E.fighter((0, 0, 0), E.turn(-115, 0, 0), 1.), E.fighter((7, 6, 1), E.turn(-115, 0, 0), 0., 33.), E.box_(E.DRUM, (-14, 14, -3), E.turn(20, 0, 0), 1.)], Cam((2, -16, 3), (0, 4, 0), 35), [E.sun((-.6, -.5, .7), .9)], W, H, behind=E.night()))
if 'e' in which: add('e', E.draw([E.escort((0, 0, 0), F, 1.), E.escort((40, 40, 0), E.turn(-60), 0.), E.trooper((-45, 10, 0), F), E.trooper((-80, 120, 0), F)], Cam((-10, -110, -6), (-10, 0, 0), 35), [E.sun((-.8, -.2, .5), .9), E.sun((.9, .5, .3), .5)], W, H, behind=E.night()))
if 'f' in which: add('f', E.draw([E.box_(k, ((k % 3 - 1) * 16, 0, 5 - 10 * (k // 3)), E.turn(20, 8, 10 * k), k) for k in range(6)], Cam((0, -50, 0), (0, 0, 0), 35), [E.sun((-.6, -.5, .7), .9)], W, H, behind=E.night()))
