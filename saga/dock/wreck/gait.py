"""The masked person walking, in real clothes: eight poses for two steps, and what a stumble against a wall looks like. Each pose is hung once (some 20 s) and kept in cache/.

    import cast; cast.HERE = this folder          first: our clothes are kept here
    L = cast.person(cam, W, H, pose=gait.STEP[k], ...)     k = int(phase * 8) % 8; phase 0: right foot strikes, .5: left foot strikes
    L = cast.person(cam, W, H, pose=gait.TRIP | gait.CATCH, ...)
In a pose they face -y, their left is +x (see cast.py)."""
import math
import cast
def _sm(a, b, x): t = min(max((x - a) / (b - a), 0.), 1.); return t * t * (3 - 2 * t)
def _foot(q, a):
    """one foot at phase q of the walk: how far behind the hips (-: in front), how high its ankle, how far it is tipped (+: heel up)"""
    q %= 1.
    if q < .6:
        u = q / .6; v = max((u - .66) / .34, 0.); return -a + 2 * a * u, .105 + .060 * v ** 1.3, 34. * v - 15. * max(1 - u / .16, 0.)
    u = (q - .6) / .4; e = _sm(0, 1, u); return a - 2 * a * e, .105 + .060 * (1 - u) ** 2 + .095 * math.sin(math.pi * u), 44. - 59. * _sm(.05, .95, u) if u > 0 else 34.
FIST = dict(f=(.16, -.95, -.18), n=(.95, .20, -.1), curl=(.95, 1.1, .7), step=.03, thumb=(.4, .7, .7))
OPEN = dict(f=(-.02, -.30, -.93), n=(-1, .2, 0), curl=(.35, .45, .30))
def step(p, a=.35, lean=17.):
    (yr, zr, tr), (yl, zl, tl) = _foot(p, a), _foot(p + .5, a); c = math.cos(2 * math.pi * p); up = math.cos(4 * math.pi * (p - .30)); r = lambda *v: tuple(round(x, 4) for x in v)
    return dict(pc=r(-.020 * math.cos(2 * math.pi * (p - .30)), -.02, .932 + .018 * up), pel=r(7. * c, -6., 0.), che=r(-6. * c, lean, 2. * c), neck=(0, 30, 0), look=(0, -5, 0), footr=r(-.085, yr - .02, zr), footl=r(.085, yl - .02, zl), toer=-5, toel=5, tipr=round(tr, 2), tipl=round(tl, 2), kneer=(-.10, -1, 0), kneel=(.10, -1, 0),
                wr=r(-.335, -.25 + .05 * c, 1.015 + .010 * up), wl=r(.295 - .035 * c, -.09 - .21 * c, .945 + .045 * c), poler=(-.75, .6, -.3), polel=(.7, .8, 0), handr=FIST, handl=OPEN, pocket=0., side=1)
STEP = [step(k / 8) for k in range(8)]
TRIP = dict(step(.12, .40, 34.), pc=(.05, .04, .850), neck=(0, 40, 6), look=(-6, -26, 8), che=(8, 38, -8), wr=(-.47, -.30, .93), wl=(.46, -.46, 1.16), polel=(.8, .3, -.4), handl=dict(f=(.45, -.75, .45), n=(.80, -.30, -.40), curl=(.10, .14, .10)))
CATCH = dict(step(.20, .30, 26.), pc=(.13, .05, .880), pel=(-6, -8, -9), che=(10, 27, -14), neck=(4, 38, -6), look=(4, -20, -6), footr=(-.13, .22, .15), tipr=26., footl=(.10, -.20, .105), tipl=0., wr=(-.40, -.22, .86), wl=(.60, -.30, 1.32), polel=(.7, .5, -.6), handl=dict(f=(-.06, -.22, .97), n=(.98, -.10, .05), curl=(.02, .03, .02), step=0.))
