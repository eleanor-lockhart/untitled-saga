import sys; from pathlib import Path; R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R / 'trial')]
from scene import light, lamp, MOON, BASE
import math
from pathlib import Path
import numpy as np
from scene import render, GEO
from press import save

FL = (0, -.70, .535)                                                         # the flame


def spot(src, to, v, half, cls=-1, soft=.6, reach=None, skip=-1, near=0.):
    """a spot at src aimed at the point `to`, giving tone v on a surface there that faces it; half: its half-angle, hard-edged from soft*half out"""
    s, t = np.array(src, float), np.array(to, float); D = float(np.linalg.norm(t - s)); r = reach or D * 3
    return light(1, tuple(s), v * (1 + (D / r) ** 2), cls, r, tuple(t - s), (half * soft, half), skip, near)


def at(n, fx, fy, dist):
    """the point `dist` metres from frame n's camera, seen at (fx across, fy down)"""
    c = GEO[n]['cam']; d = c.f * c.mm / 36 + c.r * (fx - .5) + c.u * (.5 - fy) * 9 / 16
    return tuple(c.eye + d / np.linalg.norm(d) * dist)


def on_head(n, x, y, z):
    """skull units (x her side, y forward, z up) -> world, for frame n's pose"""
    P = GEO[n]['P']; a, b, z = x * P[5], y * P[5], z * P[5]
    c, s = math.cos(P[4]), math.sin(P[4]); b, z = b * c + z * s, -b * s + z * c
    c, s = math.cos(P[3]), math.sin(P[3]); a, b = a * c + b * s, -a * s + b * c
    return a + P[0], b + P[1], z + P[2]


def eye_fill(n, side):
    """small lights in the slot between the lids: they reach the eyeball and, aimed inward, nothing outside it"""
    out = []
    for g in (-76, -55, -33, -11, 11, 33, 55, 76):
        q = math.radians(g); r = .169
        p = on_head(n, side * .275 + r * math.sin(q), .565 + r * math.cos(q), .045)
        out.append(light(1, p, 45, 7, .004, tuple(np.array(on_head(n, side * .275, .565, .045)) - p), (68, 70), near=.0015))
    return out


def lid(n, side):
    """a thin crescent on the lower lid: lights close under its bulge, so that the bulge itself keeps them off the eye"""
    out = []
    for g in (-32, 0, 32):
        q, e = math.radians(g), math.radians(-55); r = .25
        p = on_head(n, side * .275 + r * math.cos(e) * math.sin(q), .565 + r * math.cos(e) * math.cos(q), .045 + r * math.sin(e))
        e = math.radians(-20); r = .172
        t = on_head(n, side * .275 + r * math.cos(e) * math.sin(q), .565 + r * math.cos(e) * math.cos(q), .045 + r * math.sin(e))
        out.append(light(1, p, 7, 15, .008, tuple(np.array(t) - p), (30, 36), near=.003))
    return out


def ground(n, fx, fy, z=0.):
    """where frame n's camera ray through (fx, fy) meets the height z"""
    a, e = np.array(at(n, fx, fy, 1.)), GEO[n]['cam'].eye; return e + (a - e) * (z - e[2]) / (a[2] - e[2])


def strokes(n, rows):
    """short yellow strokes on far ground, each a small spot from straight above: (across, down, height of ground, half-width in m, tone)"""
    out = []
    for fx, fy, z, w, v in rows:
        p = ground(n, fx, fy, z); out.append(spot(p + (0, 0, 5), p, v, math.degrees(math.atan(w / 5)), 15, .9))
    return out


def sleeve(k=9):
    """under the lower edge of the sleeve, from the elbow to the wrist"""
    e = np.array([(.068, -.216, .776), (.052, -.31, .818), (.047, -.408, .851), (.021, -.472, .88)]); out = []
    for i in range(k):
        u = i / (k - 1) * 3; j = min(int(u), 2); p = e[j] + (e[j + 1] - e[j]) * (u - j)
        out.append(spot(p + (-.14, .13, -.18), p, 1.4, 6, 15, .5, near=.12))
    return out


HALO = [(12.8 + 5 * i + d, reg) for i in range(7, 0, -1) for d, reg in ((0, 15), (-2.4, 0))]        # fine rings: a half-tone of yellow

LIGHTS = {
    1: dict(
        lights=[light(1, FL, 3.2, 15, .9, (0, 1, .35), (48, 50), 17, .24),                       # the lamp on her
                light(1, FL, 3.0, 15, 8., (0, 0, -1), (77.5, 78), 17, .24),                       # the pool on the ground, cut off hard
                spot(FL, (2.70, -1.60, .20), 1.2, 30, 15, .1, skip=17, near=.24),                 # foot of the right-hand rib
                spot(FL, (2.60, 1.20, .20), 1.6, 31, 15, .1, skip=17, near=.24)],                 # foot of the rib behind her
        amb=0., glow=.5, sky=dict(az=18, alt=21, sun=(0, 0, -1), haze=.40, rails=.12)),
    2: dict(
        lights=[*[spot((-1.5, .25, z + .08), (-.10, .005, z), 1.05, .95, soft=.7) for z in (.98, 1.01, 1.04, 1.07, 1.10, 1.13)],   # the setting moon on her hair
                spot((-2.55, 1.6, 1.25), (-.07, -.03, 1.05), 2.2, 2.4, -1, .8, near=1.5),          # and on the side of her cheek
                spot((.03, -.42, .76), (.014, -.085, 1.006), 1.1, 3.4, 15, .5),                     # last of the lamp: chin, lip
                spot((.03, -.42, .76), (.019, -.136, 1.030), 1.1, 1.2, 15, .6),                    # nose tip
                *lid(2, 1), *lid(2, -1),
                *[spot((x, -.35, 1.09), (x, -.10, 1.140), .26, 5.5, soft=.2) for x in (-.05, -.02, .01, .04, .07)],
                *[spot((x, -.35, 1.05), (x, -.09, 1.080), .26, 4, soft=.2) for x in (-.05, -.02, .01, .04, .07)],
                light(1, (-273, 585, 600), 2.0, 8, 2000, (0, 0, -1), (44, 44.8))],                 # and in the ground mist
        amb=0., eyes=.04, glow=.0, sky=dict(az=-41.4, alt=-7.9, sun=(0, .13, .10), haze=0., rails=0.)),
    3: dict(
        lights=[light(1, (0, -.70, .845), 2., -1, .3, (0, 0, 1), (76, 80)),                        # the vent
                spot((.12, -.86, .74), (.02, -.76, .89), .68, 24, -1, .7, .25),
                spot((.15, -.66, .76), (.035, -.63, .895), .72, 17, -1, .7, .25),
                *[spot((p[0] + .06, p[1] + .01, .775), p, 1.4, 17) for p in ((-.044, -.827, .815), (.016, -.839, .815), (.051, -.817, .835))],
                spot((-5.0, 3.8, 4.), (-5.0, 3.8, .13), .85, 9.5, 15, .95),                        # the glow in the gap, on the ground behind it
                spot(FL, (-.088, -.43, .479), 1.2, 9, 15, .5, skip=17, near=.24),
                spot(FL, (.171, -.488, .481), 1.2, 9, 15, .5, skip=17, near=.24),
                light(1, FL, .8, -1, .3, (0, 0, -1), (60, 64), 17, .24),
                *sleeve()],
        amb=0., glow=.06, sky=dict(az=-20, alt=-60, haze=0., stars=0., rails=0.)),
    4: dict(
        lights=[*eye_fill(4, 1), *eye_fill(4, -1),
                spot(on_head(4, .30, 1.1, .02), on_head(4, .17, .75, -.10), .32, 21, soft=.05),
                spot(on_head(4, -.30, 1.1, .02), on_head(4, -.17, .75, -.10), .32, 21, soft=.05)],
        amb=0., eyes=1., sky=dict(az=-5.419, alt=7.2338, r=85.5884, tilt=13.3, sun=(.069, .2162, .0914), haze=0., stars=0., rails=0.),
        sparks=[(at(4, .5105, .505, .75), 2.2, 15), (at(4, .651, .514, .75), 2.2, 15)]),
    5: dict(
        lights=[spot(FL, (.20, -1.56, .08), 2.1, 8.5, 15, .8, skip=17, near=.24),                    # her own pool
                light(1, (-1.0, -11.2, 25), .62, -1, 30, (-.122 * math.sin(math.radians(73.4)), -.9925 * math.sin(math.radians(73.4)), -math.cos(math.radians(73.4))), (88.9, 89)),
                *strokes(5, [(.530, .425, .01, .50, 1.1), (.527, .437, -.05, .40, 1.05), (.532, .449, -.10, .38, 1.0), (.529, .461, -.13, .30, .92), (.531, .475, -.17, .24, .85)])],
        amb=0., glow=.3,
        sky=dict(az=198.7902, alt=-9.5068, r=72.434, tilt=-2.4077, sun=(-.0357, -.9297, .3701), haze=0., stars=0., rails=0.),
        sparks=[*[(at(5, x, y, 900), 1.6, 9) for x, y in ((.05, .06), (.13, .025), (.22, .08), (.30, .035), (.76, .03), (.90, .07))],
                *[(at(5, .53, .37, 170), r, reg) for r, reg in HALO], (at(5, .53, .37, 170), 9.6, 15)]),
    6: dict(
        lights=[light(1, FL, 1.8, 15, 1.3, (0, 1, -.22), (52, 54), 17, .24),
                light(1, FL, 1.6, 15, .5, (0, 0, -1), (60, 64), 17, .24),
                spot((-.05, -.8, 1.0), (.0, -.10, 1.112), .27, 3.4),
                spot((15.5, 9.5, 30), (15.5, 9.5, 0), .36, 23, -1, .9)],
        amb=0., glow=.4, eyes=.45, sky=dict(az=17, alt=16, r=18.6, sun=(-.66e-3, .75e-3, -1), rim=1.1, haze=1., rails=.12)),
}


def main():
    here = Path(__file__).parent
    for n in [int(a) for a in sys.argv[1:]] or LIGHTS: save(here / f'view_{n}.png', render(n, LIGHTS[n], 1280, 720))


if __name__ == '__main__':
    main()
