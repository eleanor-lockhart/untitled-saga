import sys; from pathlib import Path; R = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(R), str(R / 'trial')]
from scene import light, lamp, MOON, BASE
import scene
from press import save
from pathlib import Path
HERE = Path(__file__).parent
FLAME = (0, -.70, .535)                 # where the lantern's flame is
ALL = 1e5                               # near=ALL: nothing blocks this light


def beam(to, p, cone, cls=15, reach=1.5, src=FLAME, near=.24, skip=17):
    """a spot from src toward the point `to`"""
    return light(1, src, p, cls, reach, tuple(b - a for a, b in zip(src, to)), cone, skip=skip, near=near)


WHITES = [   # frame 4: small round spots that together fill the whites of her eyes and nothing else: x, y, z, half angle
    (-0.0755, -0.073, 1.1124, 2.54), (-0.0776, -0.0672, 1.1128, 2.46), (-0.0033, -0.0951, 1.1131, 1.6), (-0.0028, -0.095, 1.1106, 1.36),
    (-0.0025, -0.0965, 1.1161, 1.01), (-0.0477, -0.0819, 1.1103, 0.79), (0.0238, -0.1022, 1.1097, 0.78), (0.0242, -0.1026, 1.1124, 0.78),
    (0.0239, -0.103, 1.1151, 0.78), (-0.0478, -0.0825, 1.1136, 0.75), (-0.0781, -0.0626, 1.1156, 1.11), (-0.0733, -0.0753, 1.1092, 0.87),
    (-0.0489, -0.0831, 1.1161, 0.58), (-0.0741, -0.0757, 1.1151, 1.01), (-0.0015, -0.0974, 1.118, 0.59), (-0.0475, -0.0821, 1.1118, 0.75),
    (-0.0499, -0.0834, 1.1174, 0.45), (-0.0768, -0.0701, 1.1125, 2.52), (-0.0482, -0.0819, 1.1093, 0.64), (-0.0482, -0.0828, 1.1147, 0.71),
    (0.0225, -0.1024, 1.1087, 0.56), (-0.001, -0.0965, 1.1085, 0.33), (0.0225, -0.1035, 1.116, 0.56), (-0.0724, -0.076, 1.1083, 0.42),
    (-0.0733, -0.0768, 1.1162, 0.42), (-0.0778, -0.0596, 1.1173, 0.32), (0.0241, -0.1024, 1.1113, 0.78), (-0.0028, -0.096, 1.1151, 1.23)]
LIGHTS = {
    1: dict(
        amb=0, glow=.35,
        lights=[beam((0, -.05, .93), 5.4, (32, 44), reach=.5),                      # her face and chest
                beam((0, -.70, 0), 3.0, (66, 66.3), reach=1.6),                      # pool, inner ring
                beam((0, -.70, 0), 1.5, (73, 73.3), cls=-1, reach=1.6),              # pool, second ring
                beam((2.72, -1.5, 1.1), 2.6, (11, 11.5), src=(3.50, .8, .72), near=ALL, reach=5)],   # the edge of the far right rib
        sky=dict(az=20, alt=11, sun=(0, 0, .085), haze=.2, stars=.07, rails=.28)),
    2: dict(
        amb=.0, eyes=.12, glow=0,
        lights=[beam((-.036, -.094, 1.084), 1.35, (.5, 1.4)), beam((.050, -.086, 1.082), 1.35, (.5, 1.4)),   # lower lids
                beam((.019, -.136, 1.034), 1.3, (.5, 1.1)),                          # tip of the nose
                beam((.006, -.082, 1.012), .75, (.8, 1.8)),                           # lower lip
                beam((.0, -.08, .985), .8, (1.0, 2.2)),                              # chin
                beam((0, -.09, 1.02), .16, (5, 8), cls=-1)],                         # the little that is left
        sky=dict(az=-30, sun=(-.03, -.05, .08), rim=2.5, haze=.85, stars=.2),
        sparks=[((-.0231, -.101, 1.100), 4, 15), ((.051, -.090, 1.100), 4, 15)]),
    3: dict(
        amb=.041, glow=.08,
        lights=[beam((.0, -.79, .90), 2.7, (30, 38), src=(.07, -.90, .78), reach=.12, near=.05, skip=16),    # out of the vent, under the hand
                *[light(1, (.95 - .682 * r, -1.65 + .731 * r, 9), .17, -1, 60, (0, 0, -1), (3.5, 7.5), near=ALL) for r in (6, 7.2, 8.4, 9.6, 10.8, 12)],   # starlight on the haze in the gap
                beam((.1, -.1, .50), 3.0, (15, 18), cls=15, src=(-1.6, .35, .7), reach=3, near=.1),         # edge lines on the cloth
                beam((0, -.70, 0), 1.25, (43.5, 44), reach=1.)],                                             # the dish
        sky=dict(az=-20, haze=.05, stars=0, sun=(0, 0, 0))),
    4: dict(
        amb=0, eyes=1.,
        lights=[beam((-.055, -.08, 1.090), .30, (6, 10.5), cls=-1, src=(-.055, -.19, 1.125), reach=.3, near=.02),
                beam((-.015, -.12, 1.092), .40, (7, 13), cls=-1, src=(-.030, -.23, 1.125), reach=.3, near=ALL),
                beam((.018, -.096, 1.090), .30, (6, 10.5), cls=-1, src=(.01, -.20, 1.125), reach=.3, near=ALL),
                *[beam(e[:3], 8., (e[3], e[3] + .06), cls=7, src=(e[0] - .06, e[1] - .078, e[2] - .006), near=ALL) for e in WHITES],
                light(1, (3.85, 3.9, 1.5), 6.5, -1, 1, (-.47, -.88, 0), (24, 30), near=ALL)],
        sky=dict(az=40, sun=(0, 0, 0), haze=.32, rails=0, stars=0)),
    5: dict(
        amb=0, glow=.0,
        lights=[beam((.21, -1.66, .09), 2.7, (6, 7.5), reach=1.5),
                *[light(1, (.75 - .292 * d, 2.6 - .956 * d, 14), .095, -1, 60, (0, 0, -1), (q * 3, q * 5.5), near=ALL) for d, q in ((6, 1), (8.5, 1.3), (12, 1.8), (17, 2.5), (24, 3.4))],
                light(1, (-86.5, -553, 4.), .85, 15, 1e4, (86.5, 553, -16.8), (1.1, 1.14), near=ALL)],
        sky=dict(az=188.4, alt=8.5, r=16, sun=(-1.1, .1, -2.1)),
        sparks=[((-93.6, -591, 3.7), 9.6, 15)]),
    6: dict(
        amb=0, glow=.12, eyes=.3,
        lights=[beam((-.02, -.10, .80), 1.35, (24, 34), reach=1.),
                beam((-2.3, 3.0, .15), 2.5, (7, 8), cls=-1, reach=10, src=(-1.0, .9, .5)), beam((4.6, 4.2, .15), 2.5, (9, 10), cls=-1, reach=10, src=(1.0, .9, .5)),
                light(0, (-.48, .88, .0), .6, -1, near=ALL),
                beam((-.15, .0, 1.15), 1.7, (9, 12), cls=10, src=(-1.3, 1.6, 1.4), reach=4, near=ALL)],
        sky=dict(az=14.3, alt=18.6, r=18.75, sun=(-.006, .005, -1), rim=4, haze=.5, rails=.6)),
}

if __name__ == '__main__':
    for n in ([int(a) for a in sys.argv[1:]] or LIGHTS):
        save(HERE / f'view_{n}.png', scene.render(n, LIGHTS[n], 1280, 720))
