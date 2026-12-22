"""Four answers to "what flies out of this yard?". Each is a distance function in the ship's own metres -> (distance, material).

    elevator(x, y, z)       stands on z = 0 (deck level); its door faces -x
    train(s, l, z)          s metres back from the nose, l across, z up; bend it by bending s and l (see arc)
    shuttle(x, y, z)        long along x, open upward
    lampbearer(x, y, z)     nose and lamp toward +x
"""
import math
from numba import njit
from burin import ln, clamp, smin, smax, box, cyl, cap, ell, h2
from kit import *
from kit import hyp, bx, bar, paint
@njit(fastmath=True)
def gable(x, y, z, a, b, z0, z1, rise):
    """a plain shed: a by b (halves), walls z0 to z1, ridge along x"""
    n = hyp(b, rise); return max(bx(x, y, z - (z0 + z1 + rise) * .5, a, b, (z1 + rise - z0) * .5), ((abs(y) - b) * rise + (z - z1) * b) / n)
@njit(fastmath=True)
def lid(x, y, z, a, b, z1, rise, th, over):
    """its roof: a folded sheet th thick, hanging over by `over`"""
    n = hyp(b, rise); q = ((abs(y) - b) * rise + (z - z1) * b) / n; return max(max(abs(q - th * .5) - th * .5, abs(x) - a - over), abs(y) - b - over)
@njit(fastmath=True)
def elevator(x, y, z):
    bd = bx(x + 12, y, z - 55, 46., 27., 102.)
    if bd > 8: return bd, HULL
    d = gable(x, y, z, 25., 21., -20., 88., 19.); m = HULL
    d = min(d, gable(x + 3, y, z, 15., 9.5, 90., 126., 8.5))
    a = gable(x + 40, y, z, 16., 13., -8., 15., 8.); a = max(a, -bx(x + 50, y, z - 5.4, 12., 8.2, 6.4)); d = min(d, a)
    t = min(lid(x, y, z, 25., 21., 88., 19., 1.4, 1.8), min(lid(x + 3, y, z, 15., 9.5, 126., 8.5, 1.2, 1.5), lid(x + 41, y, z, 16., 13., 15., 8., 1.0, 1.2)))
    if t < d: d = t; m = ROOF
    for k in range(-1, 2):                                                                      # the cupola's glass
        t = min(bx(x + 18.1, y - k * 5.2, z - 119, .25, 1.9, 2.6), bx(x + 3 - k * 8.5, y + 9.6, z - 119, 2.9, .25, 2.6))
        if t < d: d = t; m = SHIPWIN
    for k in range(3):
        t = bx(x - 14, y + 21., z - 20 - k * 25, 1.5, .12, 2.2)
        if t < d: d = t; m = HOLE
    qx, qy = abs(x) - 12.5, abs(y) - 10.5; r = hyp(qx, qy)                                    # hoppers, and what they pour is thrust
    t = max((r - 9.6 + (-20 - z) * .52) * .88, max(z + 19.5, -32.5 - z)); t = min(t, max(abs(r - 3.0 - (-32 - z) * .42) * .9 - .4, max(z + 32, -41 - z)))
    if t < d: d = t; m = METAL
    return d, m
PITCH = 13.6
@njit(fastmath=True)
def cob(s, l, z, n):
    """hexagonal collars: twelve containers a collar, two to a face, about a bare spine; s from 0 to n * PITCH"""
    L = n * PITCH; bd = max(hyp(l, z) - 9.5, abs(s - L * .5) - L * .5 - 1)
    if bd > 3: return bd, C0
    r = hyp(l, z); d = r - 1.5; m = TRUSS
    i = clamp(math.floor(s / PITCH), 0., n - 1.); u = s - (i + .5) * PITCH
    a = math.atan2(z, l) + math.pi; w = math.pi / 3; f = clamp(math.floor(a / w), 0., 5.); b = a - (f + .5) * w; px, py = r * math.cos(b), r * math.sin(b)
    ue = PITCH * .5 - abs(u); t = max(max(abs(px - 4.7) - .28, ue - .35), -ue - .35); t = min(t, max(max(abs(py) - .25, abs(px - 3) - 2.), ue - .3))                      # the collar itself
    if t < d: d = t; m = METAL
    side = 1. if py > 0 else -1.; full = h2(i + 2, 7.) > .16 and h2(i * 1.9 + 3, f * 3.1 + side) > .10
    if full:
        t = bx(u, py - side * 1.29, px - 6.35, 6.095, 1.22, 1.295)
        if t < d: d = t; m = paint(i, f, side)
    else: d = min(d, max(.6, min(abs(py), 2.6)))
    return max(d, abs(s - L * .5) - L * .5), m
@njit(fastmath=True)
def tug(s, l, z):
    """blunt, short and older than what it pulls: a loaf with a brow, two panes, and a fender under them"""
    bd = bx(s - 13, l, z, 16., 13., 13.)
    if bd > 4: return bd, HULL
    d = box(s - 13, l, z, 11., 9.5, 8.6, 3.6); m = HULL
    d = smin(d, box(s - 9, l, z - 8.2, 6.5, 6.5, 3.2, 1.6), 1.2)
    d = max(d, -box(s - .5, l, z - 2.6, 2.6, 7.6, 3.0, .8))                                    # the brow: the face is set back under it
    t = box(s - 3.3, abs(l) - 3.7, z - 2.6, .6, 2.7, 2.2, .7)
    if t < d: d = t; m = SHIPWIN
    t = cap(s, l, z, 1.6, -8., -4.6, 1.6, 8., -4.6, 1.5, 1.5); t = max(t, .22 - abs(l - math.floor(l / 2.7 + .5) * 2.7 + 1.35))
    if t < d: d = t; m = DARK
    q = hyp(abs(l) - 10.2, z + 1.5); t = max(q - 2.6 - .05 * max(s - 18, 0.) ** 1.4, abs(s - 16) - 9.5); t = max(t, -max(q - 2.2, 23. - s))
    if t < d: d = t; m = METAL
    t = min(cyl(l - 3.4, s - 11, z - 13., .3, 1., .1), bx(s - 11, l - 3.4, z - 13., .16, .16, 3.))
    if t < d: d = t; m = METAL
    return d, m
@njit(fastmath=True)
def train(s, l, z, n):
    d, m = tug(s, l, z); t, mm = cob(s - 29, l, z, n)
    if t < d: d = t; m = mm
    t = max(hyp(l, z) - 1.5, abs(s - 26) - 4)
    if t < d: d = t; m = TRUSS
    return d, m
@njit(fastmath=True)
def shuttle(x, y, z):
    L, B, D_ = 122., 18.5, 12.5
    bd = bx(x, y, z, L + 14, B + 1, D_ + 1)
    if bd > 5: return bd, HULL
    u = min(abs(x) / L, 1.); k = max(1 - u ** 2.3, 0.); b = B * k + .9; c = D_ * k ** .72 + .9; sl = .62
    q = (abs(y / b) ** 2.6 + abs((z) / c) ** 2.6) ** (1 / 2.6); d = max((q - 1) * min(b, c) * sl, abs(x) - L); m = HULL
    top = z - 4.2 + 5.0 * u * u * 0; d = smax(d, top - 2.2 * u * 0 - 1.5 * 0, .6)                # planed flat along the top
    wl = max(abs(x) - 62., 0.); well = max(hyp(wl, y) - 11.6, -7.6 - z)
    d = smax(d, -well, .5)
    if well < 1.2:
        t = -(-7.6 - z); PX, PY = 12.6, 2.62; i, j = math.floor(x / PX + .5), math.floor(y / PY + .5); cx, cy = x - i * PX, y - j * PY
        wall = min(PX * .5 - abs(cx), PY * .5 - abs(cy)) + .5
        if abs(j) <= 3 and hyp(max(abs(i) * PX + 6.1 - 62, 0.), abs(j) * PY + 1.3) < 11.3 and h2(i, j + 5.) > .08:
            n = 5. if h2(i * 1.3, j) > .35 else 4.; e = bx(cx, cy, z + 7.6 - n * 1.295, 6.095, 1.22, n * 1.295)
            if e < d: d = e; m = paint(i, j, math.floor((z + 7.6) / 2.59))
        else: d = min(d, max(wall, .3))
    if x < -76 and x > -104 and z > 0:                                                          # the pilot's place: a blister on the foredeck with one band of glass
        t = max(ell(x + 90, y, z - 3.6, 8.5, 3.6, 3.6), 4. - z)
        if t < d: d = t; m = HULL if abs(z - 5.5) > .62 or abs(x + 90) > 5.5 else SHIPWIN
    if u > .8:
        ex = abs(x) - L - 5.2; t = hyp(hyp(ex, z) - 5.0, y) - .95; t = min(t, cap(abs(x), y, z, L - 12, 0., 0., L + .8, 0., 0., 2.4, 1.2))
        if t < d: d = t; m = METAL
    return d, m
@njit(fastmath=True)
def lampbearer(x, y, z):
    bd = bx(x - 14, y, z, 60., 35., 35.)
    if bd > 10: return bd, HULL
    r = hyp(y, z); hx = x - clamp(math.floor(x / 23. + .5), -1., 1.) * 23.
    d = hyp(r - 31., hx) - .85; m = HOOP
    a = math.atan2(z, y); w = 2 * math.pi / 3; b = a - .5 - math.floor((a - .5) / w + .5) * w                    # three pairs of struts a hoop, splayed fore and aft: a sling, not spokes
    c, s = r * math.cos(b), r * math.sin(b)
    if x < 11.5: t = bar(abs(hx), c, s, 0., 31., 0., 9.5, 6., 0., .5)
    else: t = min(bar(hx, c, s, 0., 31., 0., -3., 8., 0., .5), bar(hx, c, s, 0., 31., 0., -11., 8., 0., .5))     # none in front of its face
    if t < d: d = t; m = HOOP
    h = ln(max(abs(x) - 38, 0.), max(r - 18, 0.), 0.)
    if h < 4:
        t = box(x - 14, y, z - 1.5, 13., 11., 10., 5.)                                            # a head
        t = smin(t, box(x + 12, y, z - 3., 18., 7.5, 6.5, 2.), 3.)                                # a hunched back
        t = smin(t, box(x + 27, y, z - 1., 7., 9.8, 9., 2.), 1.5)                                 # engines
        t = max(t, -box(x - 27, y, z + 3.8, 9., 9.2, 2.6, 1.))                                    # a mouth
        t = min(t, box(x - 19, y, z + 9.2, 13.5, 11.6, 3.0, 1.6))                                 # and the jaw under it
        if t < d: d = t; m = HULL
        e = y - clamp(math.floor(y / 4.1 + .5), -2., 2.) * 4.1; t = bx(x - 26.5, e, z + 4.2, 1.6, 1.22, 2.4)     # its cargo, end on, for teeth
        if t < d: d = t; m = METAL
        t = min(bx(abs(x + 11) - 6.5, abs(y) - 9.2, z + 1.2, 6.095, 1.22, 1.295), bx(abs(x + 11) - 6.5, abs(y) - 9.2, z + 4.0, 6.095, 1.22, 1.295))
        if t < d: d = t; m = paint(1. if x > -11 else 0., 1. if y > 0 else 0., 1. if z > -2.6 else 0.)
        t = box(x - 26.4, abs(y) - 3.9, z - 4.6, 1.4, 1.9, 1.5, .5)
        if t < d: d = t; m = HOLE
        q = hyp(abs(y) - 5.2, abs(z - 1.) - 4.6); t = max(abs(q - 3.2 - .16 * (-34 - x)) - .35, abs(x + 37) - 3.6)
        if t < d: d = t; m = METAL
    else: d = min(d, h)
    t = cap(x, y, z, 10., 0., 10., 27., 0., 19.5, 1.5, 1.1); t = min(t, cap(x, y, z, 27., 0., 19.5, 46., 0., 19., 1.1, .8)); t = min(t, cap(x, y, z, 46., 0., 19., 61.6, 0., 11., .8, .45))
    t = min(t, bar(x, abs(y), z, 20., 7., 10., 46., 0., 19., .25))
    if t < d: d = t; m = HOOP
    z -= 7.
    lx = x - 61.6; q = ln(lx, y, z); t = q - 1.7
    if t < d: d = t; m = FLAME
    if q < 6:
        g = math.atan2(z, y); ww = math.pi / 4; g -= math.floor(g / ww + .5) * ww; rr = hyp(y, z); t = max(ln(q - 3.6, 0., rr * math.sin(g)) - .17, -0.); t = min(t, hyp(rr - 3.6, lx) - .2)
        if t < d: d = t; m = CAGE
    return d, m
