"""The old ship. A dark curved horn, about ninety metres, with a row of stone teeth set along its inner edge. One model, for everybody.

    import crimson, sickle
    Q = sickle.ship()                          the ship (worked out once a process, about a second). A tuple of arrays for numba
    d, m = sickle.field(x, y, z, Q)            inside numba: distance and material, in the SHIP'S OWN axes: x to the right, z up, y through it; the middle of it is at (0, 0, 0).
                                               Seen from -y: tang low at the left, belly to the right, the broken tip up and back over. Far away it costs next to nothing
    s, v, w = sickle.along(x, y, z, Q)         inside numba: metres along it from the heel, metres from its spine toward the inside of the curve, metres through it
    ph, k, m = sickle.skin(x, y, z, nx, ny, nz, m, Q)     inside numba, where a ray has hit: which engraved line, how much of the light it keeps (0..1), and the material again (a crack is another one)
    RAMPS                                      registers dark to light for each material, in a cold light; WARM: in the light of the Anarchist's lamp
    HORN CORE CORD TANG HOOD PIT LACE = 0..6 (LACE: the cord in the stone that broke too, number LACED), TOOTH = 8: tooth number i is material TOOTH + i, from the heel to the tip, 0 .. len(TEETH) - 1.   A tooth that shines (0..1 each) is the picture's business, not the shape's: stage.press(glow=[...])

    edge(n=200)        (n, 3): points along its inner edge, where the teeth are set, from the hood to the broken tip, IN THE HALL (what `wreck` needs for D6). edge(n, tips=True): along the ends of the teeth. edge(n, hall=False): in its own axes
    TEETH              for each tooth that is there: dict(k, s, at=(x, y, z) its middle in the hall, root, tip, h, w)
    GAPS               for each that is missing: dict(s, at, w)
    MEND, SLIT, HEEL   points in the hall: the middle of the laced mend on the side we see; the middle of the slit in the hood; the end of the tang
    HALL               (R, o): how it stands in the hall. world = o + R.T @ own;   own = R @ (world - o)

What it is: PAGE.md. Which of five it was, and why: saga/dock/sickle/SICKLE.md; the other four are still here: build(VARIANTS[k])."""
import sys, math, pathlib, functools
ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT / 'saga') not in sys.path: sys.path.insert(0, str(ROOT / 'saga'))
import numpy as np
from numba import njit, prange
from burin import ln, clamp, smin, smax
HORN, CORE, CORD, TANG, HOOD, PIT, LACE, TOOTH = 0, 1, 2, 3, 4, 5, 6, 8
LACED, LACED_AT = 6, .15                                                                    # the stone that broke too, the last one before the wide gap, and where across it (metres from its middle)
RAMPS = {HORN: [0, 1, 8, 9], CORE: [0, 1, 8, 9, 9], CORD: [0, 1, 8, 9, 10], TANG: [0, 1, 8, 9], HOOD: [0, 1, 8, 9], PIT: [0, 0], LACE: [0, 0, 1, 8], **{TOOTH + i: [0, 1, 8, 9, 10] for i in range(40)}}
WARM = {HORN: [0, 1, 8, 14, 15], CORE: [0, 1, 8, 14, 14], CORD: [0, 1, 8, 9, 15], TANG: [0, 1, 8, 14, 15], HOOD: [0, 0, 1, 8, 14], PIT: [0, 0], LACE: [0, 0, 1, 14], **{TOOTH + i: [0, 1, 8, 9, 15] for i in range(40)}}
EXT, DS, GH, VM, FINE = 14., .25, .5, 11., .05
J = dict(inline='always', fastmath=True)
@njit(**J)
def ss(a, b, x): t = clamp((x - a) / (b - a), 0., 1.); return t * t * (3 - 2 * t)
@njit(**J)
def tri(x): return 1. - 2. * abs(2. * (x - math.floor(x)) - 1.) * 1.                    # -1 .. 1, straight between
@njit(fastmath=True, cache=True)
def lay(x, z, S, G):
    """metres along the spine, from it (+ inside the curve), and to its other arm, from the grid"""
    fx = clamp((x - S[0]) / S[2], 0., G.shape[0] - 1.001); fz = clamp((z - S[1]) / S[2], 0., G.shape[1] - 1.001); i, k = int(fx), int(fz); fx -= i; fz -= k
    s0, s1, s2, s3 = G[i, k, 0], G[i + 1, k, 0], G[i, k + 1, 0], G[i + 1, k + 1, 0]
    if max(max(s0, s1), max(s2, s3)) - min(min(s0, s1), min(s2, s3)) > 4.: i += int(fx > .5); k += int(fz > .5); return float(G[i, k, 0]), float(G[i, k, 1]), float(G[i, k, 2])      # between two arms of the curve
    a, b, c, d = (1 - fx) * (1 - fz), fx * (1 - fz), (1 - fx) * fz, fx * fz
    return a * s0 + b * s1 + c * s2 + d * s3, a * G[i, k, 1] + b * G[i + 1, k, 1] + c * G[i, k + 1, 1] + d * G[i + 1, k + 1, 1], float(G[i, k, 2])
@njit(**J)
def tab(T, s):
    f = clamp((s + EXT) / DS, 0., T.shape[0] - 1.001); i = int(f); f -= i
    return T[i, 0] + (T[i + 1, 0] - T[i, 0]) * f, T[i, 1] + (T[i + 1, 1] - T[i, 1]) * f, T[i, 2] + (T[i + 1, 2] - T[i, 2]) * f, T[i, 3] + (T[i + 1, 3] - T[i, 3]) * f
@njit(fastmath=True, cache=True)
def along(x, y, z, Q):
    S, G, T, RR, TE, NB = Q; s, v, o = lay(x, z, S, G); a, b, wp, tw = tab(T, s); w = y - wp; return s, v * math.cos(tw) + w * math.sin(tw), w * math.cos(tw) - v * math.sin(tw)
@njit(fastmath=True, cache=True)
def crack(phi, S): return S[20] + S[21] * (.75 * tri(phi * .80 + .1) + .35 * tri(phi * 1.9 + .6))
@njit(fastmath=True, cache=True)
def horn(s, v, w, a, b, S, RR):
    """the body: two flat flanks meet in a ridge along each side of it; narrow where the teeth are set, blunt at the back; and its rings"""
    aw = abs(w); v0 = S[13] * a; bi = b * S[12]; bo = b * .30; p, q = b - bi, a - v0; n = 1 / math.sqrt(p * p + q * q); d1 = ((v - v0) * p + (aw - b) * q) * n; p, q = b - bo, a + v0; n = 1 / math.sqrt(p * p + q * q); d2 = (-(v - v0) * p + (aw - b) * q) * n
    d = smax(d1, d2, .45); d = smax(d, v - a, .5); d = smax(d, -v - a, 1.4); f = clamp((s + EXT) / FINE, 0., RR.shape[0] - 1.001); i = int(f); f -= i; return d - (RR[i] + (RR[i + 1] - RR[i]) * f) * (1 - .6 * ss(.4, .95, v / a))
@njit(fastmath=True, cache=True)
def tooth(p, q, w, t):
    """one tooth. p along the edge, q out from it, w through it. Five cuts make its outline, two flat faces meet in a ridge on each side, and flakes have been struck off along its edges"""
    d = -1e9
    for k in range(11, 26, 3): d = max(d, p * t[k] + q * t[k + 1] - t[k + 2])
    o = 28 if w > 0 else 36; aw = abs(w)
    d = max(d, (p * t[o] + q * t[o + 1] + aw - t[o + 2]) * t[o + 3]); d = max(d, (p * t[o + 4] + q * t[o + 5] + aw - t[o + 6]) * t[o + 7])
    if d > .5: return d
    o = 44 if w > 0 else 86
    for k in range(7):
        r = t[o + 3]
        if r > 0: d = max(d, r - ln((p - t[o]) * .62, q - t[o + 1], aw - t[o + 2]))
        o += 6
    return d
@njit(fastmath=True, cache=True)
def rift(q): return .17 * tri(q * .40 + .30) + .060 * tri(q * 1.35 + .7)                      # how the crack goes up through that stone
@njit(fastmath=True, cache=True)
def laced(p, q, d, at, h):
    """the stone that broke, and what holds it together: a crack, holes on both sides of it, a cord drawn through them to and fro. -> distance, is it the cord"""
    e = p - at - rift(q); d0 = d
    if abs(e) > .9: return d, False
    if e > 0: d = d + .035
    d = max(d, min(.026 + .012 * tri(q * 2.1) - abs(e), d + .34)); g = .36; k0 = math.floor(q / g + .5); c = False
    for j in range(-1, 2):
        k = k0 + j
        if k < 2 or k > (h - .7) / g: continue
        sg = 1. if int(k) % 2 else -1.; hx, hy = .27, .5 * g * sg; ux, uy = 2 * hx, 2 * hy; px, py = e + hx, q - k * g + hy; l = clamp((px * ux + py * uy) / (ux * ux + uy * uy), 0., 1.); r2 = math.hypot(px - ux * l, py - uy * l)
        t = math.hypot(r2, d0 - .030 + .045 * (2 * l - 1) ** 2) - .040; r2 = math.hypot(abs(e) - hx, q - k * g - (hy if e > 0 else -hy)); d = max(d, min(.062 - r2, d + .2)); t = min(t, math.hypot(r2, d0 + .02) - .052)
        if t < d: d = t; c = True
    return d, c
XG, XH, XR = .36, .27, .025                                                                 # for S[38] = 1: from hole to hole along the crack, from the crack to a hole, half as thick as the cord
@njit(fastmath=True, cache=True)
def _lie(l): u = clamp(min(l, 1 - l) / .17, 0., 1.); return XR * .85 - .15 * (1 - u) ** 2                 # how high the cord lies over the stone: at both ends it goes down into its hole
@njit(fastmath=True, cache=True)
def _sill(e): return .040 * ss(-.11, .11, e)                                                # the right edge of the crack stands 4 cm lower. The stone does that at once, the cord on its way over (at once, it had a black cut in the middle of every crossing)
@njit(fastmath=True, cache=True)
def _cords(e, q, d0, h):
    """the nearest cord, crossed over the crack from hole to hole like a boot's -> distance, how far along it (metres), which way round it one is, distance to the middle of the nearest hole"""
    k0 = math.floor(q / XG); t = 9.; al = an = 0.; L = math.sqrt(4 * XH * XH + XG * XG); top = math.floor((h - .7) / XG)
    for k in range(k0 - 1, k0 + 2):
        if k < 2 or k >= top: continue
        for sg in (-1., 1.):
            ux, uy = 2 * XH * sg, XG; px, py = e + XH * sg, q - k * XG; l = clamp((px * ux + py * uy) / (L * L), 0., 1.); a, b = px - ux * l, py - uy * l; c = _lie(l) + (1.75 * XR * math.exp(-((l - .5) / .12) ** 2) if sg > 0 else 0.); f = math.hypot(math.hypot(a, b), d0 - c) - XR
            if f < t: t = f; al = l * L; an = math.atan2(d0 - c, (a * uy - b * ux) / L)
    k = clamp(math.floor(q / XG + .5), 2., top); return t, al, an, math.hypot(abs(e) - XH, q - k * XG)
@njit(fastmath=True, cache=True)
def laced_x(p, q, d, at, h):
    """the same stone, mended so that one sees how (S[38] = 1, for D8): a crack with two edges and the dark between them, holes with worn rims on both sides of it, and a cord that goes in and out of them. -> distance, is it the cord"""
    e = p - at - rift(q); dc = d + _sill(e)
    if abs(e) > .9: return d, False
    if e > 0: d = d + .040
    d0 = d; w = .052 + .020 * tri(q * 2.1) + .010 * tri(q * 5.3 + .3) + .55 * max(d0 + .030, 0.); d = max(d, min(w - abs(e), d + .60)); t, al, an, r = _cords(e, q, dc, h); d = max(d, min(.054 + .75 * max(d0 + .034, 0.) - r, d0 + .30)); t *= .8
    return (t, True) if t < d else (d, False)
@njit(fastmath=True, cache=True)
def field(x, y, z, Q):
    S, G, T, RR, TE, NB = Q; bx = max(abs(x) - S[4], 0.); by = max(abs(y - S[8]) - S[5], 0.); bz = max(abs(z) - S[7], 0.); far = ln(bx, by, bz)
    if far > 1.5: return far + .2, HORN
    s, v, other = lay(x, z, S, G); other = max(other - VM + .5, .4)
    if abs(v) > VM: return min(abs(v) - VM + .8, other), HORN
    a, b, wp, tw = tab(T, s); w = y - wp; c, q = math.cos(tw), math.sin(tw); v, w = v * c + w * q, w * c - v * q; m = HORN; ST, S1 = S[9], S[10]
    d = horn(s, v, w, a, b, S, RR)
    if d > 3.:
        if v < a - 1.5 or abs(w) > 4.5: return min(d * .85 - .3, other), m
    d = smax(d, ST - s, 1.2)
    # the tip, broken off
    if s > S1 - 7.:
        e = s - S1 - S[22] * (.9 * tri(v * .31 + .2) + .45 * tri(w * .55 + v * .23)) - S[23] * v / a
        if e > d: d = e; m = CORE if e > d - .001 else m
    # the tang
    if s < ST + 3.:
        t = abs(s - ST * .5) - ST * .5 - 1.; e = ln(max(t + .3, 0.), max(abs(v - S[26]) - S[24] + .3, 0.), max(abs(w) - S[25] + .3, 0.)) - .3; e = max(e, max(t, max(abs(v - S[26]) - S[24], abs(w) - S[25])) if e < 0 else e)
        for k in range(2): h = abs(s - ST * (.30 + .38 * k)) - .42; r = max(abs(v - S[26]) - S[24] - .32, abs(w) - S[25] - .32); e = min(e, max(h, r))      # two bands round it
        r = math.hypot(v - S[26] - clamp(math.floor((v - S[26]) / 1.35 + .5), -1., 1.) * 1.35, w); e = max(e, -max(r - .50, s + .6)); e = max(e, -max(r - .32, s - 1.6))      # what drives it: three bores in its end
        if e < d: d = e; m = TANG
        if S[34] > 0:                                                                   # its end: a ring one could hang it by, and a piece is gone out of it
            r = math.hypot(s + S[33], v); e = ln(max(abs(r - S[34]) - S[35] + .5, 0.), max(abs(w) - S[36] + .5, 0.), 0.) - .5; e = max(e, max(abs(r - S[34]) - S[35], abs(w) - S[36]) if e < 0 else e); h = math.hypot(s + S[33] + S[34] * .93, v + S[34] * .62); e = max(e, 1.25 - h + .22 * tri(w * .6))
            if e < d: d = e; m = TANG
    # where it was broken across, and laced together again
    if abs(s - S[20]) < 6. and S[21] > 0:
        phi = math.atan2(w / b, v / a); e = s - crack(phi, S); d0 = d
        if e > 0: d += S[27]
        d = max(d, min(.17 - abs(e), d + .7)); r = (a + b) * .5; N = S[28]; g = 2 * math.pi / N; k0 = math.floor(phi / g + .5)
        for j in range(-1, 2):
            k = k0 + j; h = (phi - k * g) * r; sg = 1. if int(k + 64) % 2 else -1.; ux, uy = 2 * S[29], 2 * sg * S[30]; px, py = e + S[29], h + sg * S[30]; l = clamp((px * ux + py * uy) / (ux * ux + uy * uy), 0., 1.); r2 = math.hypot(px - ux * l, py - uy * l)
            t = math.hypot(r2, d0 - .10 + .16 * (2 * l - 1) ** 2) - S[31]; r2 = math.hypot(abs(e) - S[29], h - (sg * S[30] if e > 0 else -sg * S[30])); t = min(t, math.hypot(r2, d0) - S[31] * 1.5)
            if t < d: d = t; m = CORD
    # the hood where one sits: a low cowl on the inner edge, before the first tooth, with one slit
    hs = s - S[14]
    if S[15] > 0 and abs(hs) < S[15] * 1.9:
        hv = v - a + .5; e0 = hs / (S[15] if hs > 0 else S[15] * 1.55); q0, q1, q2 = e0, hv / S[16], w / S[17]; k0 = ln(q0, q1, q2); L = min(S[16], S[17]); k1 = ln(q0 / (S[15] if hs > 0 else S[15] * 1.55), q1 / S[16], q2 / S[17]) + 1e-9; h = k0 * (k0 - 1) / k1 if k0 > .3 else -L * .7
        h = max(h, -(h + .38)); c = max(abs(hv - S[18]) - S[19], -hs - .2 + .35 * abs(w)); h = max(h, -c); h = max(h, -hv)
        if h < d: d = h; m = HOOD
    # the teeth
    if v > a - 1.8 and abs(w) < 4.5:
        n = clamp((s + EXT) / DS, 0., NB.shape[0] - 1.); i = int(n)
        for j in range(3):
            k = NB[i, j]
            if k < 0: break
            t = TE[k]; dx, dz = x - t[0], z - t[1]; p, q = dx * t[2] + dz * t[3], dx * t[4] + dz * t[5]; ww = y - t[6]; hw, h = t[7], t[8]
            e = ln(max(abs(p) - hw - .1, 0.), max(q - h - .1, 0.), max(abs(ww) - t[9], 0.))
            if t[10] > 0:
                far_ = e > .6; e = e + .25 if far_ else tooth(p, q, ww, t); mt = TOOTH + int(t[27])
                if int(t[27]) == LACED and not far_ and S[37] > 0:
                    if S[38] > 0: e, c_ = laced_x(p, q, e, LACED_AT, h)
                    else: e, c_ = laced(p, q, e, LACED_AT, h)
                    if c_: mt = LACE
                if e < d: d = e; m = mt
            elif q < 1. and t[26] >= 0: d = max(d, min(min(hw - .1 - abs(p), 1.3 + q), .62 - abs(ww)))              # its empty socket
    return min(d, other), m
@njit(fastmath=True, cache=True)
def skin(x, y, z, nx, ny, nz, m, Q):
    S, G, T, RR, TE, NB = Q; s, v, o_ = lay(x, z, S, G); a, b, wp, tw = tab(T, s); w = y - wp; c, q = math.cos(tw), math.sin(tw); v, w = v * c + w * q, w * c - v * q; keep = 1.
    if m >= TOOTH:
        i = int(clamp((s + EXT) / DS, 0., NB.shape[0] - 1.)); tn = m - TOOTH; ph = 0.
        for j in range(3):
            k = NB[i, j]
            if k < 0: break
            t = TE[k]
            if t[10] <= 0 or int(t[27]) != tn: continue
            dx, dz = x - t[0], z - t[1]; p, q = dx * t[2] + dz * t[3], dx * t[4] + dz * t[5]; ww = y - t[6]; aw = abs(ww); o = 44 if ww > 0 else 86; best = -.03; ph = (q + .05 * (p - .3) ** 2) * 15.; keep = t[128]; f = 0
            for k2 in range(7):
                r = t[o + 3]
                if r > 0:
                    e = r - ln((p - t[o]) * .62, q - t[o + 1], aw - t[o + 2])
                    if e > best: best = e; ph = ln(p - t[o + 4], q - t[o + 5], 0.) * 19. + 7. * (k2 + 1); f = k2 + 1                  # ripples, from where it was struck
                o += 6
            if q < .35: keep *= .35 + .65 * ss(-.3, .35, q)
            return ph, keep, m
        return q * 15., keep, m
    if m == LACE:
        if S[38] > 0:                                                                   # twisted, like any cord
            i = int(clamp((s + EXT) / DS, 0., NB.shape[0] - 1.))
            for j in range(3):
                k = NB[i, j]
                if k < 0: break
                t = TE[k]
                if t[10] <= 0 or int(t[27]) != LACED: continue
                dx, dz = x - t[0], z - t[1]; p, q = dx * t[2] + dz * t[3], dx * t[4] + dz * t[5]; e = p - LACED_AT - rift(q); d0 = tooth(p, q, y - t[6], t); f, al, an, r = _cords(e, q, d0 + _sill(e), t[8]); return (al + 1.1 * XR * an) * 160., 1., m
        return (x + z) * 70., 1., m
    if m == CORD: e = s - crack(math.atan2(w / b, v / a), S); return (e + math.atan2(w / b, v / a) * a * .8) * 26., 1., m
    if m == TANG:
        if S[34] > 0 and s < .4: return math.atan2(v, s + S[33]) * 60. if abs(ny) > .6 else w * 30., 1., m
        return (v if abs(ny) > .5 else w) * 30., 1., m
    if m == HOOD: hv = v - a + .5; return math.atan2(w, hv + .6) * 34., 1., m
    phi = math.atan2(w / b, v / a)
    if m == HORN:                                                                       # old horn splits along its length
        for k in range(9):
            e = phi - (k * .74 - 2.9) - .10 * math.sin(s * .21 + k * 2.1) - .03 * math.sin(s * .9 + k); l = S[32] * (k * .618 - math.floor(k * .618)); r = s - 9. - l; n = 13. + 9. * (k % 3)
            if 0 < r < n and abs(e) * a < .13 * math.sin(math.pi * r / n) ** .5: keep = .15
    return (s + .035 * math.sin(phi * 3. + s * .35)) * 21., keep, m
# ------------------------------------------------------------------ building one
def _keys(K, u):
    from scipy.interpolate import PchipInterpolator
    k = np.array(K, float); return PchipInterpolator(k[:, 0], k[:, 1], extrapolate=False)(np.clip(u, k[0, 0], k[-1, 0]))
@njit(parallel=True, cache=True)
def _near(X, Z, s, x0, z0, h, nx, nz):
    G = np.zeros((nx, nz, 3), np.float32); n = len(X)
    for i in prange(nx):
        for k in range(nz):
            px, pz = x0 + i * h, z0 + k * h; best = 1e18; bi = 0
            for j in range(n):
                q = (X[j] - px) ** 2 + (Z[j] - pz) ** 2
                if q < best: best = q; bi = j
            bs = s[bi]; bv = math.sqrt(best); sg = 1.; bb = 1e18
            for j in (max(bi - 1, 0), min(bi, n - 2)):
                ux, uz = X[j + 1] - X[j], Z[j + 1] - Z[j]; l = ux * ux + uz * uz; t = min(max(((px - X[j]) * ux + (pz - Z[j]) * uz) / l, 0.), 1.); qx, qz = px - X[j] - ux * t, pz - Z[j] - uz * t; q = qx * qx + qz * qz
                if q < bb: bb = q; bs = s[j] + (s[j + 1] - s[j]) * t; bv = math.sqrt(q); sg = 1. if ux * qz - uz * qx >= 0 else -1.
            o = 1e4
            for j in range(n):
                if abs(s[j] - bs) > 30.: o = min(o, (X[j] - px) ** 2 + (Z[j] - pz) ** 2)
            G[i, k, 0] = bs; G[i, k, 1] = bv * sg; G[i, k, 2] = math.sqrt(o)
    return G
def _tooth(rng, t, wd, h, th, lean, taper, top, kin, space=0.):
    """fill one row: outline, faces, flakes"""
    R = lambda a, b: rng.uniform(a, b); g = R(.06, .17) + space; hw = wd / 2 - g; half = min(max(kin, 0.) * wd / 2, .30); cuts = []
    for sg in (-1, 1):
        k = math.tan(half + R(.01, .05) + taper * R(.7, 1.3)); n = math.hypot(1, k); cuts.append((sg / n, k / n, hw / n))
    al = math.radians(R(*top) * rng.choice([-1, 1])); cuts.append((math.sin(al), math.cos(al), h * math.cos(al)))                                    # the end of it, at a slant
    for sg in (-1, 1):
        be = math.radians(R(34, 64)); c = R(.45, 1.35) * (wd / 4.2); pe = hw - h * (half + taper + .03); cuts.append((sg * math.sin(be), math.cos(be), pe * math.sin(be) + h * math.cos(be) - c * math.cos(be)))      # and its two corners
    for k, c in enumerate(cuts): t[11 + 3 * k:14 + 3 * k] = c
    for o, side in ((28, 0), (36, 1)):
        r0, r1 = R(-.22, .22) * wd, R(-.16, .16); tq = th * R(.045, .085); s1, s2 = th * R(.9, 1.5) / wd, th * R(.9, 1.5) / wd; T0 = th * R(.92, 1.08)
        a = (s1, tq - s1 * r1, T0 + s1 * r0); b = (-s2, tq + s2 * r1, T0 - s2 * r0)
        for k, (cp, cq, c0) in enumerate((a, b)): t[o + 4 * k:o + 4 * k + 4] = cp, cq, c0, 1 / math.sqrt(1 + cp * cp + cq * cq)
        face = lambda p, q: min(a[2] - a[0] * p - a[1] * q, b[2] - b[0] * p - b[1] * q); o2 = 44 if side == 0 else 86; j = 0
        for sg, n in ((-1, 2 + int(rng.random() < .5)), (1, 2 + int(rng.random() < .4)), (0, 1)):
            for i in range(n):
                if sg: q = h * ((i + R(.25, .8)) / n * .86 + .10); pe = sg * (hw - q * (half + taper * 1. + .03)); sz = R(.55, 1.15) * h * .17; m = sz * R(.5, 1.1); cp, cq = pe - sg * m, q + R(-.2, .2)
                else: pe = R(-.25, .25) * wd; q = h * R(.93, 1.0); sz = R(.6, 1.1) * wd * .26; cp, cq = pe, q - sz * .6
                de = R(.07, .17) * th / .75 + .03; r = (sz * sz + de * de) / (2 * de); t[o2 + 6 * j:o2 + 6 * j + 6] = cp, cq, face(cp, cq) + r - de, r, pe + (sg * .1), q; j += 1
    t[7], t[8], t[9] = max(hw, .1), h + .2, th * 1.15
def build(V):
    """V: one of VARIANTS -> the tuple Q, and what there is to know about it"""
    L = V['L']; n = int(round(L / DS)) + 1; m = int(EXT / DS); u = np.arange(n) * DS; kap = np.radians(_keys(V['bend'], u / L)); th = math.radians(V['from']) + np.concatenate([[0], np.cumsum((kap[1:] + kap[:-1]) / 2) * DS])
    c, s_ = np.cos(th), np.sin(th); X = np.concatenate([[0], np.cumsum((c[1:] + c[:-1]) / 2) * DS]); Z = np.concatenate([[0], np.cumsum((s_[1:] + s_[:-1]) / 2) * DS]); a = _keys(V['a'], u / L); b = _keys(V['b'], u / L)
    b1 = np.concatenate([np.stack([X - s_ * q, Z + c * q], 1) for q in (-a, a)]); x0, z0 = (b1.min(0) + b1.max(0)) / 2; X -= x0; Z -= z0; b1 -= (x0, z0); box = b1.max(0) + (8.5 if V.get('out') else 3.5)
    e = np.arange(-m, 0) * DS; f = np.arange(1, m + 1) * DS; XE = np.concatenate([X[0] + c[0] * e, X, X[-1] + c[-1] * f]); ZE = np.concatenate([Z[0] + s_[0] * e, Z, Z[-1] + s_[-1] * f]); sE = np.concatenate([e, u, L + f])
    half = box + (14 if 'ring' in V else 4); nx, nz = int(2 * half[0] / GH) + 2, int(2 * half[1] / GH) + 2; G = _near(XE, ZE, sE, -half[0], -half[1], GH, nx, nz)
    pad = lambda q: np.concatenate([np.full(m, q[0]), q, np.full(m, q[-1])]); wp = _keys(V['warp'], u / L); tw = np.radians(_keys(V['twist'], u / L)); T = np.stack([pad(a), pad(b), pad(wp), pad(tw)], 1)
    # the rings: no two alike, high near the heel, dying away toward the tip; steep on one side
    rng = np.random.default_rng(V.get('seed', 3)); sf = np.arange(-EXT, L + EXT, FINE); RR = np.zeros(len(sf)); x = V['tang'] + 1.; k = 0
    while x < L:
        p = x / L; st = V['rings'][0] * (1 - .45 * p) * rng.uniform(.6, 1.5); am = V['rings'][1] * (1 - .72 * p) * rng.uniform(.45, 1.25); d = sf - x; RR += am * np.where(d < 0, np.exp(-(d / (st * .30)) ** 2), np.exp(-(d / (st * .13)) ** 2)); x += st; k += 1
    # the teeth
    ie = np.concatenate([[0], np.cumsum(1 - kap[1:] * a[1:]) * DS]); at = lambda q: float(np.interp(q, ie, u)); E = V['teeth']; e0 = float(np.interp(E['from'], u, ie)); W = []; gone = E['gone']; N = E['n']
    for i in range(N):
        p = i / (N - 1); W.append((E['w'] * _keys(E['size'], np.array([p]))[0] * rng.uniform(.84, 1.17), E['h'] * _keys(E['size'], np.array([p]))[0] * rng.uniform(.86, 1.12)))
    wide = {i: q for i, q in gone.items() if q}; room = float(np.interp(E['to'], u, ie)) - e0 - sum(wide.values()); k = room / sum(w for i, (w, h) in enumerate(W) if i not in wide); TE = []; info = []; x = e0; tn = 0
    for i, (w, h) in enumerate(W):
        w = wide.get(i, w * k); s = at(x + w / 2); x += w; t = np.zeros(132); j = np.interp(s, u, np.arange(n)); g = lambda q: float(np.interp(s, u, q)); A = g(th) + math.radians(E['lean'] * rng.uniform(.6, 1.4) + rng.uniform(-2.5, 2.5)); c0, s0 = math.cos(g(th)), math.sin(g(th)); ai = g(a)
        t[0], t[1] = g(X) - s0 * (ai - .15), g(Z) + c0 * (ai - .15); t[2:6] = math.cos(A), math.sin(A), -math.sin(A), math.cos(A); t[6] = g(wp) + rng.uniform(-.12, .12); t[10] = 0. if i in gone else 1.; t[27] = tn; ki = g(kap) / max(1 - g(kap) * ai, .2)
        hb = h * (rng.uniform(.45, .62) if i in E.get('stump', ()) else 1.); _tooth(rng, t, w, hb, E['th'] * (.75 + .25 * w * k / E['w'] / 1.), 0., E['taper'], E['top'], ki, E.get('space', 0.)); t[128] = rng.uniform(.80, 1.)
        if i in gone: t[7] = w / 2 - .25; t[8] = 1.
        TE.append(t); info.append(dict(i=i, k=None if i in gone else tn, s=s, w=w, h=hb, own=np.array([t[0], t[6], t[1]]), up=np.array([t[4], 0., t[5]]), side=np.array([t[2], 0., t[3]]))); tn += i not in gone
    TE = np.array(TE); ce = np.array([q['s'] for q in info]); sT = np.arange(len(T)) * DS - EXT; NB = np.argsort(np.abs(sT[:, None] - ce[None]) - np.array([q['w'] / 2 for q in info])[None], axis=1)[:, :3].astype(np.int64); D = np.abs(sT[:, None] - ce[None]); NB[np.take_along_axis(D, NB, 1) > 16.] = -1
    S = np.zeros(40); S[0:3] = -half[0], -half[1], GH; S[4] = box[0]; S[5] = b.max() + np.abs(wp).max() + .8; S[7] = box[1]; S[8] = 0.; S[9] = V['tang']; S[10] = L - V.get('snap', 0.); S[12] = V.get('narrow', .40); S[13] = V.get('ridge', -.12); H = V['hood']; S[14:20] = H['s'], H['l'], H['h'], H['w'], H['slit'], H['open']
    M = V['mend']; S[20:22] = M['s'], M['zig']; S[22:24] = V['tip']; S[24:27] = V['tangsize']; S[27:32] = M['step'], M['n'], M['long'], M['slant'], M['thick']; S[32] = L * .62; S[37] = V.get('laced', 0.); S[38] = V.get('crossed', 0.); S[33:37] = V.get('ring', (0, 0, 0, 0))
    if S[34] > 0: h = np.array([X[0] - c[0] * S[33], Z[0] - s_[0] * S[33]]); S[4] = max(S[4], np.abs(h[0]) + S[34] + S[35] + 1.); S[7] = max(S[7], np.abs(h[1]) + S[34] + S[35] + 1.)
    q = lambda s, v: np.array([np.interp(s, u, X) - np.interp(s, u, s_) * v, np.interp(s, u, wp), np.interp(s, u, Z) + np.interp(s, u, c) * v])
    return (S, G, T, RR, TE, NB), dict(teeth=[t for t in info if t['k'] is not None], gaps=[t for t in info if t['k'] is None], u=u, a=a, b=b, X=X, Z=Z, th=th, q=q, L=L, S=S, hood=H, mend=M, box=box)
# ------------------------------------------------------------------ five of it. bend: degrees a metre along it (0..1 of its length); a, b: half its width in the plane of the curve and through it; from: which way it sets out at the heel
_M = dict(zig=.9, step=.16, n=14, long=1.75, slant=.42, thick=.20)
VARIANTS = {
 1: dict(name='the hook', L=134., **{'from': -20.}, bend=[(0, -.5), (.08, .9), (.25, .85), (.40, .50), (.47, .55), (.60, 2.9), (.72, 3.15), (.84, 1.7), (1, .5)], a=[(0, 2.6), (.07, 4.4), (.20, 5.1), (.45, 4.5), (.65, 3.9), (.85, 2.5), (1, 1.35)], b=[(0, 2.2), (.1, 3.2), (.4, 2.9), (.8, 1.7), (1, .9)],
         warp=[(0, 0), (.4, .6), (.7, -.9), (1, 1.6)], twist=[(0, 0), (.5, 3), (1, -9)], tang=9., tangsize=(1.9, 1.5, -.5), rings=(2.9, .34), teeth=dict(n=23, w=4.4, h=6.6, th=.85, size=[(0, .74), (.3, 1.02), (.6, 1.08), (1, .52)], lean=5., taper=.02, top=(5, 19), gone={4: 0, 9: 13., 15: 0, 20: 0}, stump=(12,), **{'from': 27., 'to': 131.}),
         hood=dict(s=19., l=4.2, h=3.3, w=2.5, slit=1.95, open=.50), mend=dict(s=60., **_M), tip=(1.7, .6)),
 2: dict(name='the elbow', L=128., **{'from': 14.}, bend=[(0, 0), (.30, .05), (.38, 1.2), (.44, 4.6), (.50, 4.2), (.57, .9), (.8, .7), (1, 1.1)], a=[(0, 3.6), (.05, 2.5), (.12, 2.0), (.30, 2.5), (.44, 4.6), (.52, 4.6), (.75, 3.3), (1, 1.3)], b=[(0, 3.0), (.05, 2.2), (.3, 2.1), (.47, 3.2), (.8, 1.9), (1, .9)],
         warp=[(0, 0), (.45, -.8), (1, 1.2)], twist=[(0, 0), (1, 7)], tang=2., tangsize=(1.2, 1.2, 0.), rings=(3.6, .22), teeth=dict(n=16, w=4.6, h=6.8, th=.85, size=[(0, 1.1), (.5, 1.), (1, .5)], lean=-13., taper=.01, top=(14, 30), gone={2: 0, 6: 13., 11: 0, 14: 0}, **{'from': 63., 'to': 126.}),
         hood=dict(s=50., l=3.8, h=2.9, w=2.2, slit=1.75, open=.48), mend=dict(s=34., **_M), tip=(1.2, -2.2)),
 3: dict(name='the ring', L=158., **{'from': -48.}, bend=[(0, .2), (.07, 1.4), (.2, 2.15), (.6, 2.1), (.9, 2.3), (1, 2.5)], a=[(0, 1.8), (.08, 3.3), (.4, 3.0), (.8, 2.6), (1, 2.0)], b=[(0, 1.6), (.1, 2.6), (.8, 2.), (1, 1.5)],
         warp=[(0, -2.4), (.5, .6), (1, 3.4)], twist=[(0, 0), (1, 0)], tang=15., tangsize=(1.2, 1.1, 0.), rings=(2.1, .20), teeth=dict(n=29, w=3.7, h=5.2, th=.6, size=[(0, .8), (.5, 1.1), (1, .8)], lean=3., taper=.17, top=(2, 8), gone={5: 0, 12: 13., 19: 0, 24: 0}, **{'from': 26., 'to': 155.}),
         hood=dict(s=20., l=3.0, h=2.6, w=1.9, slit=1.55, open=.42), mend=dict(s=84., **_M), tip=(1.3, .3)),
 4: dict(name='the bow', L=101., **{'from': -36.}, bend=[(0, .3), (.4, .9), (.6, .8), (1, .6)], a=[(0, 1.4), (.12, 2.7), (.45, 6.0), (.7, 4.6), (1, 1.0)], b=[(0, 1.2), (.45, 3.6), (1, .8)],
         warp=[(0, 0), (.5, .9), (1, -.8)], twist=[(0, -5), (1, 8)], tang=5., tangsize=(.9, .9, 0.), rings=(4.6, .40), teeth=dict(n=17, w=4.4, h=10.5, th=.75, size=[(0, .5), (.45, 1.15), (1, .45)], space=.62, lean=11., taper=.012, top=(16, 34), gone={3: 0, 8: 13., 11: 0, 14: 0}, **{'from': 13., 'to': 97.}),
         hood=dict(s=10., l=2.6, h=2.1, w=1.7, slit=1.3, open=.36), mend=dict(s=30., **_M), tip=(3.2, 2.2)),
 5: dict(name='the crook', L=131., narrow=.54, laced=1., **{'from': 7.}, bend=[(0, -.4), (.10, -.8), (.17, -2.6), (.23, -2.7), (.27, -.4), (.31, 2.5), (.355, 2.9), (.40, 1.0), (.44, .35), (.49, .5), (.54, 3.0), (.66, 3.75), (.80, 3.5), (.91, 2.3), (1, 1.5)], a=[(0, 2.5), (.05, 3.1), (.14, 3.1), (.24, 3.4), (.38, 4.6), (.55, 5.7), (.72, 4.6), (.89, 3.0), (1, 2.3)], b=[(0, 2.1), (.06, 2.7), (.2, 2.7), (.55, 3.3), (.8, 2.2), (1, 1.4)],
         warp=[(0, 0), (.44, -.7), (.49, .1), (.8, .3), (1, 1.9)], twist=[(0, 0), (.44, -2), (.50, 4), (1, 13)], tang=6., tangsize=(1.7, 1.4, -.1), ring=(4.6, 4.3, 1.45, 1.7), rings=(3.0, .34), teeth=dict(n=21, w=3.6, h=6.6, th=.9, size=[(0, .66), (.25, .95), (.55, 1.12), (.8, .92), (1, .5)], lean=-4., taper=.004, top=(5, 18), gone={2: 0, 8: 12.6, 13: 0, 17: 0}, stump=(10,), **{'from': 37., 'to': 127.5}),
         hood=dict(s=24.5, l=4.6, h=3.9, w=2.7, slit=2.15, open=.58), mend=dict(s=65., **_M), tip=(1.1, 1.5)),
}
SHIP = 5
# ------------------------------------------------------------------ how it stands in the hall: its plane upright, turned a little so that the belly is nearer to us; the floor is z = 0 below the middle of it
HALL_AT, HALL_YAW, HALL_LEAN, HALL_ROLL = (0., 0., 26.5), 9., 0., 0.
def _turn():
    a, b, c = (math.radians(q) for q in (HALL_YAW, HALL_LEAN, HALL_ROLL)); X = np.array([math.cos(a), -math.sin(a), 0.]); Y = np.array([math.sin(a), math.cos(a), 0.]); Z = np.array([0., 0., 1.]); Y, Z = Y * math.cos(b) - Z * math.sin(b), Z * math.cos(b) + Y * math.sin(b); return np.array([X * math.cos(c) + Z * math.sin(c), Y, Z * math.cos(c) - X * math.sin(c)])
HALL = (_turn(), np.array(HALL_AT, float))                                                  # rows: its own x, y, z in the world
def world(p): return HALL[1] + np.asarray(p, float) @ HALL[0]
@functools.lru_cache(None)
def _ship(k): return build(VARIANTS[k])
def ship(k=None, crossed=0.):
    """crossed 1: the laced stone is mended with a crossed cord that goes in and out of its holes (D8, close); 0: as everybody sees it from further off"""
    Q = _ship(k or SHIP)[0]
    if crossed: S = Q[0].copy(); S[38] = crossed; Q = (S, *Q[1:])
    return Q
def facts(k=None): return _ship(k or SHIP)[1]
def edge(n=200, tips=False, hall=True, a=None, b=None):
    """points along its inner edge, from the hood to the broken tip (a, b: other places, metres along it)"""
    I = facts(); a = a if a is not None else I['hood']['s'] + I['hood']['l'] + .6; b = b if b is not None else I['S'][10] - .5; s = np.linspace(a, b, n); P = np.array([I['q'](q, np.interp(q, I['u'], I['a'])) for q in s])
    if tips:
        h = np.zeros(n); up = np.array([I['q'](q, np.interp(q, I['u'], I['a']) + 1.) for q in s]) - P
        for t in I['teeth']: k = np.abs(s - t['s']) < t['w'] / 2 - .1; h[k] = t['h']
        P = P + up * h[:, None]
    return world(P) if hall else P
def _lists():
    I = facts(); T = [dict(k=t['k'], s=t['s'], at=world(t['own'] + t['up'] * t['h'] * .5), root=world(t['own']), tip=world(t['own'] + t['up'] * t['h']), h=t['h'], w=t['w'], up=t['up'] @ HALL[0], side=t['side'] @ HALL[0]) for t in I['teeth']]
    G_ = [dict(s=t['s'], at=world(t['own'] + t['up'] * 2.5), root=world(t['own']), w=t['w'], up=t['up'] @ HALL[0], side=t['side'] @ HALL[0]) for t in I['gaps']]; m, h = I['mend'], I['hood']; am, ah = np.interp(m['s'], I['u'], I['a']), np.interp(h['s'], I['u'], I['a'])
    return T, G_, world(I['q'](m['s'], 0.) + np.array([0, -np.interp(m['s'], I['u'], I['b']), 0])), world(I['q'](h['s'] + h['l'] * .8, ah - .5 + h['slit'])), world(I['q'](0., 0.))
TEETH, GAPS, MEND, SLIT, HEEL = _lists()
