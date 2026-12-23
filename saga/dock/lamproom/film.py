"""The end of the keeper of the lamps: R5, R8, R9, R10, K7. The dock has stopped turning, and nothing in it weighs anything any more.

drifter.py: she, afloat; her scarf; a lamp as a free body.   swarm.py: how a dozen lamps drift and bump.   leader.py: the soldier with the cross.   The light and the print are glim.py of the first film."""
import crimson
import sys, math, pathlib
import numpy as np, cv2
import drifter as D
from drifter import *
import lroom as RM, leader as LD, sign, whiteline, beads
from lroom import at_hook, hook_caps, trace_hook, ARM, BOW, PIV, LONE, NLAMP, LHOOK, WALL, IRON_, COUNTER, LI, LG, TI, TG, YL
from swarm import Swarm
from glow import shine, sun, pools, thrown
from rack import trace_rack
from clock import cue, greet, GREET, FPS, LEN
from tools import sm, mix, two, keys
HERE = MINE
OI, OG, KEEP, LEAD, SIGNM = 10, 11, 20, 50, 60                                                           # a lamp that is out; the keeper; the soldier; the wall where the sign lies on it
KPR, MAN, LAMPS = 20, 30, 60                                                                             # owners: she, he, and from here on the lamps
RAMP = {**RM.RAMPS, OI: ([0, 0, 1, 8], [0, 0, 1, 2, 14], [0, 0, 1, 14]), OG: ([0, 1, 2, 8], [0, 1, 2, 14], [0, 1, 2, 14]), **{KEEP + k: v for k, v in D.RAMPS.items()}, **{LEAD + k: v for k, v in LD.RAMPS.items()}, SIGNM: ([1, 2, 9, 10, 10],) * 3}
RAMP[LG] = ([14, 15],); RAMP[TG] = ([14, 15],)
LIT = {LG: 1., TG: 1., LEAD + LD.GLASS: 1.}
HOOK_ = {LHOOK: ([0, 1, 2, 8], [0, 1, 2, 14, 14], [0, 1, 8, 15])}
V = lambda *a: np.array(a, float)
_keep = {}
def once(key, f):
    if key not in _keep: _keep[key] = f()
    return _keep[key]
def room(W, H, cam, name, rings=BOW, plate=1., top=RM.TOP): return once((name, W, H), lambda: Layers(W, H).add(trace_rack, cam, np.array([rings[0], rings[2], plate, top]), (-4, -1.3, -.2), (4, .02, 3.6), owner=0))
def put_hook(G, cam, swing=0.): """the big hook, in a box that is wide enough when it has swung"""; return G.add(trace_hook, cam, np.array([swing]), (-.27, -.03, -.33), (.27, ARM, .14), PIV, owner=-5)
def tongue(v): return {KEEP + KP.MLIT: max(v, .01), KEEP + KP.MCORE: max(v, .01)}
def finish(G, cam, lamps, caps, amb, rimk, glow={}, ramps={}, over=None, paint=None, after=None, rays=(), ray=14, pitch=6.5, blur=.9, shoulder=True, weave=True, core=.62):
    """light it, cut it, print it. over(L): more light on the small page; paint(T, K): on the big one; after(img, Z): on what is cut, before it is made small"""
    W, H = G.W, G.H; L = np.zeros((H, W, 3), np.float32); shine(G.M, G.Z, G.N, G.A, G.O, cam.row(), W, H, np.array(lamps, float).reshape(-1, 20), np.array(caps, float).reshape(-1, 9), amb, rimk, L); k = blur * H / 540
    if k > .3: L = soft(G.M, L, k)
    if over is not None: over(L)
    inks = Inks({**RAMP, **ramps}, {**LIT, **glow}); T, K = tones(G, L, inks, shoulder, weave); s = (G.M == LG) | (G.M == TG)
    if s.any():                                                                                           # a lamp's glass: yellow in the middle, orange where it turns away
        j, i = np.nonzero(s); n = G.N[j // 2, i // 2]; e = cam.eye; f = cam.f * cam.mm / 36; d = f + ((i + .5) / G.w - .5)[:, None] * cam.r + ((G.h / 2 - j - .5) / G.w)[:, None] * cam.u; d /= np.linalg.norm(d, axis=1, keepdims=True); c = np.clip(-(n * d).sum(1), 0, 1); T[j, i] = np.clip((c - core) / (1 - core) * 1.25, 0, 1)
    if paint is not None: paint(T, K)
    def aft(im):
        if after is not None: im = after(im, G.Z)
        return rule(im, G.Z, cam, rays, ray)
    return print_(G, T, K, inks, pitch, after=aft)
def despeck(G):
    """for finish(paint=): where a lamp's light only just reaches her, a line of it falls to single dots, and they would crawl. What is smaller than a short dash goes"""
    def f(T, K):
        on = ((K > 0) & (G.M >= KEEP) & (G.M < LEAD)).astype(np.uint8); n, lab, st, _ = cv2.connectedComponentsWithStats(on, connectivity=8); small = (st[:, cv2.CC_STAT_AREA] < 22 * (G.w / 3840) ** 2)[lab] & (on > 0)
        if small.any(): w = ((G.M >= KEEP) & (G.M < LEAD) & (on == 0)).astype(np.float32); v = cv2.blur(T * w, (11, 11)) / np.maximum(cv2.blur(w, (11, 11)), 1e-3); T[small] = v[small]; K[small] = 0
    return f
def points(G, cam, sel):
    """where on the world the pixels of the small page are that sel picks -> rows, cols, places"""
    j, i = np.nonzero(sel); f = cam.f * cam.mm / 36; d = f + ((i * 2 + .5) / G.w - .5)[:, None] * cam.r + ((G.h / 2 - j * 2 - .5) / G.w)[:, None] * cam.u; d /= np.linalg.norm(d, axis=1, keepdims=True); return j, i, cam.eye + d * G.Z[j * 2, i * 2][:, None]
def says(u, n=3):
    """her shutter: 0 shut, .5 half open (one drawing, as each begins), 1 open"""
    q = lambda x: greet(x + 1 / FPS, n) > .55
    return 0. if not q(u) else 1. if q(u - 2 / FPS) else .5
def aimed(B, F, tilt=0., twist=0., up=(0, 0, 1.)):
    """what keeper's look has to be for her plate to face F in the world, when her body stands as B. tilt: her head on one side"""
    f = B.T @ unit(F); ya, pi = math.atan2(-f[0], f[1]), math.asin(f[2]); r = V(math.cos(ya), math.sin(ya), 0); U = B.T @ np.asarray(up, float); u = np.cross(r, V(-math.sin(ya) * math.cos(pi), math.cos(ya) * math.cos(pi), math.sin(pi))); return math.degrees(ya) - twist / 2, math.degrees(pi), math.degrees(math.atan2(U @ r, U @ u)) + tilt
def soft_start(u, tau=.6): return 0. if u <= 0 else u - tau * (1 - math.exp(-u / tau))
def sms(a, b, x): q = np.clip((x - a) / (b - a), 0, 1); return q * q * (3 - 2 * q)                      # sm, for arrays
def lerp(a, b, u): return np.asarray(a, float) * (1 - u) + np.asarray(b, float) * u
def track(t, *ks):
    """keys for arrays: ((second, value), ...)"""
    if t <= ks[0][0]: return np.asarray(ks[0][1], float)
    for (a, u), (b, v) in zip(ks, ks[1:]):
        if t < b: return lerp(u, v, sm(a, b, t))
    return np.asarray(ks[-1][1], float)
def round_pools(G, cam, L, S, cls=E_, seen_=.5):
    """every lamp carries its own round pool over the wall, orange in the middle, and between them it is dark. S: (p, B, how much 0..1). seen_: how far the pool leans to where the lamp is seen from here"""
    m = G.M[::2, ::2]; j, i, p = points(G, cam, (m == WALL) | (m == IRON_) | (m == LHOOK)); R = []
    for q, B, k in S:
        if k < .01: continue
        d = -q[1]; e = cam.eye; w = e + (q - e) * (-e[1] / (q[1] - e[1])); c = lerp(q, w, seen_); R.append([c[0], c[2] - .02, .172 + .050 * min(d, 1.2), .87 * k * (1 - .14 * sm(.1, 1.6, d)) * (1 - .30 * B[1, 2] ** 2)])
    if R: L[j, i, cls] = np.maximum(L[j, i, cls], pools(p[:, 0], p[:, 2], np.array(R), np.zeros(len(j))).astype(np.float32) * np.where(m[j, i] == WALL, 1., .8))
def hook_shadow(G, cam, L, light, swing, k=.85, glow=0., cls=E_, size=.05, reach=.52):
    """the big hook: the wall round it a little lighter, and its shadow beside it, thrown from `light`"""
    m = G.M[::2, ::2]; j, i, p = points(G, cam, m == WALL); q = np.hypot(p[:, 0] - BOW[0] - .06, p[:, 2] - BOW[2] - .03); s = q < reach * 2.4; j, i, p, q = j[s], i[s], p[s], q[s]; L[j, i, cls] += (glow * np.exp(-(q / reach) ** 2)).astype(np.float32); u = thrown(p, np.asarray(light, float), np.array(hook_caps(swing), float), size, np.ones(len(j))); L[j, i] *= (1 - k * (1 - u))[:, None].astype(np.float32)
def lit(p, B, k, power=.86, reach=.24, wall=.22, far=.95, base=LI):
    """the light of one drifting lamp: near by it, and a little for the wall from further off"""
    o = LAMPS + k; a = tuple(B[:, 2]); return [lantern(p, power, E_, 0., reach, o, axis=a), lantern(p, wall, E_, -1., far, o, only=0)]

# ------------------------------------------------------------------ R5: they swing, and do not come back; and then they rise off their hooks
YAW5 = math.radians(112); FACE5 = V(-math.sin(YAW5), math.cos(YAW5), 0)
HANGY = [1.0 + .13 * ((k * 7) % 5) for k in range(NLAMP)]
ORDER5 = [10, 3, 6, 9, 1, 11, 4, 7, 0, 8, 2, 5]                                                          # which lets go when
RISE5 = dict(zip(ORDER5, np.cumsum([0, .42, .30, .24, .20, .18, .16, .15, .14, .13, .12, .12])))
def swung(k, t, amp=1.):
    """how far a hanging thing has swung to the right, degrees: thrown, a little back, and then it stands there"""
    u = t - cue('jolt') - .012 * (k % 4)
    if u <= 0: return 0.
    return amp * (27 + 3 * math.sin(k * 2.1)) * (1 - math.exp(-u * 9) * math.cos(u * 9)) + .8 * math.sin(t * 5 + k) * math.exp(-max(u - .5, 0) * .8)
def hung(k, t):
    a = swung(k, t); B = rot((0, 1, 0), a) @ rot((0, 0, 1), math.degrees(HANGY[k])); top = at_hook(k) + V(0, 0, .2085); return top - B[:, 2] * .2085, B
def swarm5():
    def f():
        t0 = cue('weight_gone'); P, B = zip(*[hung(k, t0 + 3.) for k in range(NLAMP)]); g = np.random.default_rng(5)
        V5 = {10: (.30, -.62, .10), 3: (.235, -.47, .0), 6: (.302, -.323, .073), 9: (.05, -.70, .06), 1: (.12, -.52, -.03), 11: (.30, -.30, .09), 4: (.0, -.34, .02), 7: (.127, -.612, -.14), 0: (-.03, -.42, .06), 8: (.10, -.25, .05), 2: (.22, -.26, -.05), 5: (.12, -.42, .03)}    # none of them near the big hook, or through the counter
        w = g.normal(size=(NLAMP, 3)) * .34; w[3] = V(.04, .30, .05)                                      # 6 and 7 touch at 4.5: it is heard. 3 comes nearest, and turns so that its glass is seen
        return Swarm(P, [V5[k] for k in range(NLAMP)], B, w, on=[t0 + RISE5[k] for k in range(NLAMP)], begin=t0, until=LEN['R5'] + .3, walls=[((0, -1, 0), .02)])
    return once('swarm5', f)
def keeper5(t):
    """standing; thrown to the side; then her feet leave the floor, and only her hands are where they were"""
    j, g = cue('jolt'), cue('weight_gone'); hit = sm(j, j + .16, t) * (1 - sm(j + .5, j + 1.3, t)); up = sm(g + .1, g + 2.6, t); on = sm(g + 1.5, g + 3.6, t)
    th = 13 * hit * -1 + 66 * up; ax = rot((0, 1, 0), -th); B = turned(ax @ FACE5, ax @ V(0, 0, 1)); hr, hl = V(1.15, -.86, .925), V(1.49, -.90, .925)
    P0 = keeper5.P0 = getattr(keeper5, 'P0', None) if getattr(keeper5, 'P0', None) is not None else D.keeper(lean=8, look=(12, 3, 4)); c0 = V(1.325, -.50, 1.245)
    c = c0 + V(.16 * hit, 0, .01 * hit) + up * V(.205, -.16, .10) + on * V(.02, .0, .04)
    look = (12 - 6 * up, 3 - 6 * hit + 46 * up, 4 + 6 * up); k = dict(lean=8 + 6 * up, look=look, fold=.10 + .45 * up, flare=.05 + .08 * up, phase=t * .5, hips=.015)
    P = D.keeper(**k); at = D.placed(P, B, c); inv = lambda p: D.to_her(B, at, p); way = lambda v: B.T @ np.asarray(v, float)
    reach = sm(g + 2.2, g + 3.3, t); wr = lerp(hr, V(.93, -.72, 1.42), reach); fr = lerp(V(-.93, -.30, -.18), V(-.75, -.1, .62), reach); nr = lerp(V(0, 0, -1), V(-.55, -.45, -.6), reach)
    P = D.keeper(**k, handr=dict(at=inv(wr), f=way(fr), n=way(nr), shape=HN.RELAXED), handl=dict(at=inv(hl), f=way((-.93, -.30, -.18)), n=way((0, 0, -1)), shape=HN.RELAXED), poler=tuple(way((.3, .5, .6))), polel=tuple(way((.6, -.5, .5)))); return P, B, D.placed(P, B, c)
def soft_(x): x = np.clip(x, 0., 1.); return x * x * (3 - 2 * x)
def nearer(S, eye, by):
    """the same drawing, nearer to us: every place along it comes toward the eye by so many metres, and stays where it is in the picture"""
    p, W = S; e = eye - p; p = p + e / np.linalg.norm(e, axis=1, keepdims=True) * by[:, None]; T = np.gradient(p, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); W = W - T * (W * T).sum(1, keepdims=True); return p, W / np.linalg.norm(W, axis=1, keepdims=True)
def leaning(S, eye, deg):
    """the same scarf, leaning toward us: every piece of it is turned toward the eye by so many degrees, and it keeps its length"""
    p, W = S; e = eye - p[0]; e = e / np.linalg.norm(e); d = np.diff(p, axis=0); q = np.radians(np.broadcast_to(deg, len(p)))[:-1, None]; p = p[0] + np.vstack([np.zeros(3), np.cumsum(d * np.cos(q) + e * np.linalg.norm(d, axis=1, keepdims=True) * np.sin(q), 0)]); T = np.gradient(p, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); W = W - T * (W * T).sum(1, keepdims=True); return p, W / np.linalg.norm(W, axis=1, keepdims=True)
def knot(P, B, at):
    """where the loose end leaves the wound scarf: on our side of her neck, however she lies"""
    c = P[HED:HED + 3] * .62 + (P[CHE:CHE + 3] + V(0, .035, 0)) * .38; c[2] = P[HED + 2] - .202; w = B.T @ V(0, -1., 0); w[2] = 0; return at + D.SIZE * B @ (c + w / np.linalg.norm(w) * .21)
def scarf5(t, P, B, at):
    """its loose end: it hangs down her front; when the weight goes it lifts toward us, passes on our side of her arm, and rises between hood and back. Nowhere does it go through her (measured on all drawings from 2.3 s on), and it leaves plate and hook alone"""
    g = cue('weight_gone'); s = np.linspace(0, 1, 44); f = sm(g, g + 2.4, t); u = sm(g, g + .42, t); late = sm(g + 1.3, g + 2.4, t)
    root = lerp(D.joint(P, B, at, HED) - B[:, 2] * .17 + B[:, 1] * .10 - B[:, 0] * .05, knot(P, B, at), sm(g, g + .75, t))
    S = D.scarf(root, t, length=mix(.38, .64, sm(g + .5, g + 2.6, t)), n=44, start=mix(-92 - swung(1, t), 76, f), curl=(mix(0, 42, f), mix(0, -78, f)), wave=(mix(2, 18, f), 1.0, .16), depth=(mix(3, 14, f), .9, .1), twist=(mix(mix(58, 24, f), -66, late), mix(mix(14, 110, f), 200, late), .05))
    return S if t <= g else leaning(S, RM.wide().eye, u * (mix(44, 8, late) + mix(14, 40, late) * np.clip(1 - s / .45, 0, 1)))
def R5(t, W, H):
    t2 = two(t); j, g = cue('jolt'), cue('weight_gone'); cam = RM.wide(); shake = math.exp(-max(t - j, 0) * 9) * math.sin((t - j) * 52) * (t >= j); cam.eye = cam.eye + V(-.022 * shake, 0, .014 * shake)
    G = room(W, H, cam, 'wide5') if abs(shake) < .02 else Layers(W, H).add(trace_rack, cam, np.array([BOW[0], BOW[2], 1., RM.TOP]), (-4, -1.3, -.2), (4, .02, 3.6), owner=0); G = G.copy(); S = swarm5(); lamps, caps, PL = [], [], []; out_ = sm(g, g + 3.4, t)
    for k in range(NLAMP):
        p, B = hung(k, t) if t < g + RISE5[k] else S(k, t); D.put_lamp(G, cam, p, B, LI, LAMPS + k); u = sm(.1, .8, -p[1]); free = sm(0., 1.1, t - g - RISE5[k]); lamps.append(lantern(p, .80 * (1 - free), E_, 0., .225, LAMPS + k, axis=tuple(B[:, 2]))); lamps.append(lantern(p, .80 * free, E_, 0., .30, LAMPS + k, axis=tuple(B[:, 2]), only=-5)); lamps.append(lantern(p, .50, E_, -1., .55, LAMPS + k, only=KPR, wrap=.1)); PL.append((p, B, free)); caps.append([*(p - B[:, 2] * .09), *(p + B[:, 2] * .14), .075, .06, LAMPS + k])
    sw = math.radians(swung(1, t, .95)) + .10 * soft_start(t - g - .4); put_hook(G, cam, sw)
    P, B, at = keeper5(t2); caps += D.put(G, cam, P, B, at, KEEP, KPR); caps += D.put_scarf(G, cam, scarf5(t2, P, B, at), KEEP, KPR)
    lamps += [lantern((.75, -1.7, 1.50), .34 * (1 - .55 * out_), E_, -1., 1.5, only=0), lantern((.10, -.35, 1.45), .52, E_, -1., .95, only=KPR, wrap=0.), lantern((.75, -2.6, 1.9), 1.35, 0, -1., 2.2, only=KPR, wrap=.1), lantern((.42, -.50, 1.66), 3., E_, -2., .50, only=-5, wrap=-.30)]
    def over(L): round_pools(G, cam, L, PL); hook_shadow(G, cam, L, (.36, -1.25, 1.78), sw, glow=.20 + .16 * sm(j, g, t), k=.80)
    return finish(G, cam, lamps, caps, .135, 1.3, tongue(0.), shoulder=False, ramps={LHOOK: ([0, 0, 0, 1], [0, 0, 0, 14, 14], [0, 0, 0, 15])}, over=over, paint=despeck(G))
R5.on = 1

# ------------------------------------------------------------------ R8: he comes in upright
import hall as HL
from hall import trace_hall
HALL = 62; RAMP.update({HALL + HL.HWALL: ([0, 1, 2, 3, 8], [0, 1, 2, 3, 14, 14], [0, 1, 2, 3, 14, 15]), HALL + HL.HFLOOR: ([0, 0, 1, 2, 8, 9, 10], [0, 0, 1, 2, 3, 14], [0, 0, 1, 2, 14]), HALL + HL.HSIDE: ([0, 0, 1, 2, 8], [0, 1, 2, 3, 14], [0, 1, 2, 14]), HALL + HL.HCEIL: ([0, 0, 1, 2], [0, 0, 1, 2, 3], [0, 0, 1, 2]), HALL + HL.HFRAME: ([0, 1, 8, 9, 10], [0, 1, 2, 14], [0, 1, 14]), HALL + HL.HLIGHT: ([8, 9, 10, 10],), HALL + HL.HPASS: ([0, 1, 2, 8, 9, 10, 10],)})
HP = V(5.6, .62, 2.28, 2.35, 2.95); EYE8 = V(.0, .0, 1.56)
PACES = 5; Y0_8, Y1_8 = 6.2, 1.72
def man8(t):
    """where he is: he stands in the door already when we look, black and still; his lamp comes on; and then he comes straight at us, a pace at a time. The score has the same five paces, and the tone of his lamp"""
    a, b = cue('comes_in') - .55, cue('cross_seen') - .10; n = PACES * min(max((t - a) / (b - a), 0.), 1.); st, gone = LD.walk(n); u = gone / PACES; return V(.10 + .02 * (1 - u), Y0_8 + (Y1_8 - Y0_8) * u, 0), st, 1 - sm(b - .1, b + .15, t), u
def swarm8():
    def f():
        g = np.random.default_rng(8); p = [(-.62, 2.5, 1.78), (.48, 3.3, 1.22), (-.30, 4.3, 1.45), (.95, 2.5, 2.02), (-1.25, 3.7, 1.02), (1.35, 4.4, 1.62), (.36, 2.3, 1.05), (-.78, 1.55, 1.18), (.30, 4.9, 2.1), (.80, 1.5, 1.90)]
        v = [(.05, .0, .01), (-.07, -.02, .03), (.10, -.05, .02), (-.06, -.03, -.02), (.05, .02, .02), (-.05, -.03, .0), (-.03, .03, .03), (.03, .01, .015), (-.02, -.06, -.03), (-.02, .02, -.01)]; B = [rot(g.normal(size=3), g.uniform(20, 150)) for _ in p]
        w = g.normal(size=(len(p), 3)) * .35; B[OUT8] = rot((0, 1, 0), DIE8[0]) @ rot((1, 0, 0), 12); w[OUT8] = V(.05, DIE8[1], .10); p[OUT8] = (p[OUT8][0], DIE8[2], p[OUT8][2])    # the one that goes out shows its glass till then
        def body(t): q, _, _, u = man8(t); q2 = man8(t + 1 / 60)[0]; w = (q2 - q) * 60; return np.array([[*(q + V(0, y, z)), r, *w] for y, z, r in ((0, .5, .32), (0, .95, .32), (0, 1.35, .30), (-.28, 1.33, .13), (0, 1.76, .17))])
        return Swarm(p, v, B, w, on=-1., begin=0., until=LEN['R8'] + .3, balls=body, walls=[((0, -1, 0), -5.4), ((0, 0, 1), .1), ((0, 0, -1), -2.75)])
    return once('swarm8', f)
OUT8, DIE8 = 1, [-30., .22, 3.35]                                                                         # the lamp that goes out when it touches him, at 1.92: the score knows it
def R8(t, W, H):
    t2 = two(t); cam = Cam(EYE8, EYE8 + V(0, 1, .0), 36 / 36 * 40); G = once(('hall', W, H), lambda: Layers(W, H).add(trace_hall, cam, HP, (-3, -.5, -.1), (3, HP[0] + HL.DEEP8 + .4, 3.1), base=HALL, owner=0)).copy(); q, st, wk, u = man8(t2); S = swarm8(); lamps, caps = [], []; hit = min([h[0] for h in S.hits if h[1] == OUT8 and h[2] == -2] or [2.6])
    here = 1.; burns = float(t >= cue('comes_in') - .55); Q = LD.lead(q, 180., st, wk, turn=0, nod=mix(-6, 0, u)); near = sm(cue('cross_seen') - .55, cue('cross_seen') + .1, t2)
    if here: caps += LD.put(G, cam, Q, LEAD, MAN)
    for k in range(S.n):
        p, B = S(k, t); on = 1. if k != OUT8 or t < hit else 0.; D.put_lamp(G, cam, p, B, LI if on else OI, LAMPS + k)
        if on: lamps += [lantern(p, .8, E_, 0., .30, LAMPS + k, axis=tuple(B[:, 2]), only=0), lantern(p, .16, E_, -1., 1.0, LAMPS + k, only=0), lantern(p, .30 + .55 * near, E_, -1., .55, LAMPS + k, only=MAN, wrap=.1)]
    L_ = LD.lamp(Q); lamps += [lantern(L_, .55 * burns, 0, -1., .35, MAN, only=MAN), lantern(L_, .30 * burns, 0, 0., 1.0, MAN, only=0), sun((.10, 1., .42), 1.2, 0, only=MAN, wrap=.0, shadows=False), lantern((-1.0, -.4, 2.2), .85 * near, 0, -1., 2.5, only=MAN, wrap=.1)]
    src = V(0, HP[0] + 2.3, 2.05)
    def over(L):
        fl = (G.M[::2, ::2] == HALL + HL.HFLOOR) | (G.M[::2, ::2] == HALL + HL.HSIDE); j, i, p = points(G, cam, fl); d = src - p; s = (HP[0] - p[:, 1]) / d[:, 1]; x, z = p[:, 0] + d[:, 0] * s, p[:, 2] + d[:, 2] * s; hole = np.maximum(np.abs(x) - HP[1], np.maximum(z - HP[2], -z)); g = np.clip(.5 - hole / (.03 + .05 * np.maximum(HP[0] - p[:, 1], 0)), 0, 1) * (p[:, 1] < HP[0]); sh = np.ones(len(g))
        if here:
            for b in caps:
                a0, a1 = V(*b[:3]), V(*b[3:6]); w = np.clip(((p - src) * 0 + 0).sum(1), 0, 1); t_ = np.clip((a0[1] + a1[1]) / 2, -9, 9); s2 = (t_ - p[:, 1]) / d[:, 1]; X = p + d * s2[:, None]; ab = (a1 - a0)[[0, 2]]; r_ = X[:, [0, 2]] - a0[[0, 2]]; k_ = np.clip((r_ @ ab) / (ab @ ab + 1e-9), 0, 1); dd = np.linalg.norm(r_ - k_[:, None] * ab, axis=1) - (b[6] + (b[7] - b[6]) * k_); sh = np.minimum(sh, np.where((s2 > 0) & (s2 < 1), np.clip(.5 + dd / (.02 + .06 * np.maximum(t_ - p[:, 1], 0)), 0, 1), 1))
        L[j, i, 0] += (.95 * g * sh * np.exp(-(HP[0] - p[:, 1]) / 5.)).astype(np.float32)
        q_ = G.M[::2, ::2]; j, i, p = points(G, cam, q_ == HALL + HL.HLIGHT); L[j, i, 0] = 1.
        j, i, p = points(G, cam, (q_ == HALL + HL.HPASS) | (q_ == HALL + HL.HFLOOR)); k = p[:, 1] > HP[0] + .06; j, i, p = j[k], i[k], p[k]; v = np.clip((p[:, 1] - HP[0]) / HL.DEEP8, 0, 1); L[j, i] = 0; L[j, i, 0] = np.where(G.N[j, i, 1] < -.5, .30 + .36 * v ** 1.6, .42 + .56 * v ** 1.2).astype(np.float32)    # the passage is lit from its far end: what looks at us is dark
        k = G.M[::2, ::2]; k = (k >= LEAD) & (k < LEAD + 8) & (k != LEAD + LD.GLASS)
        if here and near < 1: L[k] *= mix(.62, 1., near)
    return finish(G, cam, lamps, caps, .10, 1.6, over=over, shoulder=False, ramps={} if burns else {LEAD + LD.GLASS: ([1, 2],)}, glow={} if burns else {LEAD + LD.GLASS: .01})
R8.on = 1

# ------------------------------------------------------------------ R9: where is it?
SIGN9, HALF9 = V(.30, 0., 1.56), .285
CAM9 = Cam((.40, -6., 1.42), (.40, 0., 1.42), 36 * 6. / 2.80)
def scarf9(t, P, B, at):
    """its loose end, over her shoulder: its first third lies before the shoulder and not in it; the root stays in the wound scarf"""
    s = np.linspace(0, 1, 44); S = D.scarf(D.joint(P, B, at, HED) - B[:, 2] * .17 + B[:, 1] * .02 - B[:, 0] * .10, t, length=1.15, n=44, start=60, curl=(-70, 60), wave=(22, 1.1, .10), depth=(12, .9, .08), twist=(15, 100, .05)); return nearer(S, CAM9.eye, .15 * soft_(s / .16) * (1 - soft_((s - .25) / .35)))
def wall_sign(G, cam, lamp, c, half, T9):
    """the light through the plate, on the wall y = 0. The far side of it is a little bigger, as it is further off"""
    w = np.nonzero(G.M == WALL); f = cam.f * cam.mm / 36; d = f + ((w[1] + .5) / G.w - .5)[:, None] * cam.r + ((G.h / 2 - w[0] - .5) / G.w)[:, None] * cam.u; s = -cam.eye[1] / d[:, 1]; x, z = cam.eye[0] + d[:, 0] * s, cam.eye[2] + d[:, 2] * s; k = 1 + .16 * (x - c[0]) / half; return w, sign.cut((x - c[0]) / half / k, (z - c[2]) / half / k, .15, .035), np.hypot(x - c[0], z - c[2])
# Her own light gives her away. He asks with white rays; she answers, and does not mean to, with orange ones. It is K1's picture, small, from one slat
LOWERS9 = 5.75                                                                                           # he needs no answer any more: the plate goes down, the sign goes out and the hook is dark, as R10 begins (None: the sign stays to the end)
ON_HER, ON_HOOK = (-36., 19.), (0., -3.)                                                                  # his helmet (turn, nod): the whole cross, bowed to her; and in profile, level, to the hook. (In leader.py a nod above 0 looks DOWN)
def still9(t):
    """the clock of all that drifts: lamps, scarf, breath. It runs down as she looks up, stands while her light lies on the hook, and goes on when he turns his head"""
    def f(): b, x = cue('she_looks'), cue('cross_turns'); g = np.linspace(0, LEN['R9'] + .5, 2801); v = np.array([1 - sm(b - .50, b, u) * (1 - sm(x, x + 1.2, u)) for u in g]); return g, np.r_[0., np.cumsum((v[1:] + v[:-1]) / 2 * np.diff(g))]
    g, q = once('still9', f); return float(np.interp(t, g, q))
def swarm9():
    """the lamps of draft 1; but the one that hung at the top before the wall over the hook is now over her, further right: there the big shadow falls"""
    def f():
        g = np.random.default_rng(3); p = [(-.05, -2.1, 2.02), (.62, -.55, .88), (1.12, -2.3, 1.98), (-.72, -.40, 2.47), (1.72, -.35, 1.92), (.12, -1.9, .84), (1.16, -.35, 2.13)]; v = [(.035, .0, -.015), (.02, .01, .02), (.022, .0, .008), (.01, .0, .0), (.012, .0, -.035), (.02, .0, .015), (-.012, 0, .006)]
        return Swarm(p, v, [rot(g.normal(size=3), g.uniform(20, 150)) for _ in p], g.normal(size=(len(p), 3)) * .22, on=-1., begin=0., until=LEN['R9'] + .3, walls=[((0, -1, 0), .02)])
    return once('swarm9', f)
def slat9(t):
    """her one slat, frame by frame -> (how far it is open, how much of its fan of light is left). Two frames half open (the round is there, in ruled lines), twelve open; then it closes in four steps, and each takes a ray from either side, so that the hook is the last thing she lights"""
    n = math.floor((t - cue('she_looks')) * 24 + 1e-6); return (0., 1.) if not 0 <= n < 18 else (.75, 1.) if n < 2 else (1., 1.) if n < 14 else (1., (.7, .5, .3, .1)[n - 14])
def keeper9(t, v=0.):
    """afloat, small, her hand on the edge of the counter. The plate goes to the sign; then up to the hook, and there her light falls out of her; and then round to him, and it is shut"""
    a, b, c = cue('sign_shown'), cue('she_looks'), cue('she_turns'); u = still9(t); bob = .012 * math.sin(u * 1.1); hk = float(track(t, (b - .50, 0.), (b, 1.), (c - .10, 1.), (c + .50, 0.)))
    F = track(t, (a + .18, V(-1., -.34, -.04)), (a + .62, V(-1., .34, -.10)), (b - .42, V(-1., .34, -.10)), (b, V(-.80, -.14, .58)), (c - .08, V(-.80, -.14, .58)), (c + .42, V(-1., -.50, .02))); tilt = float(track(t, (a + .18, 3.), (a + .7, 0.), (b - .42, 0.), (b, -7.), (c - .1, -7.), (c + .5, 9.)))
    r = rot((0, 1, 0), -34 + 7 * hk); B = turned(r @ V(-.93, -.36, 0), r @ V(0, 0, 1)); c0 = V(1.42, -.74, 1.20 + bob) + hk * V(-.030, .015, .022)
    k = dict(lean=16, look=aimed(B, F, tilt), fold=.62, flare=.10, phase=.4 * u, open=float(v > 0)); P = D.keeper(**k); at = D.placed(P, B, c0); inv = lambda p: D.to_her(B, at, p); way = lambda v: B.T @ np.asarray(v, float); grip = V(1.13, -.93, .925); mine = D.joint(P, B, at, CHE) + V(-.18, -.16, -.06)
    P = D.keeper(**k, handl=dict(at=inv(grip), f=way((-.93, -.2, -.25)), n=way((0, 0, -1)), shape=HN.RELAXED), handr=dict(at=inv(mine), f=way((-.3, -.8, .5)), n=way((.6, .2, .3)), shape=HN.FIST), polel=tuple(way((.5, -.6, .2))), poler=tuple(way((-.2, .3, -1.)))); return P, B, D.placed(P, B, c0)
SWING9, M9, C9, O9, R9_ = math.radians(24), 1.61, V(.650, 0., 1.885), V(.622, 0., 1.890), .270             # how the hook hangs; how many times bigger its shadow is; where on the wall its middle falls (all of it in the picture, its bend over the corner of the sign); the round of light about it, a little further from the hook itself, and half its width
def her_light(swing):
    """where a light has to stand to throw the middle of the hook on C9, so many times bigger. (It is her mouth's light; that it stands a little lower than her mouth nobody can see)"""
    B = np.array(hook_caps(swing))[:-1]; h = (B[:, :3].min(0) + B[:, 3:6].max(0)) / 2; return (M9 * h - C9) / (M9 - 1)
def aim9(cam, m):
    """her fan of light as it lies in the picture: from where on the wall (as we see it), which way, how far, and half its angle"""
    e = cam.eye; q = e + (m - e) * e[1] / (e[1] - m[1]); v = O9 - q; d = math.hypot(v[0], v[2]); return q, math.atan2(v[2], v[0]), d, math.asin(min(R9_ / d, .99)) * .95
def fan9(cam, m, W, H, left):
    """where her light still falls when only this share of the fan is left: a wedge about its middle ray; and her chin and her hand, behind it"""
    q, w, _, half = aim9(cam, m); u, v = (np.arange(W) + .5) / W - .5, (H / 2 - np.arange(H) - .5) / W; d = (cam.f * cam.mm / 36)[None, None] + u[None, :, None] * cam.r + v[:, None, None] * cam.u; x = cam.eye + d * (-cam.eye[1] / d[..., 1])[..., None] - q; c, s = math.cos(w), math.sin(w); on, off = x[..., 0] * c + x[..., 2] * s, np.abs(x[..., 2] * c - x[..., 0] * s)
    return (on < 0) | (off < on * math.tan(half * left) + .006 * left + .0035)
def her_rays(cam, m, l, caps, left=1., n=11):
    """ruled lines from her slat to the far edge of the pool, as in K1: one that meets the hook ends there, and none is drawn over the hook's shadow"""
    e = cam.eye; wall = lambda x: e + (x - e) * e[1] / (e[1] - x[1]); q, w, D_, half = aim9(cam, m); r = R9_; L = []; B = np.array(caps, float); wide = V(-math.sin(w), 0, math.cos(w)) * .006
    for k in range(n):
        g = 2 * k / (n - 1) - 1
        if abs(g) > left + 1e-6: continue
        an = half * g; s = D_ * math.cos(an) + math.sqrt(max(r * r - (D_ * math.sin(an)) ** 2, 0.)); f = m + wide * g; p = V(q[0] + s * math.cos(w + an), -.004, q[2] + s * math.sin(w + an)); a = None; S = np.linspace(0, 1, 161)
        for i, x in enumerate(S):
            y = f + (p - f) * x; g_ = wall(y) - SIGN9; stop = x > 0 and (shaded(*e, *wall(y), B[:-1], .002) or (g_[0] < HALF9 * .985 and abs(g_[2]) < HALF9 * 1.02)); hid = stop or i == len(S) - 1 or shaded(*l, *wall(y), B, .011)      # stop: here the ray meets the hook, as we see it, or comes to the edge of the white sign: there his light is
            if hid and a is not None: L.append((f + (p - f) * a, y, 3.4 - 2.2 * a, 3.4 - 2.2 * x)); a = None
            elif not hid and a is None: a = x
            if stop: break
    return L
def one_slat(G, cam, P, B, at, z0=.006, half=.0085):
    """for finish(paint=): her whole mouth is lit; all of it but one slat goes black"""
    def f(T, K):
        s = (G.M == KEEP + KP.MLIT) | (G.M == KEEP + KP.MCORE)
        if not s.any(): return
        j, i = np.nonzero(s); q = cam.f * cam.mm / 36; d = q + ((i + .5) / G.w - .5)[:, None] * cam.r + ((G.h / 2 - j - .5) / G.w)[:, None] * cam.u; d /= np.linalg.norm(d, axis=1, keepdims=True); x = (cam.eye + d * G.Z[j, i][:, None] - at) @ B / D.SIZE - P[HED:HED + 3]; z = x @ P[HU:HU + 3] - PZ + .046; k = np.abs(z - z0) > half; T[j[k], i[k]] = 0.; K[j[k], i[k]] = 0
    return f
def draw9(t, W, H, v, left=1.):
    """the drawing: her slat open by v, and this much of her fan of light left"""
    t2 = two(t); u, u2 = still9(t), still9(t2); a, x = cue('sign_shown'), cue('cross_turns'); cam = CAM9; G = room(W, H, cam, 'wide9').copy(); S = swarm9(); lamps, caps = [], []; z = LOWERS9 or 99.; show = 1. if a - .001 <= t2 < z - .001 else 0.; raise_ = sm(a - .75, a - .04, t2) * (1 - sm(z - .06, z + .62, t2)); he = sm(x - .01, x + .95, t2)
    yaw = -104.; Q0 = LD.lead((-.44, -1.12, 0.), yaw, nod=-3, turn=0); L_ = LD.lamp(Q0); w = (SIGN9 - L_) / np.linalg.norm(SIGN9 - L_); low = L_ + V(.02, -.20, -.34); c = lerp(low, L_ + w * .235, raise_); Q = LD.lead((-.44, -1.12, 0.), yaw, turn=mix(ON_HER[0], ON_HOOK[0], he), nod=mix(ON_HER[1], ON_HOOK[1], he), hold=(c, lerp(V(.3, .5, .8), w, raise_))); caps += LD.put(G, cam, Q, LEAD, MAN)
    for k in range(S.n):
        p, B = S(k, u); D.put_lamp(G, cam, p, B, LI, LAMPS + k); lamps += lit(p, B, k, power=.80, reach=.26, wall=.16, far=.8); lamps.append(lantern(p, .34, E_, -1., .5, LAMPS + k, only=KPR, wrap=.1)); lamps.append(lantern(p, .30, E_, -1., .5, LAMPS + k, only=MAN, wrap=.1))
    put_hook(G, cam, SWING9); P, B, at = keeper9(t2, v); caps += D.put(G, cam, P, B, at, KEEP, KPR); caps += D.put_scarf(G, cam, scarf9(u2, P, B, at), KEEP, KPR)
    ws, s, dist = wall_sign(G, cam, L_, SIGN9, HALF9, None); rays = []; hc = hook_caps(SWING9); mine = ()
    if show:
        k = s > .5; G.M[ws[0][k], ws[1][k]] = SIGNM; e = L_ + w * .245; r = w * 0 + V(1, 0, 0); r = r - w * (r @ w); r /= np.linalg.norm(r); u_ = np.cross(r, w)
        for X_, y in ((-1, 1), (1, 1), (1, -1), (-1, -1), (0, 1), (1, 0), (0, -1), (-1, 0)): X = .85 * X_ / (1 - .136 * X_); rays.append((e + (r * X_ + u_ * y) * LD.PL * .85, SIGN9 + V(X, 0, .85 * y * (1 + .16 * X)) * HALF9 + V(0, -.004, 0), 1.5, 2.2))    # from the corners of his plate to the corners of the sign
    white = 1 - .45 * v
    lamps += [lantern(L_, .8, 0, -1., .30, MAN, only=MAN, wrap=.05), lantern(L_ + V(-.1, -1.6, .9), .55, 0, -1., 1.6, only=MAN, wrap=.0), lantern((.55, -.45, 1.5), 1.0 * show, 0, -1., .75, only=KPR, wrap=.1), lantern((.44, -.20, 1.61), 3.2 * show * white, 0, -2., .45, only=-5, wrap=-.05), lantern((.40, -1.2, 1.75), .62 * show * white, 0, -2., 2.0, only=-5, wrap=.55), lantern((.75, -2.8, 2.1), .60, 0, -1., 2.2, only=KPR, wrap=.1)]
    if v > 0:
        m = D.mouth(P, B, at); l = her_light(SWING9); mine = her_rays(cam, m[0] + m[1] * .02, l, hc, left) if v > .9 else ()
        lamps += [pool(l, .42 * v, O9, R9_, holder=KPR), lantern(m[0] + m[1] * .055 - m[2] * .075, .7 * v, E_, -1., .11, KPR, only=KPR, wrap=.1), lantern(BOW + V(.24, -.28, -.08), 1.5 * v, E_, -2., .5, only=-5, wrap=-.12)]
        if v > .7: j, i = np.nonzero(G.M == SIGNM); d = cam.f * cam.mm / 36 + ((i + .5) / G.w - .5)[:, None] * cam.r + ((G.h / 2 - j - .5) / G.w)[:, None] * cam.u; k = thrown(cam.eye - d * (cam.eye[1] / d[:, 1])[:, None], l, np.array(hc, float), .02, np.ones(len(j))) < .5; G.M[j[k], i[k]] = WALL    # on the white sign it is as black as beside it
    def over(L):
        if not show: return
        m = G.M[::2, ::2]; j, i, p = points(G, cam, (m == SIGNM)); q = np.hypot(p[:, 0] - SIGN9[0] + .06, p[:, 2] - SIGN9[2] + .05); L[j, i] = 0; L[j, i, 0] = (.98 - .85 * (q / .40) ** 2).astype(np.float32); j, i, p = points(G, cam, (m == WALL) | (m == IRON_)); q = np.hypot(p[:, 0] - SIGN9[0], p[:, 2] - SIGN9[2]); L[j, i, 0] += (.26 * np.exp(-(np.maximum(q - .26, 0) / .30) ** 1.4)).astype(np.float32)
        if v > 0: j, i, p = points(G, cam, (m == WALL) | (m == IRON_) | (m == SIGNM)); g = sms(R9_ * 1.12, R9_ * .80, np.hypot(p[:, 0] - O9[0], p[:, 2] - O9[2])); s_ = g > 0; j, i = j[s_], i[s_]; un = thrown(p[s_], her_light(SWING9), np.array(hc, float), .02, np.ones(len(j))); L[j, i] *= (1 - min(v * 1.4, 1.) * .9 * g[s_] * (1 - un))[:, None].astype(np.float32)
    return finish(G, cam, lamps, caps + hc, .13, 1.3, tongue(v), shoulder=False, over=over, rays=rays, ray=10, paint=one_slat(G, cam, P, B, at, half=.0085 * max(left, .4)) if v > 0 else None, after=(lambda im, Z: rule(im, Z, cam, mine, 14)) if len(mine) else None, ramps={**HOOK_, LHOOK: ([0, 1, 8, 9, 10, 10] if show else [0, 0, 1, 2], [0, 1, 2, 14, 14] if v > 0 else [0, 0, 1, 2], [0, 1, 8, 15]), SIGNM: ([2, 8, 9, 10, 10],) * 3})
def R9(t, W, H):
    v, left = slat9(t)
    if left == 1: return draw9(t, W, H, v)
    m = D.mouth(*keeper9(two(t), v)); return np.where(fan9(CAM9, m[0] + m[1] * .02, W, H, left)[..., None], draw9(t, W, H, v, left), draw9(t, W, H, 0.))
R9.on = 1

# ------------------------------------------------------------------ R10: short, short
E10 = V(.10, -3.05, 1.63)
CAM10 = Cam(E10, V(1.02, -.70, 1.40), 46)
AT10 = V(1.30, -.80, 1.22)
def keeper10(t):
    """near. Two short ones and she nods with each; the long one; and then she goes slowly back, and her shutter stays open, and it is dark"""
    h, l = cue('hello_end'), cue('last_line'); u = t - h; hit = t > l + .02; nod = 0. if hit else max(sm(a - .10, a + .06, u) * (1 - sm(b - .02, b + .20, u)) for a, b in GREET); go = max(t - l - .04, 0.); back = go / (go + 1.1); say = 0. if hit else says(u)
    f = unit(V(-.62, -1., .10)); B = turned(f, V(-.12, .10, 1)); B = rot((.7, -.45, 0), 26 * back) @ B; c = AT10 + V(0, 0, .010 * math.sin(t * 1.1)) + V(.34, .42, .10) * back
    k = dict(lean=14 - 8 * back, look=(4 - 9 * back, 6 + 8 * nod + 20 * back, 7 + 12 * back), fold=.45, flare=.10, phase=.4 * t, open=mix(1., .6, sm(0, .4, go)) if hit else say, hd=(0, 0, .010 * nod)); P = D.keeper(**k); at = D.placed(P, B, c); inv = lambda p: D.to_her(B, at, p); way = lambda v: B.T @ np.asarray(v, float); ch = D.joint(P, B, at, CHE)
    R_, F_x = B[:, 0], B[:, 1]; P = D.keeper(**k, handr=dict(at=inv(ch + R_ * (.13 + .16 * back) + F_x * .30 + B[:, 2] * (-.10 + .10 * back)), f=way(-R_ * .7 + F_x * .3 + B[:, 2] * .5), n=way(-F_x), shape=HN.RELAXED), handl=dict(at=inv(ch - R_ * (.16 + .20 * back) + F_x * .28 + B[:, 2] * (-.16 + .12 * back)), f=way(R_ * .6 + F_x * .5 + B[:, 2] * .4), n=way(-F_x), shape=HN.RELAXED)); return P, B, D.placed(P, B, c), say
def swarm10():
    def f():
        g = np.random.default_rng(14); p = [(.45, -.35, 1.95), (1.95, -.45, 1.92), (.62, -.5, .92), (2.05, -.9, 1.02), (1.28, -.25, 2.05)]; v = [(.02, .0, -.01), (-.03, .0, -.01), (.03, .01, .02), (-.02, .0, .02), (.01, 0, -.01)]; return Swarm(p, v, [rot(g.normal(size=3), g.uniform(20, 150)) for _ in p], g.normal(size=(len(p), 3)) * .22, on=-1., begin=0., until=LEN['R10'] + .3, walls=[((0, -1, 0), .02)])
    return once('swarm10', f)
def R10(t, W, H):
    t2 = two(t); h, l = cue('hello_end'), cue('last_line'); cam = CAM10; G = room(W, H, cam, 'near10').copy(); S = swarm10(); lamps, caps = [], []; P, B, at, say = keeper10(t2); m = D.mouth(P, B, at); Q = LD.lead((-.02, -2.12, 0.), math.degrees(math.atan2(-(AT10[0] + .02), AT10[1] + 2.12)), nod=-6, turn=0); caps += LD.put(G, cam, Q, LEAD, MAN)
    if whiteline.now(t, l, 9): say = 0.                                                                    # in the second drawing of the line her lamp is out, and she has not moved yet
    long_ = say > 0 and t2 >= h + .95; F3 = say if long_ else 0.; cls = F_ if long_ else E_
    for k in range(S.n):
        p, C = S(k, t); D.put_lamp(G, cam, p, C, LI, LAMPS + k); lamps += lit(p, C, k, power=.7, reach=.24, wall=.12, far=.8)
        if long_: lamps.append(lantern(m[0] + m[1] * .12, 1.5 * F3, F_, -2., 1.05, only=LAMPS + k, wrap=.05))
    put_hook(G, cam, math.radians(24)); caps += D.put(G, cam, P, B, at, KEEP, KPR); root = D.joint(P, B, at, HED) - B[:, 2] * .17 + B[:, 0] * .12
    caps += D.put_scarf(G, cam, D.scarf(root, t2, length=1.25, n=28, start=150, curl=(-75, 80), wave=(26, 1.1, .12), depth=(14, .9, .09), twist=(15, 100, .06)), KEEP, KPR); L_ = LD.lamp(Q)
    lamps += [lantern(L_ + V(.0, .1, .1), .62, 0, -1., 2.4, only=KPR, wrap=.0), lantern(L_, .5, 0, -1., .5, MAN, only=MAN), lantern(L_, .26, 0, 0., 1.6, MAN, only=0), lantern((-1.2, -3.6, 2.6), .7, 0, -1., 1.6, only=MAN, wrap=0)]; rays = ()
    if say > 0:
        k = 2.6 * F3 if long_ else .85 * say; q = glim.mouth(m[0], 1.1 * k, m[1], m[2], .9 + .6 * long_, KPR); q[5] = cls; lamps += [q, lantern(m[0] + m[1] * .06 - m[2] * .05, 1.7 * k ** .5, cls, -1., .19 + .10 * long_, KPR, only=KPR, wrap=.15), lantern(m[0] + m[1] * .1, (.20 + .10 * long_) * k, cls, -1., .9 + .5 * long_, KPR, only=0), lantern(m[0], (.50 + .25 * long_) * k, cls, -1., .8 + .3 * long_, KPR, only=MAN, wrap=.05)]
        if long_: lamps.append(lantern(m[0] + m[1] * .20, 1.6 * F3, F_, -2., .95, only=-5, wrap=0))
        o = m[0] + m[1] * .015; rays = fan(cam, o, LD.head(Q) - o, 12 + 6 * long_, 11, lambda d, i: ((.95 if i % 2 == 0 else .6) * (1. + .5 * long_), .4), m[2] * .021, 3.4)
    def aft(im, Z):
        """what kills her: ruled from his lamp, straight through the plate, and out of the picture. Two drawings, and nothing but his own body hides it"""
        if (whiteline.now(t, l, 2)) is None: return im
        return whiteline.line(im, np.where((G.M >= LEAD) & (G.M < LEAD + 8), Z, 1e9).astype(np.float32), cam, L_, m[0], t, l, n=3, wide=6., root=1.6)
    return finish(G, cam, lamps, caps, .12, 1.2, tongue(float(say > 0)), shoulder=True, after=aft, rays=rays, ray=15 if long_ else 14, ramps=HOOK_)
R10.on = 1

# ------------------------------------------------------------------ K7: the dawn is on her
import dawn as DW
CAM7 = DW.cam1(.8)
def seen(cam, x, y, d):
    """the point of the world that is seen at (x, y), shares of W and of H from the upper left, d metres in front of the camera"""
    k = 36. / cam.mm; return cam.eye + d * (cam.f + cam.r * (x - .5) * k + cam.u * (.5 - y) * k * 9 / 16)
def curve(pts, n):
    """n points evenly along a smooth curve through pts"""
    from scipy.interpolate import CubicSpline
    p = np.array(pts, float); q = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]; c = CubicSpline(q, p); s = c(np.linspace(0, q[-1], 400)); l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s, axis=0), axis=1))]; return np.stack([np.interp(np.linspace(0, l[-1], n), l, s[:, k]) for k in range(3)], 1)
DAWN7 = unit(CAM7.r * .72 + CAM7.f * .30 - CAM7.u * .52)                                                  # toward the light: to the right, below, and outside
KR7 = {KEEP + k: ([0, 0, 1, 2, 3], [0, 0, 1, 13, 14, 14], [0, 1, 2, 14, 15]) for k in range(25)}
KR7.update({KEEP + PLATE: ([0, 1, 2, 3, 8], [0, 1, 13, 14, 14, 15], [0, 1, 8, 9, 14, 15]), KEEP + HOOD: ([0, 0, 1, 2, 3], [0, 0, 1, 13, 14], [0, 0, 1, 14, 15]), KEEP + SCARF: ([0, 1, 2, 3, 8], [0, 1, 2, 13, 14, 14], [0, 1, 2, 14, 15]), KEEP + STRIPE: ([0, 0, 1, 2], [0, 0, 1, 13, 14], [0, 1, 2, 14]), KEEP + MLIT: ([0, 1, 2],) * 3, KEEP + MCORE: ([0, 1, 2],) * 3, OI: ([0, 0, 1, 2, 3], [0, 0, 1, 13, 14, 14], [0, 0, 1, 14]), OG: ([0, 1, 2, 3], [0, 1, 13, 14, 14], [0, 1, 2, 14]), TI: ([0, 0, 1, 2], [0, 0, 1, 13, 14], [0, 0, 1, 14, 15])})
HER7 = seen(CAM7, .425, .400, 4.35)                                                                      # her breast
OPEN = HN.shape((11, 2.5, -6, -16), ((13, 17, 8), (17, 21, 9), (20, 24, 11), (23, 26, 12)), (42, 10, 40, 8, 6))    # a hand with nothing in it
def keeper7(t):
    """on her side, as one sleeps: knees drawn up, one arm out; her head is toward the light. One degree a second"""
    f, r, u = CAM7.f, CAM7.r, CAM7.u; a = math.radians(13 + 1.0 * (t - 4)); up = r * math.cos(a) + u * math.sin(a); face = r * .30 - u * .80 - f * .52; face = unit(face - up * (face @ up)); B = turned(face, up); k = dict(lean=27, bend=-3, twist=8, look=(16, 26, -10), fold=.60, flare=.13, phase=1. + .12 * t, open=.75)
    P = D.keeper(**k); pel = P[PEL:PEL + 3]; legs = [(pel + V(.10, .40, -.20), pel + V(.07, .26, -.58)), (pel + V(-.12, .31, -.31), pel + V(-.10, .07, -.66))]; k.update(legs=legs, skirt=V(0, .36, -.36))
    P = D.keeper(**k); at = D.placed(P, B, HER7); inv = lambda p: D.to_her(B, at, p); way = lambda v: B.T @ np.asarray(v, float); s_ = r * math.sin(a) * -1 + u * math.cos(a); q = lambda x, y, z: HER7 + up * x + s_ * y - f * z                            # along her, across, toward us
    P = D.keeper(**k, handl=dict(at=inv(q(.16, -.42, .14)), f=way(-s_ * .80 + up * .55 + f * .05), n=way(-f * .85 - up * .35), shape=OPEN), handr=dict(at=inv(q(.12, -.24, -.10)), f=way(-s_ * .7 + up * .45), n=way(-up * .3 - f * .6), shape=HN.RELAXED), polel=tuple(way(-up * .9 - s_ * .1 - f * .5)), poler=tuple(way(-up * .3 - s_ * .2 + f * .8))); return P, B, D.placed(P, B, HER7)
LAMP7 = seen(CAM7, .805, .485, 4.2)                                                                      # the one that is still burning
OUT7 = [(seen(CAM7, .345, .120, 4.6), (.35, .1, .9), 40), (seen(CAM7, .925, .155, 3.9), (-.8, .2, -.35), 110)]
def scarf7(t, root):
    """one long slow S, from her neck to the lamp; it turns over once, and a small wave runs along it"""
    P = [(.580, .262, 4.2), (.640, .252, 4.1), (.690, .330, 4.05), (.722, .415, 4.0), (.765, .432, 4.0)]; W_ = [.0, .010, .016, .018, .014]; pts = [root] + [seen(CAM7, x + .3 * a * math.sin(2 * math.pi * (.05 * t - .16 * i)), y + a * math.sin(2 * math.pi * (.055 * t - .17 * i + .1)), d) for i, ((x, y, d), a) in enumerate(zip(P, W_))]
    p = curve(pts, 44); T = np.gradient(p, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True); s = np.linspace(0, 1, len(p)); N = np.cross(T, CAM7.f); N /= np.linalg.norm(N, axis=1, keepdims=True); q = np.radians(-38 + 172 * sms(.30, .86, s) + 7 * np.sin(2 * np.pi * (.9 * s - .05 * t))); W = N * np.cos(q)[:, None] + np.cross(N, T) * np.sin(q)[:, None]; return p, W
def beads7():
    """one string, round, few: from her breast down toward the light"""
    pts = [seen(CAM7, *q) for q in ((.452, .470, 4.1), (.490, .565, 4.0), (.545, .610, 3.95), (.600, .612, 3.9), (.655, .580, 3.9))]; n = 9; p = curve(pts, 60); u = np.linspace(0, 1, n) ** 1.12; q = np.stack([np.interp(u, np.linspace(0, 1, 60), p[:, k]) for k in range(3)], 1); r = np.array([.020, .031, .024, .036, .027, .031, .022, .017, .013])[:n] * .92
    return np.column_stack([q, r, np.full(n, .03), np.arange(n) * .7, np.arange(n), np.zeros(n), np.zeros(n)])
def even(a, b, t, soft=.22):
    """0 before a, 1 after b, and between them it climbs at one speed: only its beginning and its end are soft"""
    u = min(max((t - a) / (b - a), 0.), 1.); k = 1 / (1 - soft); return k * u * u / (2 * soft) if u < soft else k * (u - soft / 2) if u < 1 - soft else 1 - k * (1 - u) ** 2 / (2 * soft)
def hem7(img, G, Z, b, H):
    """one engraved line down the edges that look at the light (to the right and below): violet before the dawn; then a crimson one swells over it, and an orange one over that. And round her plate a thin violet one, so that it is told from the hood in the dark"""
    m = (G.M >= KEEP) & (G.M < LEAD) & (G.Z <= Z + 1e-3); out = ~m; sc = (G.M == KEEP + SCARF) | (G.M == KEEP + STRIPE); k = 2 * H / 1080
    p = m & np.isin(G.M, [KEEP + q for q in (PLATE, EDGE, FRAME, SLAT, MLIT, MCORE)]); r = 2.0 * k; q = int(math.ceil(r)); yy, xx = np.mgrid[-q:q + 1, -q:q + 1]; ring = p & (cv2.erode(p.astype(np.uint8), (np.hypot(yy, xx) <= r).astype(np.uint8)) == 0); v = 1 - sm(.30, .75, b); img[ring] = img[ring] * (1 - v) + burin.LIN[3] * v
    for sel, px, dy, dx in ((m & sc, 3.0, 1., .45), (m & ~sc, 2.2, .8, .6)):
        far = np.full(m.shape, 99., np.float32)
        for i in range(int(math.ceil(px * k)), 0, -1):
            y, x = int(round(dy * i)), int(round(dx * i)); q = np.zeros_like(out); q[:out.shape[0] - y, :out.shape[1] - x] = out[y:, x:]; far[sel & q] = i
        for reg, w in ((3, .8), (13, sm(.06, .42, b)), (14, sm(.30, .80, b))):
            a = np.clip(px * k * w - far + 1, 0, 1)[..., None]
            if w > 0: img[:] = img * (1 - a) + burin.LIN[reg] * a
def K7(t, W, H):
    w, h = 2 * W, 2 * H; cam = CAM7; dw = cue('dawn_on_her'); b = even(dw - 1.35, dw + 4.1, t); I, F, M = DW.sky(w, h, .05 + .95 * b, .048 + .127 * b, .9 * b, DW.SUNX); T = I / (DW.SN[M] - 1); img = DW.cut(M, T, F, H); open_ = M == 0
    for x, y, s, hh in DW.stars():
        k = 1 - sm(hh * 1.5 - .12, hh * 1.5 + .10, b * .95)
        if k > .02: DW.dot(img, open_, w / 2 + x * h, h / 2 - y * h, s * h / 1080 * 1.1 * k ** .5, 10 if s > 1.5 else 9)
    G = Layers(W, H); P, B, at = keeper7(t); caps = D.put(G, cam, P, B, at, KEEP, KPR); root = D.joint(P, B, at, HED) - B[:, 2] * .165 + B[:, 0] * .02 - B[:, 1] * .08; caps += D.put_scarf(G, cam, scarf7(t, root), KEEP, KPR); lamps = []
    for k, (p, ax, yw, on) in enumerate([(LAMP7, (.10, .05, 1.), 30, 1)] + [(*q, 0) for q in OUT7]):
        C = rot(V(*ax), yw) @ turned((.2, .9, .1), ax); D.put_lamp(G, cam, p, C, TI if on else OI, LAMPS + k); caps.append([*(p - C[:, 2] * .09), *(p + C[:, 2] * .14), .075, .06, LAMPS + k])
        if on: lamps += [lantern(p, 1.2, F_, -1., .30, LAMPS + k, only=KPR, wrap=.1)]
    lamps += [sun(DAWN7, 1.5 * b, E_, wrap=.0, size=.012), sun(cam.r * .35 + cam.f * .62 + cam.u * .62, .95 * (1 - .75 * b), 0, shadows=False), sun(-cam.f * .8 - cam.r * .45 + cam.u * .5, .10, 0, shadows=False)]
    S = unit((.24, 1., .17)); MR, TR, FR, Z = DW.room(w, h, cam.row(), S, np.array([c[:8] for c in caps]), b, .15 + .85 * b); q = DW.cut(MR, TR, FR, H); k = MR >= 0; img[k] = q[k]
    ink = page(G, cam, lamps, caps, .15, 1.7, tongue(0.), KR7); k = (G.M >= 0) & (G.Z < Z); img[k] = ink[k]; Z[k] = G.Z[k]
    hem7(img, G, Z, b, H); beads.lay(img, Z, cam, beads7(), key=(.80, -.50, -.05), spark=14); return burin.down(img, 2)
K7.on = 1
def page(G, cam, lamps, caps, amb, rimk, glow={}, ramps={}, pitch=6.5, blur=.9):
    """finish(), but the page is kept large and nothing is drawn where there is nothing"""
    keep = {}
    def aft(im, Z): keep['im'] = im; return im
    finish(G, cam, lamps, caps, amb, rimk, glow, ramps, after=aft, shoulder=False); return keep['im']
