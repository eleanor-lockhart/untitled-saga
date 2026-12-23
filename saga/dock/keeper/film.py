"""K1, K3, K4, K5, K6: the keeper of the lamps, her hook, and what comes. kbase.py: what all of it stands on; kbody.py: her; krib.py: the end of her scarf; kwin.py: the great window, the sky, the rows."""
import crimson, sys, pathlib
from kbase import *
from clock import cue, greet, GREET, FPS, LEN, TURN, AXIS, MEET
from tools import sm, mix, two, keys
from lroom import *
from rack import trace_rack                                                                              # the lamp room's wall with all twelve small hooks (lroom.trace_set loses most of them at 1920; copied from the lamproom's folder)
import kbody as KP, krib, glim
import hand as HN
HERE = ME; jitdir(ME / 'kbody.py', ME / 'krib.py', __file__)
KEEP = 20; KPR = 20; RIB = 70                                                                            # her materials begin at 20 (the room has 0..9); whose surface: hers
RAMP = {**RAMPS, **{KEEP + k: v for k, v in KP.RAMPS.items()}, RIB: KP.WOOL, RIB + 1: KP.RAMPS[KP.STRIPE]}
HOOK_ = {IRON_: (IRONR[0], [0, 0, 1, 2, 3], IRONR[2]), LHOOK: ([0, 1, 2, 8], [0, 1, 2, 14, 14], [0, 1, 8, 15])}                                        # the hook, when her light is on it
_keep = {}
def once(key, f):
    """what stands still is worked out once for each size"""
    if key not in _keep: _keep[key] = f()
    return _keep[key]
def tongue(v): return {KEEP + KP.MLIT: v, KEEP + KP.MCORE: v}                                            # the shutter lit from inside
def finish(G, cam, lamps, caps, amb, rimk, glow={}, pitch=6.5, blur=.9, shoulder=True, weave=True, ramps={}, rays=()):
    W, H = G.W, G.H; L = np.zeros((H, W, 3), np.float32); shine(G.M, G.Z, G.N, G.A, G.O, cam.row(), W, H, np.array(lamps, float).reshape(-1, 20), np.array(caps, float), amb, rimk, L); k = blur * H / 540
    if k > .3: L = soft(G.M, L, k)
    inks = Inks({**RAMP, **ramps}, {**LIT, **{m: max(v, .01) for m, v in glow.items()}}); T, K = tones(G, L, inks, shoulder, weave); return print_(G, T, K, inks, pitch, after=lambda im: rule(im, G.Z, cam, rays))
def says(t):
    """the hello as her shutter does it, on twos: 0 shut and black, .5 half open (one drawing, as each of the three begins), 1 open"""
    q = lambda u: greet(u + 1 / FPS) > .55
    return 0. if not q(t) else 1. if q(t - 2 / FPS) else .5
def chin(t): return max(sm(a - .10, a + .06, t) * (1 - sm(b - .02, b + .20, t)) for a, b in GREET)       # the small lift of the chin that goes with each of the three
def on_counter(x, y, yaw, at, right, top=TOP): c, q = math.cos(-yaw), math.sin(-yaw); X, Y = (x - at[0]) / KP.SIZE, (y - at[1]) / KP.SIZE; return dict(at=(X * c - Y * q, X * q + Y * c, (top + .052) / KP.SIZE), f=(0, 1, -.22), n=(.12 if right else -.12, .1, -1), shape=HN.RELAXED)
def her(G, cam, at, yaw, owner=KPR, **k): P = KP.keeper(**k); G.add(KP.trace_keeper, cam, P, *KP.BOX, at, yaw, KP.SIZE, KEEP, owner); return P, KP.caps_of(P, at, yaw, owner), KP.mouth_of(P, at, yaw)
def inv(p, at, yaw): return into(np.r_[np.asarray(p, float), np.zeros(9)], at, yaw, KP.SIZE)[:3]         # a point of the world in her own axes
def way(v, yaw): return into(np.r_[np.zeros(3), np.asarray(v, float), np.zeros(6)], (0, 0, 0), yaw)[3:6]
def fingers(P, o, at, yaw, owner):
    """one of her hands as capsules, for its shadow"""
    Q = P[o:o + HN.N]; w = lambda f, k: out(HN.where(Q, f, k), at, yaw, KP.SIZE); s = KP.SIZE; r = [[*w(f, 0), *w(f, 1), .0125 * s, .011 * s, owner] for f in range(5)] + [[*w(f, 1), *w(f, 3), .011 * s, .009 * s, owner] for f in range(5)]; h = out(Q[:3], at, yaw, s)
    return r + [[*h, *w(f, 0), .020 * s, .016 * s, owner] for f in range(4)]

# ------------------------------------------------------------------ K1: hello to an empty hook
MOUTH = np.array([1.10, -.45])                                                                           # where her light comes from. The hook is a little more than half way from it to the wall: the shadow is 2.4 times the hook
def shadow_of(p, m): f = m[1] / (m[1] - p[1]); return m + (np.asarray(p) - m) * f
def to_pool(cam, m, c, r, caps, far=1., n=13):
    """the rays from her mouth to the round pool on the wall about c: they spread to its edges and end on its far side. One that meets the hook ends there, and none is drawn over the hook's shadow"""
    o = m[0] + m[1] * .015; e = cam.eye; wall = lambda x: e + (x - e) * e[1] / (e[1] - x[1]); q = wall(o); v = c - q; D = math.hypot(v[0], v[2]); w = math.atan2(v[2], v[0]); half = math.asin(min(r / D, .99)) * .96; L = []; B = np.array(caps, float); up = m[2] * .021 * (1 if m[2] @ (-math.sin(w), 0, math.cos(w)) > 0 else -1)
    for k in range(n):
        u = 2 * k / (n - 1) - 1; g = half * u; s = D * math.cos(g) + math.sqrt(max(r * r - (D * math.sin(g)) ** 2, 0.)); f = o + up * u; p = np.array([q[0] + s * math.cos(w + g), -.004, q[2] + s * math.sin(w + g)]); a = None; S = np.linspace(0, far, 141)
        for i, x in enumerate(S):
            y = f + (p - f) * x; stop = x > 0 and shaded(*f, *y, B, .001); hid = stop or i == len(S) - 1 or shaded(*o, *wall(y), B, .0125)
            if hid and a is not None: L.append((f + (p - f) * a, y, 4. - 3. * a / far, 4. - 3. * x / far)); a = None
            elif not hid and a is None: a = x
            if stop: break
    return L
# Her near arm when she wipes. From where its shoulder hangs it is too short for the hook: stretched out, it went straight through her head. So the shoulder comes forward with it, the elbow hangs below her chin, and the forearm stands up in front of her face
PUSH1, LONG1, POLE1 = np.array([0., .165, .020]), 1.10, np.array([-.55, 0., -.83])                         # how far the shoulder comes (right, forward, up); the arm, a little longer; which way the elbow points in the room
AT1, WR1, FOL1 = np.array([.80, -.26, 1.60]), np.array([.842, -.370, 1.455]), .45                         # when the cloth is at AT1, her wrist is at WR1. It follows the cloth only so far; the fingers do the rest
ROUND1 = np.array([-.15, -.06, -.06]); HOLD1, WIPE1 = HN.blend(HN.RELAXED, HN.bar(.022), .55), HN.blend(HN.RELAXED, HN.FLAT, .45)      # on the way there and back the hand goes round her face
def arm1(tip, low, reach, at, yaw):
    """that arm, for keeper(): tip: where the cloth is on the hook; low: where the hand rests"""
    wr = WR1 + (tip - AT1) * FOL1; w = low * (1 - reach) + wr * reach + ROUND1 * math.sin(math.pi * reach); f = unit(tip - (0, .030, 0) - wr)
    return dict(handl=dict(at=inv(w, at, yaw), f=way(mix(np.array([-.5, -.1, .6]), f, reach), yaw), n=way(mix(np.array([.3, .9, 0]), np.array([-.25, .93, -.20]), reach), yaw), shape=HN.blend(HOLD1, WIPE1, reach), forelen=.10 + .07 * min(4 * reach, 1.)), polel=mix(np.array([-.8, -.35, -.6]), way(POLE1, yaw), sm(0., .8, reach)), pushl=PUSH1 * reach, longl=1 + (LONG1 - 1) * reach)
def end1(P, at, yaw, tip, reach, take, first=False):
    """the end of her scarf as it hangs, and as her hand takes it. When she reaches (not `first`) it comes out at her throat, lies in the bend of the arm on the side of her face, goes up behind the hand to the hook, and its end hangs from there"""
    g_ = lambda i, d=(0, 0, 0): out(P[i:i + 3] + np.array(d), at, yaw, KP.SIZE); fin = lambda f, k: out(HN.where(P[KP.HNL:KP.HNL + HN.N], f, k), at, yaw, KP.SIZE); X = out((1, 0, 0), yaw=yaw); F = out((0, 1, 0), yaw=yaw)
    top = g_(KP.CHE) + F * .205 + (0, 0, -.02) - X * .07; hang = [top, top + F * .03 - (0, 0, .13), top + F * .012 - (0, 0, .30)]; hold = fin(1, 1); near = sm(.55, 1., reach) * (1. if first else 0.); g = hold * (1 - .65 * near) + tip * .65 * near + np.array([0, -.022, 0])
    A = [top, mix(hang[1], (top + g) / 2 - (0, .02, .055), take), mix(hang[1] * .3 + hang[2] * .7, g, take), mix(hang[2], g + np.array([-.012, -.012, -.12]), take)], unit(X * .7 + np.array([.5, 0, .1])), (.046, .048, .05, .055); k = 0. if first else sm(0., .45, reach) * take
    if k <= 0: return krib.ribbon(*A)
    E, W = g_(KP.ELL), g_(KP.WRL); a = unit(W - E); nk = g_(KP.HED) * .62 + (g_(KP.CHE) + F * .035 * KP.SIZE) * .38; nk[2] = g_(KP.HED)[2] - .2 * KP.SIZE; bend = sm(.55, .92, reach); r0 = mix(top, nk + F * .112 - X * .02 + (0, 0, .030), bend)
    def off(u, o): c = mix(E, W, u); d = r0 - c; return c + unit(d - a * (d @ a)) * o
    tips = np.mean([fin(f, 3) for f in (0, 1, 2)], 0); r3 = tips + (0, .012, 0); r1 = mix(mix(r0, r3, .33) + (-.01, .01, -.03), off(.55, .034), bend); r2 = mix(mix(r0, r3, .66) + (0, .02, -.01), mix(off(1., .024), tips, .35), bend)
    B = [r0, r1, r2, r3, r3 + np.array([-.018, -.014, -.145])], np.stack([A[1], *[unit(np.array(q)) for q in ((.90, .25, .30), (.90, .25, .30), (.95, .1, .2), (.95, .1, 0.))]]), (.034, .022, .022, .012, .056); n = krib.NP_; u = np.linspace(0, 1, n)
    def line(p, w, h): w = np.broadcast_to(w, (n, 3)) if np.ndim(w) == 1 else np.stack([np.interp(u, np.linspace(0, 1, len(w)), w[:, j]) for j in range(3)], 1); return krib.smooth(p)[0], w, np.interp(u, np.linspace(0, 1, len(h)), h)
    return krib.ribbon(*[mix(p, q, k) for p, q in zip(line(*A), line(*B))])
def K1(t, W, H):
    t = two(t); cam = wide(); a, wi, sw = cue('hello_hook'), cue('wipes'), cue('swings'); yaw = math.radians(112)
    def full():
        G = Layers(W, H).add(trace_rack, cam, np.array([BOW[0], BOW[2], 1., TOP]), (-4, -1.3, -.2), (4, .02, 3.6), owner=0)
        for k in range(NLAMP): put_lamp(G, cam, at_hook(k), 1.0 + .13 * ((k * 7) % 5))
        return G
    G = once(('K1', W, H), full).copy(); say = says(t - a); nod = chin(t - a); wait = sm(a + 2.05, a + 2.45, t) * (1 - sm(wi - .30, wi - .05, t)); reach = sm(wi - .42, wi, t) * (1 - sm(sw - .02, sw + .45, t)); wake = sm(.0, .42, t); lean = sm(wi - .40, wi + .05, t) * (1 - .55 * sm(sw + .05, sw + .7, t)); work = sm(wi - .12, wi + .10, t)
    swing = math.radians(25.) * math.cos(2 * math.pi * (t - sw) / 1.6) * math.exp(-(t - sw) * .15) if t >= sw else math.radians(25.) * sm(wi + .72, sw, t) + math.radians(3.) * math.sin((t - wi) * 13) * sm(wi, wi + .1, t) * (1 - sm(sw - .4, sw - .2, t)); put_hook(G, cam, swing)
    m0 = KP.mouth_of(KP.keeper(look=(0, 2, 0), lean=8), (0, 0, 0), yaw)[0]; at = np.array([MOUTH[0] + .05 - m0[0] - .07 * lean, MOUTH[1] - m0[1], 0.])
    # the hand that wipes: her left, on our side of her. Twice down round the curl, then it draws the hook toward her and lets go
    c, q = math.cos(swing), math.sin(swing); D = HR + SHANK + .022; hk = lambda u, w: PIV + np.array([u * c - (w - D) * q, 0., u * q + (w - D) * c]); s = keys(t, (wi, 0.), (wi + .32, 1.), (wi + .52, .25), (wi + .85, 1.), (sw, 1.)); an = math.radians(-60 + 190 * s); tip = hk(-HR * math.sin(an), HR * math.cos(an)) if t < sw else PIV + np.array([.06, 0, -D - .02])
    # P0, R0: that arm and the cloth as they were drawn first. They are not seen any more; but the shadow they threw on the wall was right, and stays
    side = np.array([.075, -.065, -.02]); wr = tip + side; low = np.array([at[0] - .10, -.62, 1.06]); w = low * (1 - reach) + wr * reach + np.array([0, -.10, 0]) * math.sin(math.pi * reach) * .5
    hl = dict(at=inv(w, at, yaw), f=way(mix(np.array([-.5, -.1, .6]), np.array([-.85, .42, .25]), reach), yaw), n=way(mix(np.array([.3, .9, 0]), np.array([-.10, .95, -.20]), reach), yaw), shape=HOLD1)
    body = dict(look=(12 - 6 * lean, 3 - 15 * (1 - wake) + 7 * nod - 3 * lean - 3 * wait, 13 * wait + 5 * lean), hd=(0, .014 * lean, .010 * nod), open=max(say, .55 * work), lean=8 + 9 * lean, handr=on_counter(1.14, -.86, yaw, at, True), end=0.); P0 = KP.keeper(handl=hl, polel=(-.8, -.35, -.6), **body); take = sm(wi - .72, wi - .42, t) * (1 - sm(sw + .22, sw + .62, t)); R0 = end1(P0, at, yaw, tip, reach, take, True)                              # the arm of the first version. The light passes her by, so it is never seen; but the shadow of its hand and of the cloth on the wall is good, and stays
    P, caps, m = her(G, cam, at, yaw, **arm1(tip, low, reach, at, yaw), **body); R = end1(P, at, yaw, tip, reach, take); krib.put_ribbon(G, cam, R, RIB, KPR)
    lamps = [lantern(at_hook(k), .80, E_, 0., .225) for k in range(NLAMP)] + [lantern((-.1, -1.0, 2.1), .95, 0, -1., 2.2, only=-5, wrap=.0), far_light((.75, -1.7, 1.50), .34, 1.5, only=0), far_light((.10, -.35, 1.45), .85, .95, only=KPR, wrap=0.)] + [lantern((.75, -2.6, 1.9), 1.35, 0, -1., 2.2, only=KPR, wrap=.1)]; rays = (); v = max(say, .62 * work); hc = hook_caps(swing); sc = hc + (fingers(P0, KP.HNL, at, yaw, KPR + 1) + krib.caps(R0[: krib.NP_ * 8 + 6], KPR + 1) if reach > .3 else [])
    if v > .01:
        c_ = shadow_of(PIV * .42 + BOW * .58, m[0]); lamps += [pool(m[0], .50 * v, c_, .42, holder=KPR), lantern(m[0] + m[1] * .055 - m[2] * .075, .9 * v, E_, -1., .12, KPR, only=KPR, wrap=.1), lantern(BOW + (.16, -.30, .0), 1.5 * v, E_, -2., .5, only=-5, wrap=-.1), lantern(m[0] + m[1] * .02, 1.35 * v * reach, E_, -1., .44, KPR, only=KPR, wrap=.05)]
        if say > .01: rays = to_pool(cam, m, c_, .375, sc, say)
    return finish(G, cam, lamps, caps + sc, .135, 1.3, tongue(float(v > 0)), shoulder=False, rays=rays, ramps=HOOK_)
K1.on = 2
def far_light(q, power, reach=1.1, **k): return lantern(q, power, E_, -1., reach, **k)                   # what the lamps of the rack still do a long way off

# ------------------------------------------------------------------ the great window
import kwin as KW
from kwin import *
jitdir(ME / 'kbody.py', ME / 'krib.py', ME / 'kwin.py', SHIFT / 'host/pastor.py', __file__)
WR = {**wramps(KEEP, RIB), 80: LEGR}
def her2(G, cam, at, yaw, owner=KPR, legs=True, feet=None, low=KP.BOX[0][2], **k):
    """her, for a page that ink() will light"""
    P = KP.keeper(**k); G.add(KP.trace_keeper, cam, P, (*KP.BOX[0][:2], low), KP.BOX[1], at, yaw, KP.SIZE, KEEP, owner)      # low: where the box she is drawn in ends: lower, when she stoops
    if legs: put_legs(G, cam, at, yaw, *([feet] if feet else []))
    return P, KP.caps_of(P, at, yaw, owner), KP.mouth_of(P, at, yaw)

# ------------------------------------------------------------------ K3: all the stars turn, but for one; and that one has a body
import kship
from kship import hull, darts, searching, E as NV
HEAD1 = 146.; STAND_AT = np.array([0., -.43, 0.]); F3, R3 = np.array([math.cos(math.radians(HEAD1)), math.sin(math.radians(HEAD1)), 0]), np.array([math.sin(math.radians(HEAD1)), -math.cos(math.radians(HEAD1)), 0])   # where the camera looks; its right
def cam3(t):
    """W1's camera, near enough to know her by her head: a slow push, toward her"""
    u = sm(-3., 13., t); D = 3.62 - .44 * u; e = STAND_AT - F3 * D + R3 * (.268 * D) + (0, 0, 1.235); return Cam(e, e + F3 + (0, 0, .012), 33)
AX3 = np.array([(AXIS[0] - .5) * 16 / 9, .5 - AXIS[1]])                                                   # in heights from the middle, y up
GOES3 = ((90, .098, 4.30), (90, .172, 4.60), (90, .150, 5.40), (-90, .165, 4.65), (-90, .122, 5.35), (0, .150, 4.75), (0, .186, 5.45), (180, .158, 4.50), (180, .197, 5.60))   # stars that go behind it: where on it (degrees: the tower, the fang, a wing), how far from the light, when they are in the middle of it
def stars3():
    def f():
        g = np.random.default_rng(5); R = []; xy = lambda r, a: np.array([r * math.cos(a), r * math.sin(a)])
        while len(R) < 64:
            r, a = .10 + 1.10 * g.random() ** .75, g.uniform(0, 2 * math.pi)
            if all(abs(r - q[0]) > .010 and np.hypot(*(xy(r, a) - xy(*q[:2]))) > .075 for q in R): R.append((r, a, g.random()))
        G3 = [(r, math.radians(a + TURN * c), .86) for a, r, c in GOES3]; R = [q for q in R if q[0] > .30 or all(abs(q[0] - v[0]) > .010 for v in G3)] + G3
        for _ in range(400):                                                                             # a few more near the middle, so that those six make no figure
            q = (g.uniform(.085, .36), g.uniform(0, 2 * math.pi), g.random() * .8)
            if len(R) < 84 and all(np.hypot(*(xy(*q[:2]) - xy(*v[:2]))) > .055 for v in R): R.append(q)
        return np.array(R)
    return once('stars3', f)
def ship3(t):
    """how many pixels a metre of it is (page 1920): it comes on, and does not stop"""
    return .80 / (1 + (LEN['K3'] - t) / 2.7)
def warm3(img, cam, m, v, w, h, k, rad=.20, rays=7, off=.055, full=.62):
    """her light where it lies on the glass: a round pool, its middle where the glass gives her lamp back. rad: metres; off: so far before that place its middle lies; full: how much of it is light"""
    if v < .02: return
    o = m[0]; q = np.array([o[0], -o[1], o[2]]); e = cam.eye + (q - cam.eye) * (-cam.eye[1] / (q[1] - cam.eye[1])); g = e - np.array([off, 0., .010]); F = cam.mm / 36; A = np.zeros((h, w), np.float32); K = np.full((h, w), 14, np.int8)
    P = [project(cam, g + np.array([a * rad, 0, b * rad]), w, h)[:2] for a in (-1, 1) for b in (-1, 1)]; i0, j0 = np.maximum(np.floor(np.min(P, 0)).astype(int) - 2, 0); i1, j1 = np.minimum(np.ceil(np.max(P, 0)).astype(int) + 3, (w, h))
    if i1 <= i0 or j1 <= j0: return
    j, i = np.mgrid[j0:j1, i0:i1]; sx, sy = (i + .5 - w / 2) / w, (h / 2 - j - .5) / w; d = [cam.f[n] * F + cam.r[n] * sx + cam.u[n] * sy for n in range(3)]; T = -cam.eye[1] / d[1]; X, Z = cam.eye[0] + d[0] * T, cam.eye[2] + d[2] * T
    s = np.hypot(X - g[0], Z - g[2]) / rad; A[j0:j1, i0:i1] = v * (full * np.clip(1 - s * s, 0, 1) ** 1.2 + .7 * np.exp(-(np.hypot((X - e[0]) * .8, (Z - e[2]) * 1.5) / .040) ** 2)); core = np.maximum(np.abs(X - e[0]) * .62, np.abs(Z - e[2])) < .022; K[j0:j1, i0:i1][core] = 15; A[j0:j1, i0:i1][core] = v
    KW._glass(img, A, K, np.zeros((h, w), np.float32), 6.5 * k, .0, LIN); u = np.linspace(-1, 1, rays) if rays else (); X0, Y0 = project(cam, o + m[1] * .01, 1920, 1080)[:2]; a = math.radians(24)
    for q in u:
        z = project(cam, g + np.array([.72 * rad * abs(q) * 0 - .60 * rad * math.sqrt(1 - .8 * q * q), 0., .88 * rad * q]), 1920, 1080); Y1 = Y0 + m[2][2] * 0 - q * 9; n_ = np.array([-(z[1] - Y1), z[0] - X0]); n_ /= np.hypot(*n_) + 1e-9
        NV.poly(img, [(X0 - n_[0] * 1.5, Y1 - n_[1] * 1.5), (z[0] - n_[0] * .5, z[1] - n_[1] * .5), (z[0] + n_[0] * .5, z[1] + n_[1] * .5), (X0 + n_[0] * 1.5, Y1 + n_[1] * 1.5)], 14, v)
def end3(P, at, yaw, held=False):
    """the end of her scarf, flat to somebody who stands at her right; held: it goes through her right hand. A ribbon for krib"""
    g_ = lambda i, d=(0, 0, 0): out(P[i:i + 3] + np.array(d), at, yaw, KP.SIZE); X_, F_ = out((1, 0, 0), yaw=yaw), out((0, 1, 0), yaw=yaw); top = g_(KP.CHE) + F_ * .165 + X_ * .060 + (0, 0, .025)
    if not held: return krib.ribbon([top, top + F_ * .055 + X_ * .01 - (0, 0, .10), top + F_ * .060 + X_ * .01 - (0, 0, .24), top + F_ * .045 + X_ * .01 - (0, 0, .38)], unit(F_ * .86 - X_ * .42), (.048, .046, .050, .058))
    hold = out(np.mean([HN.where(P[KP.HNR:KP.HNR + HN.N], f, k) for f in (1, 2) for k in (0, 2)], 0), at, yaw, KP.SIZE)
    return krib.ribbon([top, (top + hold) / 2 + F_ * .030 + X_ * .02, hold + F_ * .010, hold + F_ * .022 + X_ * .012 - (0, 0, .12), hold + F_ * .012 + X_ * .016 - (0, 0, .27)], unit(F_ * .86 - X_ * .42), (.050, .046, .036, .048, .060))
def K3(t, W, H):
    w, h = 2 * W, 2 * H; cam = cam3(t); t2 = two(t); one, gr, ms, ro = cue('one_stands'), cue('grows'), cue('mass_seen'), cue('rays_out'); k = h / 1080; turn = math.radians(TURN) * t; px, py = AXIS[0] * 1920, AXIS[1] * 1080
    # the sky: the planet and every star go round AX3 with the clock; what stands there does not
    c0 = math.radians(-60.) - turn; pc = AX3 + 2.752 * np.array([math.cos(c0), math.sin(c0)]); da = math.radians(112.) - turn; dp = pc + 2.25 * np.array([math.cos(da), math.sin(da)]); big = sm(gr, LEN['K3'] + .5, t) ** 1.25; mass = sm(ms - .3, ms + 1.2, t)
    I, F, M = KW._sky(w, h, *AX3, *pc, 2.25, *dp, .42, .85, .0062, .42 + .42 * mass, 1.75 * big, .20); n = SKYN[M]; img = burin.engrave(M.astype(np.int64), np.clip(I / (n - 1), 0, 1).astype(np.float32), F, np.full((h, w), -1, np.int8), SKYR, SKYN, np.ones(8, np.int64), 6.5 * k, .08, LIN)
    S = [(r * h, a - turn, min(turn, math.radians(17)), (1.5 + 1.9 * b ** 2) * k, (.75 + .5 * b) * k, 10, 8 if b > .35 else 3, float(np.clip((r - .055 * mass) / .02, 0, 1))) for r, a, b in stars3()]; KW._trails(img, M != 1, np.array(S), w / 2 + AX3[0] * h, h / 2 - AX3[1] * h, LIN)
    # what stands before them: nothing is seen of it but that there are no stars in it. First the tower and the fang come out of the light, then the wings
    s = ship3(t); up, wide = sm(ms, ms + .62, t), sm(ms + .42, ms + 1.10, t); r = mix(2.8, 5.4, sm(one, one + .5, t)); r = max(mix(r, 31 * s * 1.12, sm(gr, gr + 1.3, t)), r)
    if up > 0: hull(img, px, py, s, up, wide)
    ray = sm(ro, ro + .40, t)
    if ray > 0: NV.glare(img, px, py, r, r + (196 - r) * ray, r + (196 - r) * ray, r + (164 - r) * ray, n=2)      # the wings are wider than the light
    else: NV.disc(img, px, py, r, 10)
    # her: she comes the last step up to the glass; her head goes round with the sky a little, and stops with the one that does not
    come = sm(-.2, .85, t); at = STAND_AT + np.array([-.30, -.12, 0]) * (1 - come) + (0, 0, .012 * abs(math.sin(sm(-.2, .85, t2) * math.pi * 1.5))); yaw = math.radians(-62); follow = sm(.5, one, t2); see = sm(one, one + .30, t2); up_ = sm(gr, gr + 1.4, t2); back = sm(ro, ro + .5, t2)
    G = Layers(W, H); P, caps, m = her2(G, cam, at, yaw, look=(-4 - 12 * follow + 10 * see, 3 + 5 * see + 5 * up_, 11 * follow - 13 * see), lean=12 - 7 * back, hd=(0, .012 - .016 * back, .006 * up_ - .012), open=1., end=0., handr=dict(at=(.115, .265, 1.125 + .05 * back), f=(-.80, .48, .35), n=(-.25, -.80, .55), shape=HN.blend(HN.RELAXED, HN.bar(.022), .8)), handl=dict(at=(-.15, .20, 1.02 + .05 * back), f=(.85, .25, .1), n=(.2, -.9, -.3), shape=HN.RELAXED), feet=((.115, .02, 0.), (-.115, -.03, 0.)))
    R_ = end3(P, at, yaw, True); krib.put_ribbon(G, cam, R_, RIB, KPR)
    wl = at + (R3 * .80 + F3 * .55 + np.array([0, 0, .30])) * 40; lit = .10 + .16 * sm(one, one + .5, t) + .56 * big; v = 1 - .35 * big
    lamps = [far_white(wl, lit, KPR, .02), [*(at + (-F3 * .95 + R3 * .55 + np.array([0, 0, .75])) * 30), .82, 1e4, 0, -2., -9, 0, 0., 0., 0., 0., 0., 1., .05, KPR, .045, 1., .1], lantern(m[0] + m[1] * .055 - m[2] * .075, .9 * v, E_, -1., .12, KPR, only=KPR, wrap=.1), lantern(m[0] + m[1] * .20 - m[2] * .16, 1.10 * v, E_, -1., .42, KPR, only=KPR, wrap=.0)]
    warm3(img, cam, m, v * sm(-.1, .5, t), w, h, k)
    MR, TR, FR, Z = KW.room(w, h, cam.row(), np.array(WIN), wl, np.array(caps), .22 * big, 1., .05); q = cut(MR, TR, FR, ROOMR, ROOMN, H); kk = MR >= 0; img[kk] = q[kk]
    def over(L): q = (G.M[::2, ::2] == RIB) | (G.M[::2, ::2] == RIB + 1); L[..., 0][q] = L[..., 0][q] * 1.5 + .20; L *= (1 - .80 * np.clip((np.arange(H) / H - .55) / .38, 0, 1) ** 1.2)[:, None, None]                                                       # the light dies along her: head, scarf and hands are what one sees
    R = {**WR, KEEP + KP.HOOD: ([0, 1, 2, 3], [0, 1, 2, 14], [0, 1, 8, 9, 10]), KEEP + KP.BELT: WR[KEEP + KP.SMOCK]}
    I2 = ink(G, cam, lamps, caps, .16, 1.6, R, {KEEP + KP.MLIT: 1., KEEP + KP.MCORE: 1.}, over=over); img, Z = lay(img, Z, I2, G); return burin.down(img, 2)

# ------------------------------------------------------------------ K4: the white sun in her blank face
def K4(t, W, H):
    w, h = 2 * W, 2 * H; t2 = two(t); on, sh = cue('sun_on_her'), cue('shutter_down'); k = h / 1080; rise = sm(on - .60, on + 1.9, t); lit = sm(on - .30, on + .55, t); fear = sm(sh - .7, sh + .9, t2)
    # she faces +y; we are outside, looking back in at her, so the right of the picture is -x. Four slats: they shut from the top one down, and the last leaves a line of light. (open=min: when the first one moves, the lit glass draws back behind them)
    at = np.array([0., 0., 0.]); yaw = 0.; slats = tuple(1 - sm(sh + .30 * i, sh + .30 * i + .16, t2) * (1. if i < 3 else .74) for i in range(4)); glow = sum(slats) / 4
    P = KP.keeper(look=(-8 + 4 * lit + 7 * fear, 1 + 5 * lit - 9 * fear, 6 - 4 * lit + 6 * fear), lean=8 - 5 * fear, hd=(0, -.014 * fear, -.008 * fear), open=min(slats), slats=slats, end=1., handr=dict(at=(.22, .20, .95), f=(0, 1, -.2), n=(-.2, .1, -1), shape=HN.RELAXED), breath=.5 + .5 * math.sin(t2 * 2.2))
    hd0 = out(KP.keeper(lean=8)[KP.HED:KP.HED + 3], at, yaw, KP.SIZE); c = hd0 + np.array([.012, 0, -.018]); wide_ = .515; dist = 1.6; cam = Cam(c + (0, dist, .0), c, 36 * dist / wide_)
    G = Layers(W, H); G.add(KP.trace_keeper, cam, P, *KP.BOX, at, yaw, KP.SIZE, KEEP, KPR); m = KP.mouth_of(P, at, yaw)
    # where the sun stands in the plate, and from where its light comes: they climb together. It passes to the right of her mouth
    x, y = mix(.703, .618, sm(.80, 1., rise)), mix(.93, .290, rise); el = math.radians(mix(-72, -14, rise)); az = math.radians(mix(56, 69, rise)); sd = np.array([-math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), math.sin(el)])
    lamps = [lantern(m[0] + m[1] * .07 - m[2] * .050, 1.80 * glow * (1 - .68 * lit), E_, -1., .105, KPR, wrap=.25), far_white(c + sd * 30, 1.22 * lit, KPR, .0), [*(c + np.array([14., 5., 10.])), .36, 1e4, 0, -2., -9, 0, 0., 0., 0., 0., 0., 1., .05, KPR, .045, 1., .05]]
    R = {**WR, KEEP + KP.PLATE: ([0, 1, 1, 2, 8], [0, 1, 2, 2, 14], [0, 1, 8, 9, 9]), KEEP + KP.HOOD: (WR[KEEP + KP.HOOD][0], [0, 1, 2, 14], [0, 1, 8, 9, 10])}; img = np.zeros((h, w, 3), np.float32); img[:] = LIN[0]; Z = np.full((h, w), 1e9, np.float32)
    I2 = ink(G, cam, lamps, [], .16, .5, R, {KEEP + KP.MLIT: 1., KEEP + KP.MCORE: 1.}, blur=1.2); img, Z = lay(img, Z, I2, G)
    # what is mirrored: small and sharp, and only on the plate. The great lamp in its ring, with its cross of hair lines; and then the ship that carries it goes by, and does not end
    ok = (G.M == KEEP + KP.PLATE) | (G.M == KEEP + KP.EDGE); im = img.copy(); NV.glare(im, x * 1920, y * 1080, 25., 150., 112., 96., n=2); img[ok] = im[ok]; fl = cue('flank')
    if t > fl:
        i = np.nonzero(ok.any(0))[0]; R_ = (i[-1] - i[0]) / 2; kship._flank(img, ok, (i[0] + i[-1]) / 2, h * .40, R_, (t - fl) * 1500 * k - R_ * 1.34, h * .735, 60 * k, .155, 150 * k, k, LIN)
    return burin.down(img, 2)

# ------------------------------------------------------------------ K5: her empty hook hangs exactly in the empty place
E5 = np.array([0., -1.62, 1.50]); CAM5 = Cam(E5, E5 + (0, 1, 0), 45); PSI = math.radians(41); STEP, RISE, WIDER = .40, .385, .27; Q5 = .150 / (math.cos(PSI) * 1.25)
ROW5, DEP5, UP5 = np.array([math.cos(PSI), math.sin(PSI), 0]), np.array([-math.sin(PSI), math.cos(PSI), 0]), np.array([0, 0, 1.])
def at5(x, y, d): k = d * 36 / CAM5.mm; return E5 + CAM5.f * d + CAM5.r * (x - .5) * k + CAM5.u * (.5 - y) * k * 9 / 16   # the point at depth d that is seen at (x, y)
HOOK5 = at5(*MEET, STEP / Q5)                                                                            # where the mirrored hook hangs when it is in the empty place (its middle)
def node(i, j, s=0.): return HOOK5 + ROW5 * STEP * (i + WIDER * np.sign(i) + s) + UP5 * RISE * j         # places of the rack in the glass; the rows outside are the same lattice, FAR5 times as big and as far. In the middle of it is the wide place
FAR5 = 40.; WIN5 = (3.79, .40, 4.50, 1.50, .46); ON5 = .13                                                                                  # a lamp hangs before the white face of its box, which is a little to the right of the box's middle
HALF5 = np.array([.300, .170, .245])                                                                     # half a box, in steps of the row
OPEN5 = 1.55                                                                                             # the four clamps with no box stand this much wider than a box: her hook is taller than one, and it has to hang between them
def clamps5(c, A, v, ph, wide=1., out_=.014, band=.034, arm=.085, deep=.062, grade=1.):
    """the four corner clamps of one box, each an L of two bars, as rows for kwin._bars. c: the box's middle, A: its three axes. All sizes in steps of the row"""
    h0, h1, h2 = HALF5[0] * wide, HALF5[1], HALF5[2] * wide; x, z = h0 + out_, h2 + out_; y = -(h1 + out_) + deep / 2; R = []
    for sx in (-1, 1):
        for sz in (-1, 1):
            for a, g, p, q in ((sx * (x - band / 2), sz * (z - arm / 2), band / 2, arm / 2), (sx * (x - (band + arm) / 2), sz * (z - band / 2), (arm - band) / 2, band / 2)):
                R.append([*(c + (A[0] * a + A[1] * y + A[2] * g) * STEP * FAR5), *A[0], *A[1], *A[2], v, *(np.array([p, deep / 2, q]) * STEP * FAR5), a / h0, g / h2, p / h0, q / h2, 9 * wide, ph, grade])
    return R
def rows5(W, H, white=1.):
    w, h = 2 * W, 2 * H; g = np.random.default_rng(21); B = []
    for j in (-1, 0, 1):
        for i in range(-6, 15):
            a, b, c = g.normal(0, 1, 3).clip(-1.6, 1.6) * np.radians((3.2, 4.0, 3.4)); off = g.normal(0, 1, 3).clip(-1.5, 1.5) * STEP * np.array([.020, .03, .030])
            if i == 0 and j == 0: continue
            R = np.array([ROW5, DEP5, UP5]); X = R[0] * math.cos(b) + R[1] * math.sin(b); Y = np.cross(R[2], X); X, U = X * math.cos(a) + R[2] * math.sin(a), R[2] * math.cos(a) - X * math.sin(a); Y, U = Y * math.cos(c) + U * math.sin(c), U * math.cos(c) - Y * math.sin(c); B.append([*(E5 + (node(i, j) + off - E5) * FAR5), *X, *Y, *U, white * (1.02 - .032 * (i + 3)) * (1. + .05 * g.normal())])
    M = np.full((h, w), -1, np.int16); T = np.zeros((h, w), np.float32); F = np.zeros((h, w), np.float32); Z = np.full((h, w), 1e9, np.float32); l = unit((.62, -.62, .42)); KW._boxes(w, h, CAM5.row(), np.array(B), HALF5 * STEP * FAR5, *l, M, T, F, Z)
    # every box sits in four clamps (small, white on white); and in the empty place are four clamps and no box, about the point where her hook comes to rest
    B = np.array(B); K = [r for k, b in enumerate(B) for r in clamps5(b[:3], b[3:12].reshape(3, 3), b[12], k * .37)]; u = unit(HOOK5 - E5); s5 = STEP * FAR5; row = E5 + (node(0, 0) - E5) * FAR5 - DEP5 * HALF5[1] * s5; mid = E5 + u * (((row - E5) @ DEP5) / (u @ DEP5)) + ROW5 * .036 * s5; side = 2 * OPEN5 * HALF5[[0, 2]].mean()
    K += clamps5(mid + DEP5 * HALF5[1] * s5, np.array([ROW5, DEP5, UP5]), .97 * white, .2, OPEN5, 0., .075 * side, .21 * side, .085, .30); KW._bars(w, h, CAM5.row(), np.array(K), *l, M, T, F, Z); return M, T, F, Z
def page5(p, W, H): v = np.asarray(p, float) - E5; f = 2 * W * CAM5.mm / 36 / (v @ CAM5.f); return W + f * (v @ CAM5.r), H - f * (v @ CAM5.u), f      # samples; and samples to a metre there
def mirrored(W, H, s, bright, gone):
    """what the inside of the glass gives back: of the lamps only their light, of their iron only the dark; the hook whole -> strength, register, dark"""
    G = Layers(W, H); cam = CAM5; w, h = 2 * W, 2 * H; k = h / 1080; A = np.zeros((h, w), np.float32); K = np.full((h, w), 14, np.int8); D = np.zeros((h, w), np.float32); L = [(1, 0, 1.), (2, 0, .85), (3, 0, .62), (1, 1, .85), (2, 1, .66), (3, 1, .45), (1, -1, .80), (2, -1, .60)]
    for n, (i, j, v) in enumerate(L): put_lamp(G, cam, node(i + ON5, j, s) - UP5 * .07, 1.0 + .13 * ((i * 3 + j * 5) % 5), owner=60 + n)
    y, x = np.mgrid[:h, :w].astype(np.float32); own = np.repeat(np.repeat(G.O, 2, 0), 2, 1)
    for n, (i, j, v) in enumerate(L):
        cx, cy, f = page5(node(i + ON5, j, s) - UP5 * .07, W, H); r = .20 * f; X0, X1, Y0, Y1 = max(int(cx - r), 0), min(int(cx + r), w), max(int(cy - r), 0), min(int(cy + r), h)
        if X1 <= X0 or Y1 <= Y0: continue
        q = (slice(Y0, Y1), slice(X0, X1)); d = np.hypot((x[q] - cx) / .85, y[q] - cy) / f; m = G.M[q]; mine = own[q] == 60 + n; A[q] = np.maximum(A[q], v * .55 * np.clip(1 - (d - .05) / .115, 0, 1) ** 1.6 * (m != LI)); g = mine & (m == LG); A[q][g] = .97 * v ** .5; K[q][g & (d < .036)] = 15; D[q][mine & (m == LI)] = .80 * v
    if gone < 1:
        P = np.array([0., 1., 1.12]); mid = .5 * (.026 - (HR + SHANK + .022 + HR + HT)); piv = node(0, 0, s) - UP5 * mid * 1.02; Q = Layers(W, H); Q.add(KW.trace_bare, cam, P, (-.10, -.03, -.26), (.10, .03, .05), piv, 0., 1.02, 1, 9); m = Q.M >= 0; N = np.repeat(np.repeat(Q.N, 2, 0), 2, 1); nl = N @ unit((.60, -.45, .55)).astype(np.float32); cx, cy, f = page5(node(0, 0, s), W, H)
        d = np.hypot(x - cx, y - cy) / f; halo = 0. * d; A = np.maximum(A, halo * ~m); D[m] = 0; A[m] = np.clip(.78 + .3 * bright, 0, 1) * (1 - gone); K[m & (nl > .80 - .38 * bright)] = 15
    cx, cy, f = page5(node(0, 0, s), W, H); d = np.hypot(x - cx, y - cy) / f; halo = (.30 * (1 - gone) + .74 * gone) * bright * np.exp(-(d / (.105 + .012 * gone)) ** 2); A = np.maximum(A, halo * (A < .7)); return A, K, D        # when her hand is on it, its warmth still comes through between her fingers
def K5(t, W, H):
    w, h = 2 * W, 2 * H; k = h / 1080; t2 = two(t); meet, cov = cue('gaps_meet'), cue('covers'); cam = CAM5
    # outside: black, a few stars, the planet's edge low down (they turn); the rows (they are moored to us, and do not)
    ax = np.array([.22, .30]); c0 = math.radians(-91) - math.radians(TURN) * (t - 3.); pc = ax + 2.93 * np.array([math.cos(c0), math.sin(c0)]); da = math.radians(82) - math.radians(TURN) * (t - 3.); dp = pc + 2.25 * np.array([math.cos(da), math.sin(da)]); I, F, M = KW._sky(w, h, *ax, *pc, 2.25, *dp, .30, .72, .0062, .60, 0.); I[M == 3] = 0; n = SKYN[M]; img = burin.engrave(M.astype(np.int64), np.clip(I / (n - 1), 0, 1).astype(np.float32), F, np.full((h, w), -1, np.int8), SKYR, SKYN, np.ones(8, np.int64), 6.5 * k, .08, LIN)
    g = np.random.default_rng(8); S = [(g.uniform(.05, 1.3) * h, g.uniform(0, 6.283) - math.radians(TURN) * t, 0., (1.3 + 1.3 * g.random() ** 3) * k, 0., 10 if g.random() > .4 else 9, 3, 1.) for _ in range(46)]; S = np.array(S); sx, sy = .5 + (ax[0] + S[:, 0] / h * np.cos(S[:, 1])) * 9 / 16, .5 - ax[1] - S[:, 0] / h * np.sin(S[:, 1]); S[:, 7] = np.clip((np.hypot((sx - MEET[0]) * 16 / 9, sy - MEET[1]) - .23) / .05, 0, 1); KW._trails(img, M != 1, S, w / 2 + ax[0] * h, h / 2 - ax[1] * h, LIN)      # (none in the empty place)
    M, T, F, Z, q = once(('rows5', W, H), lambda: (lambda r: (*r, cut(*r[:3], BOXR, BOXN, H)))(rows5(W, H))); kk = M >= 0; img[kk] = q[kk]
    s = -2.27 * (1 - sm(-1.3, meet, t)); reach = sm(cov - .46, cov + .02, t2); gone = sm(cov - .10, cov + .06, t2); KW._glass(img, *mirrored(W, H, s, sm(meet - .35, meet + .10, t), gone), 6.5 * k, .30, LIN)
    # her: dark, at the glass. She goes along it to the left, and we with her; stops; and then the hand
    walk = 1 - sm(meet - .9, meet, t2); lean = sm(cov - .50, cov + .1, t2); see = sm(meet - .05, meet + .25, t2); at = np.array([-.355 + .045 * lean, -.52 + .05 * lean, .010 * abs(math.sin(t2 * 4.2)) * walk]); yaw = math.radians(-34); gl = np.array([at5(*MEET, -E5[1])[0], -.004, at5(*MEET, -E5[1])[2]])
    pal = gl + np.array([.004, 0, -.022]); low = np.array([.10, -.30, .94]); hw = HN.on_wall(inv(pal, at, yaw), way((0, -1, 0), yaw), way((-.10, 0, 1), yaw), right=True); rest = dict(at=inv(low, at, yaw), f=way((.1, .5, .8), yaw), n=way((0, .9, -.2), yaw)); shut = {**HN.FLAT, 'spread': HN.FLAT['spread'] * .80}; hr = dict(at=mix(np.asarray(rest['at']), np.asarray(hw['at']), reach), f=mix(np.asarray(rest['f']), np.asarray(hw['f']), reach), n=mix(np.asarray(rest['n']), np.asarray(hw['n']), reach), shape=HN.blend(HN.RELAXED, shut, sm(.5, 1., reach)), scale=1.42, thick=1.22)
    G = Layers(W, H); P, caps, m = her2(G, cam, at, yaw, legs=False, look=(6 - 14 * see * (1 - lean), 2 - 4 * see, 3 + 7 * see), lean=10 + 5 * lean, handr=hr, handl=dict(at=(-.2, .2, .9), f=(0, .6, -.8), n=(.8, .2, 0), shape=HN.RELAXED), poler=(.6, -.5, -.7), end=1.)
    lamps = [far_white((26, 60, 16), 1.15, KPR, .0), [-14, 1.2, 4, .95, 1e4, 1, -2., -9, 0, 0., 0., 0., 0., 0., 1., .05, KPR, .045, 1., .0], [-12, -20, 14, .24, 1e4, 0, -2., -9, 0, 0., 0., 0., 0., 0., 1., .05, KPR, .045, 1., .1]]; I2 = ink(G, cam, lamps, [], .12, 1.5, WR)
    MR, TR, FR, Zz, q = once(('frame5', W, H), lambda: (lambda r: (*r, cut(*r[:3], ROOMR, ROOMN, H)))(KW.room(w, h, cam.row(), np.array(WIN5), np.array([9., 12., 3.]), np.zeros((0, 8)), .62, .5, .05))); kk = MR >= 0; img[kk] = q[kk]; lay(img, Zz.copy(), I2, G); return burin.down(img, 2)      # the upper left corner of the window, which says that there is glass

# ------------------------------------------------------------------ K6: every lamp out there is turned on her
WIN6 = (2.95, 1.66, 4.75, 1.58, .75); SIDE6 = -2.15; RACK6 = np.array([SIDE6, -1.98, 0.])                # the window begins beside her; the wall with the rack stands at x = SIDE6 and looks along +x
L6 = np.array([5.4, 3.5, .30])                                                                           # the light that throws her shadow: low, so that it goes up the wall
SEARCH6 = ((8, 232., 9., 330), (16, 262., -8., 300), (5, 292., 10., 360))                                   # which of lamps6(), where its beam points and how fast that goes round (degrees, a second), how long it is
def cam6(t):
    a = math.radians(150.); f, r = np.array([math.cos(a), math.sin(a), 0]), np.array([math.sin(a), -math.cos(a), 0]); D = 5.75; e = np.array([.10, -.9, 0]) - f * D + r * (.02 * D) + (0, 0, 1.38); return Cam(e, e + f + (0, 0, -.004), 31)
def lamps6():
    """where the white lamps hang out there: on the page (W, H), how big, when"""
    def f():
        g = np.random.default_rng(3); R = []
        while len(R) < 30:
            x, y = g.uniform(.50, 1.0), g.uniform(.05, .74)
            if all(math.hypot((x - q[0]) * 16 / 9, y - q[1]) > .098 for q in R) and y < .30 + .62 * (x - .30): R.append((x, y, .0030 + .0060 * g.random() ** 1.8, g.random()))
        return R
    return once('lamps6', f)
def K6(t, W, H):
    w, h = 2 * W, 2 * H; k = h / 1080; t2 = two(t); on, st, le = cue('all_turn'), cue('steps_back'), cue('leans'); outs = [cue('lamp%d_out' % n) for n in (1, 2, 3)]; T = t - (on - 2.2); cam = cam6(t); a = math.radians(150.); ff, rr = np.array([math.cos(a), math.sin(a), 0]), np.array([math.sin(a), -math.cos(a), 0])
    lit = .10 * sm(on, on + .10, t) + .90 * sm(on + .10, on + .52, t)
    # outside: the planet's edge, a few stars; and then the lamps
    ax = np.array([.40, .30]); c0 = math.radians(-84) - math.radians(TURN) * T; pc = ax + 2.93 * np.array([math.cos(c0), math.sin(c0)]); da = math.radians(76) - math.radians(TURN) * T; dp = pc + 2.25 * np.array([math.cos(da), math.sin(da)]); I, F, M = KW._sky(w, h, *ax, *pc, 2.25, *dp, .30, .72 * (1 - .75 * lit), .0045 * (1 - lit), .50, 0.); I[M == 3] = 0; LP = [(x * 1920, y * 1080, r * 1920 * 1.08, sm(on + .26 * q, on + .26 * q + .16, t)) for x, y, r, q in lamps6()]
    if t > on: kship._ripples(I, F, M, np.array([(x * 2 * W / 1920, y * 2 * H / 1080, r * 2 * W / 1920, 4.4 * v) for x, y, r, v in LP]), 2.5)
    n = SKYN[M]; img = burin.engrave(M.astype(np.int64), np.clip(I / (n - 1), 0, 1).astype(np.float32), F, np.full((h, w), -1, np.int8), SKYR, SKYN, np.ones(8, np.int64), 6.5 * k, .08, LIN)
    g = np.random.default_rng(12); S = [(g.uniform(.05, 1.4) * h, g.uniform(0, 6.283) - math.radians(TURN) * T, 0., (1.3 + 1.3 * g.random() ** 3) * k, 0., 10 if g.random() > .5 else 9, 3, 1. - .9 * lit) for _ in range(80)]; KW._trails(img, M != 1, np.array(S), w / 2 + ax[0] * h, h / 2 - ax[1] * h, LIN)
    back = sm(st, st + .46, t2); peer = sm(le - .12, le + .38, t2) * (1 - sm(on + .15, on + .45, t2)); hope = sm(le + .12, le + .38, t2) * (1 - sm(on + .22, on + .36, t2)); start = sm(on + .15, on + .37, t2); at = np.array([.10 - .22 * back, -.60 + .19 * peer - .30 * back, .012 * math.sin(back * math.pi)]); yaw = math.radians(-30)
    feet = ((.115, .06 + .05 * peer - .20 * back, 0.), (-.115, -.05 - .10 * peer + .02 * back, 0.)); G = Layers(W, H); wall = lambda x, z, right: HN.on_wall(inv((at[0] + x, -.004, z), at, yaw), way((0, -1, 0), yaw), way((.0, 0, 1), yaw), right=right)
    def hand6(rest, x, z, right):
        """a hand on its way to the glass, and flat on it"""
        w_ = wall(x, z, right); return dict(at=mix(np.asarray(rest['at'], float), np.asarray(w_['at']), peer), f=mix(unit(np.array(rest['f'], float)), np.asarray(w_['f']), peer), n=mix(unit(np.array(rest['n'], float)), np.asarray(w_['n']), peer), shape=HN.blend(HN.RELAXED, HN.FLAT, peer))
    P, caps, m = her2(G, cam, at, yaw, look=(-22 + 2 * peer, 2 - 5 * peer + 8 * start, 4 * peer - 6 * start), lean=12 + 5 * peer - 7 * start - 2 * back, hips=.20, low=.06, hd=(0, .014, -.020), end=0., open=.55 * hope, slats=(.2 * hope, .9 * hope, .9 * hope, .2 * hope), handr=hand6(dict(at=mix(np.array([.18, .24, 1.0]), np.array([.17, .36, 1.22]), .55 * start) - (0, 0, .13), f=(0, .4, 1), n=(0, 1, -.1)), .30, 1.06, True), handl=hand6(dict(at=(-.2, .22, .83), f=(0, .8, -.4), n=(.6, 0, -1)), .02, 1.09, False), feet=feet); krib.put_ribbon(G, cam, end3(P, at, yaw), RIB, KPR); legs = KW.leg_caps(at, yaw, feet)
    # the wall with the rack, at her left
    sy = math.radians(90.)
    def side():
        Q = Layers(W, H); Q.add(trace_rack, cam, np.array([BOW[0], BOW[2], 0., .0]), (-3.6, -.35, -.2), (1.98, .02, 4.4), RACK6, sy, 1., 0, 0)
        for n in range(NLAMP): put_lamp(Q, cam, out(at_hook(n), RACK6, sy), sy + 1.0 + .13 * ((n * 7) % 5))
        Q.add(KW.trace_bare, cam, np.array([0., 1., 1.5]), (-.13, -.04, -.30), (.13, .04, .06), out(PIV + (0, .02, .06), RACK6, sy), sy, 1.35, LHOOK, -5); return Q
    Q = once(('side6', W, H), side); G.lay(Q); hc = [[*out(c[:3], RACK6, sy), *out(c[3:6], RACK6, sy), *c[6:]] for c in hook_caps(0.)]; lc = [[*(out(at_hook(n), RACK6, sy) - (0, 0, .08)), *(out(at_hook(n), RACK6, sy) + (0, 0, .15)), .062, .066, 60] for n in range(NLAMP)]
    lamps = [lantern(out(at_hook(n), RACK6, sy), .80 * (1 - .75 * lit), E_, 0., .225) for n in range(NLAMP)] + [[-3.4, -2.1, 1.7, 1.25 * (1 - .6 * lit), 1e4, 1, -2., -9, 0, 0., 0., 0., 0., 0., 1., .05, KPR, .045, 1., -.12], [*(at + (ff * 2 + rr * 1.4 + np.array([0, 0, .5])) * 9), .42 * (1 - lit), 1e4, 0, -2., -9, 0, 0., 0., 0., 0., 0., 1., .05, KPR, .045, 1., .0]]; lamps += [lantern(m[0] + m[1] * .055 - m[2] * .075, .9 * hope, E_, -1., .12, KPR, only=KPR, wrap=.1), lantern(m[0] + m[1] * .10 - m[2] * .10, 1.25 * hope, E_, -1., .42, KPR, only=KPR, wrap=.05)] if hope > .01 else []; white6 = [[*L6, 1.45 * lit, 1e4, 2, 0., -9, 0, 0., 0., 0., 0., 0., 1., .05, ALL, .10, 1., .0]]
    # what the window lets through onto that wall: its own shape, brightest beside her shadow
    head = out(P[KP.HED:KP.HED + 3], at, yaw, KP.SIZE); e = (SIDE6 - L6[0]) / (head[0] - L6[0]); sh = L6 + (head - L6) * e; ry = once(('rays6', W, H), lambda: burin.rays(cam, 2 * W, 2 * H)[::2, ::2])
    def over(L):
        s = G.O == 0; p = cam.eye + ry[s] * G.Z[::2, ::2][s][:, None]; u = (0. - L6[1]) / (p[:, 1] - L6[1]); X, Zq = L6[0] + (p[:, 0] - L6[0]) * u, L6[2] + (p[:, 2] - L6[2]) * u; q = KW.rrect(1., 1., 1., 1., .1) if False else np.hypot(np.maximum(np.abs(X - WIN6[0]) - WIN6[2] + WIN6[4], 0), np.maximum(np.abs(Zq - WIN6[1]) - WIN6[3] + WIN6[4], 0)) + np.minimum(np.maximum(np.abs(X - WIN6[0]) - WIN6[2] + WIN6[4], np.abs(Zq - WIN6[1]) - WIN6[3] + WIN6[4]), 0) - WIN6[4]
        d = np.hypot(p[:, 1] - sh[1], (p[:, 2] - sh[2] + .35) * .8); L[..., 2][s] *= np.clip(.5 - q / .10, 0, 1) * (.60 + .46 * np.exp(-(d / 1.05) ** 2)); L[..., 0][s] *= 1 - .55 * lit * np.clip(.5 + q / .10, 0, 1)
    R = {**RAMPS, **WR}; R[WALL] = (WALLR[0], WALLR[1], [0, 1, 8, 9, 10]); R[IRON_] = (IRONR[0], IRONR[1], [0, 1, 8, 9]); R[LHOOK] = ([0, 0, 1], [0, 1, 14], [0, 0, 1, 8]); R[LI] = ([0, 0], [0, 0, 1, 14], [0, 0, 1, 8, 9])
    MR, TR, FR, Z = KW.room(w, h, cam.row(), np.array(WIN6), L6, np.array(caps + legs), .62 * lit, .6, .12); q = cut(MR, TR, FR, ROOMR, ROOMN, H); kk = MR >= 0
    # the last three of the search, each busy with something else, go out; later the same three are among those that look at her. Then all: a hard lamp in a small black cross; the longest ray of each points at her
    for (n_, a, da, long), o in zip(SEARCH6, outs):
        x, y, r, _ = LP[n_]; searching(img, x, y, r * .72, a + da * min(t - o, 0.), long, v=1 - sm(o, o + .13, t))
    hx, hy = project(cam, head, w, h); darts(img, LP)
    for x, y, r, v in LP:
        if v > 0: X, Y = x * w / 1920, y * h / 1080; dx, dy = hx - X, hy - Y; D = math.hypot(dx, dy); u = min(.42 * D, .20 * w) * v; q_ = np.array([[X, Y, 1., X + dx / D * u, Y + dy / D * u, 1., r / 1920 / 1.08 * w * .26, .2]]); glim._rule(img, np.full((h, w), 1e9, np.float32), q_, LIN[10], w * cam.mm / 36.)
    warm3(img, cam, m, hope * (1 - .5 * lit), w, h, k, .24, 0, .04, .80)                                                    # her own light on the dark window: she has dared to open her shutter a little
    img[kk] = q[kk]; R[KEEP + KP.BELT] = WR[KEEP + KP.SMOCK]; I2 = ink(G, cam, lamps, caps, .12, 1.3, R, {LG: 1., LI: 0., KEEP + KP.MLIT: 1., KEEP + KP.MCORE: 1.}, shoulder=False, over=over, more=(white6, caps + legs + hc + lc)); img, Z = lay(img, Z, I2, G); return burin.down(img, 2)
