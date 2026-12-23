"""The lamp room: L1, L2, L3 and D8.      film.py bake   hangs the clothes these shots need and compiles

L1 and D8 are one camera on one wall (lroom.py); the crowd is crew.py, the keeper keeper.py, the light and the printing glim.py. The Anarchist is ../window/cast.py."""
import sys, pathlib
HERE = pathlib.Path(__file__).resolve().parent; sys.path[:0] = [str(HERE), str(HERE.parent / 'common')]; sys.path.append(str(HERE.parent / 'window'))
from clock import cue, greet, lung, GREET, FPS, LEN
from tools import sm, mix, two, keys, blink
from lroom import *
import crew as CR, keeper as KP
import hand as HN
from scipy.interpolate import PchipInterpolator
jitdir(HERE.parent / 'window/cast.py', SAGA / 'burin.py', *sorted(R2.glob('*.py')))
import cast, moves
jitdir(HERE.parent / 'common/hand.py', SAGA / 'burin.py', HERE / 'glim.py', __file__)
from hand import hand, hand_phase
@njit(fastmath=True)
def own_sd(x, y, z, P): d, m = hand(x, y, z, P); return d * .92, m
@njit(fastmath=True)
def own_ph(x, y, z, m, P): return hand_phase(x, y, z, 0., 0., 0., m, P)
tracer('own', 'own_sd', 'own_ph', globals())                                                              # a hand of theirs, drawn by us
CREW, KEEP, HANDS, CAST = 10, 20, 50, 100                                                                         # where each lot of materials begins; the room has 0..9
def rgb(x): return np.asarray(x)
RAMP = {**RAMPS, **{CREW + k: v for k, v in CR.RAMPS.items()}, **{KEEP + k: v for k, v in KP.RAMPS.items()}}
for m in cast.RAMPS[0]: RAMP[CAST + m] = (cast.RAMPS[0][m], cast.RAMPS[1][m], cast.RAMPS[2][m])
for m in (cast.HANDRM, cast.HANDLM): RAMP[CAST + m] = cast.HAND['wrap'][:3]
RAMP.update({HANDS + HN.SKIN: cast.HAND['bare'][:3], HANDS + HN.NAIL: ([0, 2, 9, 10], [0, 2, 14, 14], [0, 2, 14, 15]), HANDS + HN.CLOTH: cast.HAND['wrap'][:3], HANDS + HN.CREASE: ([0, 0, 1], [0, 0, 1, 2], [0, 0, 1, 2]), HANDS + HN.TOUCH: cast.HAND['bare'][:3]})
_keep = {}
def once(key, f):
    """what stands still is worked out once for each size"""
    if key not in _keep: _keep[key] = f()
    return _keep[key]
def room(W, H, cam, name, rings=LONE, plate=1., top=TOP): return once((name, W, H), lambda: Layers(W, H).add(trace_set, cam, np.array([rings[0], rings[2], plate, top]), (-4, -1.3, -.2), (4, .02, 3.6), owner=0))
def figure(W, H, cam, at, yaw, pose, look=(0, 0, 0), owner=30, **k):
    """the Anarchist as surface only, to be lit by us"""
    P, mesh = cast.posed(pose, look, **k); a = math.radians(yaw) + math.pi; c, s = math.cos(a), math.sin(a); R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.]]); C = cam.row().copy(); C[:3] = R @ (C[:3] - np.asarray(at, float))
    for q in (3, 6, 9): C[q:q + 3] = R @ C[q:q + 3]
    G = Layers(W, H); P[cast.PXU] = np.linalg.norm(C[:3] - P[cast.HED:cast.HED + 3]) / C[12] / W / cast.SK; P[cast.EO:cast.EO + 2] = .5; P[cast.ELX:cast.ELX + 2] = (-.03, .032)
    M, F, Z, N, S = cast.first(G.w, G.h, C, P, *mesh, 12., .5 / C[12] / G.w); G.M = np.where(M >= 0, M + CAST, -1).astype(np.int16); G.F, G.Z = F, Z; G.N = (N[::2, ::2] @ R).astype(np.float32); G.O[M[::2, ::2] >= 0] = owner
    LK = np.zeros((1, 14)); LK[0, 5] = 1; O = cast.shade(M, Z, N, C, P, *mesh[:3], LK, np.zeros((1, 1, 3)), cast._dome(40), 4, .26); a = np.maximum(O[..., 0], 0.); w = (O[..., 0] >= 0).astype(np.float32); a = cv2.GaussianBlur(a * w, (0, 0), 1.) / np.maximum(cv2.GaussianBlur(w, (0, 0), 1.), 1e-3); G.A = cv2.resize(a, (W, H), interpolation=cv2.INTER_LINEAR).astype(np.float32) * S[::2, ::2]
    G.J = lambda n: R.T @ P[n:n + 3] + np.asarray(at, float); g = G.J; r = lambda a, b, u, v: [*g(a), *g(b), u, v, owner]
    G.caps = [[*(g(cast.PEL) - (0, 0, .5)), *g(cast.CHE), .20, .16, owner], r(cast.SHR, cast.SHL, .07, .07), [*g(cast.HED), *(g(cast.HED) + (0, 0, .02)), .13, .13, owner], r(cast.SHR, cast.ELR, .07, .06), r(cast.ELR, cast.WRR, .06, .045), r(cast.SHL, cast.ELL, .07, .06), r(cast.ELL, cast.WRL, .06, .045)]; return G
def own_hand(G, cam, owner=30, **k): k.setdefault('wrap', 1.); P = HN.pose(**k); c = np.asarray(k['at'], float); G.add(trace_own, cam, P, tuple(c - .26), tuple(c + .26), base=HANDS, owner=owner); return P
def finish(G, cam, lamps, caps, amb, rimk, glow={}, pitch=6.5, blur=.9, over=None, layer=None, shoulder=True, weave=True, ramps={}, rays=()):
    """light it, cut it, print it. layer: somebody already printed (cast.person), laid in by depth. rays: lines for glim.rule"""
    W, H = G.W, G.H; L = np.zeros((H, W, 3), np.float32); shine(G.M, G.Z, G.N, G.A, G.O, cam.row(), W, H, np.array(lamps, float).reshape(-1, 20), np.array(caps, float), amb, rimk, L); k = blur * H / 540
    if k > .3: L = soft(G.M, L, k)
    if over is not None: over(L)
    inks = Inks({**RAMP, **ramps}, {**LIT, CREW + CR.WLG: 1., **{m: max(v, .01) for m, v in glow.items()}}); T, K = tones(G, L, inks, shoulder, weave); 
    def after(im):
        z = G.Z
        if layer is not None: im, z = cast.over(im, G.Z.copy(), layer)
        return rule(im, z, cam, rays)
    return print_(G, T, K, inks, pitch, after=after)
HOOK_ = {LHOOK: ([0, 1, 2, 8], [0, 1, 2, 14, 14], [0, 1, 8, 15])}                                       # their hook, when the keeper's light is on it
def tongue(v): return {KEEP + KP.MLIT: v, KEEP + KP.MCORE: v}                                              # the keeper's shutter lit from inside
def says(t):
    """the hello as the keeper's shutter does it, for a shot on twos: 0 shut and black, .5 half open (one drawing, as each of the three begins), 1 open. It is asked in the middle of the two frames, so that it stays with the sound"""
    q = lambda u: greet(u + 1 / FPS) > .55
    return 0. if not q(t) else 1. if q(t - 2 / FPS) else .5
def chin(t):
    """the small lift of the chin that goes with each of the three: 0..1, t seconds since the hello began"""
    return max(sm(a - .10, a + .06, t) * (1 - sm(b - .02, b + .20, t)) for a, b in GREET)

# ------------------------------------------------------------------ L1: the shift takes its lamps
OUT_ = 2.02
CARRY = [1.17, .33, .08]                                                                                  # a carried lamp: how strong, how far, and how much higher the left hand holds than the right
# kind, when, which lamps (left hand, right hand), where they stand for it, on which side of the still one they go by (+ behind, - in front), how long from hook to gone, how high they carry it
SHIFT = [(CR.ROUND, 'take1', (9,), -1.02, .55, 2.35, 1.30), (CR.TALL, 'take2', (8, 4), -1.34, .55, 2.55, 1.22), (CR.BRIM, 'take3', (5, 0), -1.02, -1.70, 2.30, 1.34), (CR.SHORT, 'take4', (1, 2), -.66, .58, 2.05, 1.40), (CR.BROAD, 'take5', (10, 6), -.42, .58, 1.75, 1.18), (CR.SLIM, 'take6', (11, 7, 3), -.06, .58, 1.30, 1.32)]
STILL = (-.52, -1.12)                                                                                    # where the Anarchist stands
LANE = -1.42                                                                                             # how they pass the counter
def going(n, t):
    """one of the six at second t: the body, and where each lamp they have is. None when they are not in the picture"""
    kind, name, lamps, xs, side, gone, high = SHIFT[n]; q = cue(name); s = CR.SCALE[kind]; t0, t1 = q - 1.25, q + gone
    if not t0 < t < t1 + .15: return None
    ks = [(t0, -2.05, -.95), (q - .38, xs - .16, -.60), (q, xs, -.55), (q + .26, xs + .11, -.58)]
    ks += [(q + .26 + (gone - .26) * .22, xs + .52 if side < 0 else xs + .42, side if side < 0 else -.62)] if n != 5 else []
    ks += [(q + .26 + (gone - .26) * .62, max(.45, xs + .85), LANE), (t1, OUT_, LANE - .10), (t1 + .3, OUT_ + .6, LANE - .12)]; T, X, Y = np.array(ks).T; fx, fy = PchipInterpolator(T, X), PchipInterpolator(T, Y); x, y = float(fx(t)), float(fy(t)); vx, vy = float(fx(t + .04) - fx(t - .04)) / .08, float(fy(t + .04) - fy(t - .04)) / .08; sp = math.hypot(vx, vy)
    turned = sm(q - .45, q - .08, t) * (1 - sm(q + .12, q + .50, t)); yaw = math.atan2(-max(vx, .25), vy) * (1 - turned) + turned * math.radians(-32); ph = (x - .5 * y) / .74 * math.pi; z = .016 * abs(math.sin(ph)) * min(sp, 1.) - .006; at = np.array([x, y, z]); inv = lambda p: into(np.r_[p, np.zeros(9)], at, yaw, s)[:3]; hands = []
    for k, sg in ((0, -1), (1, 1)):                                                                      # their left hand, their right
        rest = np.array([sg * .20, .30 + .05 * math.sin(ph + (0 if k else math.pi)), .84]); carry = np.array([sg * .15, .40, (high - (sg * CARRY[2] if len(lamps) > 1 else 0.)) / s + .012 * math.sin(ph * 2)]); has = len(lamps) > k; p = q + .10 * k
        if not has: hands.append(rest + (0, -.16, .02)); continue
        hook = inv(at_hook(lamps[k]) + (0, -.012, .232)); lift = inv(at_hook(lamps[k]) + (0, -.15, .285)); a = sm(p - .42, p - .02, t); b = sm(p, p + .16, t); c = sm(p + .12, p + .52, t); h = rest * (1 - a) + hook * a; h = h * (1 - b) + lift * b; hands.append(h * (1 - c) + carry * c)
    tw = 5 * math.sin(ph) * min(sp, 1.); up = 16 * turned if at_hook(lamps[0])[2] > 1.6 else -14 * turned if s < .9 else 4 * turned
    P = CR.worker(kind, hl=hands[0], hr=hands[1], el=(-.55, -.7, -.7), er=(.55, -.7, -.7), lean=5 + 3 * min(sp, 1.), twist=tw, look=(14 * (1 - turned) * math.sin(q * 9) - tw * .5, up - 3), tail=(.05 + .03 * math.sin(ph), 3 * t)); held = []
    for i, k in enumerate(lamps):
        if t >= q + (.10 if i == 1 else 0.): g = 22 if (i == 1) else 25; h = out(P[g:g + 3], at, yaw, s); held.append((k, h - (0, 0, .235) + ((.12, -.06, -.02) if i == 2 else (0, 0, 0))))
    return kind, P, at, yaw, s, held
def _keeper(G, cam, at, yaw, light=0., owner=20, **k): P = KP.keeper(**k); G.add(KP.trace_keeper, cam, P, *KP.BOX, at, yaw, KP.SIZE, KEEP, owner); return P, KP.caps_of(P, at, yaw, owner), KP.mouth_of(P, at, yaw)
def on_counter(x, y, yaw, at, right, top=TOP): c, q = math.cos(-yaw), math.sin(-yaw); X, Y = (x - at[0]) / KP.SIZE, (y - at[1]) / KP.SIZE; return dict(at=(X * c - Y * q, X * q + Y * c, (top + .052) / KP.SIZE), f=(0, 1, -.22), n=(.12 if right else -.12, .1, -1), shape=HN.RELAXED)
FIG, KPR = 30, 20                                                                                        # whose surface: the still one's, the keeper's
def far_light(q, power, reach=1.1, **k): return lantern(q, power, E_, -1., reach, **k)                   # what the lamps of the rack still do a long way off
def L1(t, W, H):
    cam = wide(); G = room(W, H, cam, 'wide').copy(); still = once(('still', W, H), lambda: figure(W, H, cam, (*STILL, 0.), -14., 'STAND', owner=FIG)); G.lay(still); lamps = []; caps = list(still.caps); gone = set(); n = 0
    for i in range(6):
        g = going(i, t); q = cue(SHIFT[i][1]); gone |= {k for j, k in enumerate(SHIFT[i][2]) if t >= q + (.10 if j == 1 else 0.)}
        if g is None: continue
        kind, P, at, yaw, s, held = g; G.add(CR.trace_crew, cam, P, *CR.BOX, at, yaw, s, CREW, i + 1); caps += CR.caps_of(P, at, yaw, s, i + 1)
        for k, p in held: put_lamp(G, cam, p, yaw + .5); lamps += [lantern(p, CARRY[0], E_, 0., CARRY[1]), lantern(p, .55, E_, -1., .8, only=FIG, wrap=.2)]
        n += .6 * len(held)
    for k in range(NLAMP):
        if k not in gone: put_lamp(G, cam, at_hook(k), 1.0 + .13 * ((k * 7) % 5)); lamps += [lantern(at_hook(k), .95, E_, 0., .24), lantern(at_hook(k), .50, E_, -1., .7, only=FIG, wrap=.25)]; n += 1
    alone = sm(cue('take6') + .2, cue('last_one') + .5, t); put_hook(G, cam); put_lamp(G, cam, LONE, 1.1, 0., True); lamps += [lantern(LONE, .95 + .40 * alone, F_, 0., .42 + .04 * alone), lantern(LONE, .30, F_, -1., .62, only=0), lantern(LONE, .5 + 1.6 * alone, F_, -1., 1.25, only=FIG, wrap=.22, size=.02)]; yaw = math.radians(126); at = (1.52, -.46, 0.); see = sm(5.9, 6.7, t)
    P, c, m = _keeper(G, cam, at, yaw, look=(-16 + 26 * (1 - see), -6 + 7 * see, 5 * see), handr=on_counter(1.28, -.88, yaw, at, True), handl=on_counter(1.66, -.92, yaw, at, False)); caps += c; lamps.append(lantern(LONE, .8 + .5 * alone, F_, -1., .9, only=KPR, wrap=.15))
    return finish(G, cam, lamps, caps, .050 + .0125 * n, 1.7, tongue(0.), shoulder=False, weave=False)
L1.on = 1

# ------------------------------------------------------------------ L2: one lamp between two people
def lit_by(lamps, eye_boost=1.):
    """the same lamps, for cast.person: its rows, and a gate that is the lantern's hood and the keeper's slats"""
    rows = [burin.light(1, q[:3], q[3] * 1.15, {F_: 15, E_: 14}.get(q[5], 9), q[4]) for q in lamps]
    def gate(k, X, Y, Z):
        q = lamps[k]; dx, dy, dz = X - q[0], Y - q[1], Z - q[2]; D = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9; dx, dy, dz = dx / D, dy / D, dz / D
        if q[8] < .5: up = dx * q[12] + dy * q[13] + dz * q[14]; tn = up / np.maximum(np.sqrt(np.maximum(1 - up * up, 0)), .05); zs = .058 - .132 * q[6]; return np.clip((np.minimum(.064, zs - .034 * tn) - np.maximum(-.064, -.068 - .026 * tn)) / .128, 0, 1)
        fw, up = dx * q[9] + dy * q[10] + dz * q[11], dx * q[12] + dy * q[13] + dz * q[14]; sd = np.sqrt(np.maximum(1 - fw * fw - up * up, 0)); v = up / np.maximum(fw, .02); s_ = lambda a, b, x: (lambda q: q * q * (3 - 2 * q))(np.clip((x - a) / (b - a), 0, 1)); g = s_(1.9, .9, sd / np.maximum(fw, .02) / q[18]) * s_(1.15, .55, np.abs(v + .05) / q[18]); b = np.abs(((v / .23 + 100.25) % 1.) - .5) * 2; return np.where(fw > .02, g * (1 - q[15] * s_(.42, .66, b)), 0.)
    return rows, gate
def palmed(gate, lamp):
    """the hand under the first lamp keeps its light off the sleeve that hangs below that hand (its lit hem looked like a small hook)"""
    def g(k, X, Y, Z): a = gate(k, X, Y, Z); return a if k else a * (1 - np.clip((.23 - np.hypot(X - lamp[0], Y - lamp[1])) / .05, 0, 1) * np.clip((lamp[2] - .125 - Z) / .025, 0, 1))
    return g
def glint(A, points):
    """small lights in the round glasses: (where the light is, register, how strong, how small)"""
    hd = A.joint('head')
    for p, reg, k, near in points:
        if k > .01:
            d = np.asarray(p, float) - hd; d = d / np.linalg.norm(d)
            for j, i, u, v, dx, dy, dz in moves.glass(A): a = (np.clip((dx * d[0] + dy * d[1] + dz * d[2] - near) / (1 - near) * 3, 0, 1) * min(k, 1.))[:, None].astype(np.float32); A.img[j, i] = A.img[j, i] * (1 - a) + burin.LIN[reg] * a
AT_A, YAW_A, AT_K, YAW_K = np.array([.25, -.95, 0.]), -114., np.array([1.25, -.84, 0.]), 139.
LAMP = np.array([(.94, -1.00, 1.150), (.810, -1.02, 1.235), (.722, -1.02, 1.225), (.610, -1.00, 1.170)])  # theirs: in the keeper's hand; held out; pulled a hand's breadth, and stopped; theirs
def under(l): return l + (-.078, .0, -.118)                                                              # the wrist of a hand that has the foot of that lamp in its palm
def take(w): return {**cast.POSES['HOLD'], 'wr': tuple(round(q, 4) for q in moves.local(w, AT_A, YAW_A)), 'poler': (-.75, .35, -.55)}
WRISTS = [np.array([.36, -1.17, .92]), np.array([.56, -1.12, 1.035]), *[under(l) for l in LAMP[1:]]]
TAKES = [take(w) for w in WRISTS]
CUP = HN.shape((9, 1, -6, -15), ((6, 34, 26), (6, 36, 28), (8, 36, 28), (12, 34, 28)), (58, 24, 40, 4, 6))   # palm up, a foot of iron standing in it
def to_face(cam, m, head, far=1.):
    """the rays from that mouth to somebody's face: those that meet them end there, those that miss, and every other one, die away before"""
    o = m[0] + m[1] * .015; D = np.linalg.norm(head - o)
    def reach(d, k):
        q = o + d * D - head; met = abs(q[2] + .12) < .30
        return (D, 2.4) if met and k % 2 == 0 and far >= 1 else (D * far * (.62 if k % 2 else .80), .5)
    return fan(cam, o, head + (0, 0, .01) - o, 10.5, 11, reach, m[2] * .021, 4.2)
def L2(t, W, H):
    t = two(t); c = np.array([.735, -.92, 1.49]); cam = Cam(c + (0, -3.3, .02), c, 36 * 3.3 / 1.64); G = room(W, H, cam, 'pair', plate=0.).copy(); bh, h0, lg = cue('both_hold'), cue('keeper_hello'), cue('lets_go'); say = says(t - h0)
    pull = min(max((t - bh + .42) / .42, 0.), 1.) ** 2 + (-.10 * math.sin((t - bh) / .22 * math.pi) if 0 < t - bh < .22 else 0.); mine = sm(lg + .12, lg + 1.0, t); s = 2 * sm(.75, 2.10, t) + pull + mine; k = pull + mine; i = min(int(k), 1); wrist = lambda q, V: V[min(int(q), len(V) - 2)] + (V[min(int(q), len(V) - 2) + 1] - V[min(int(q), len(V) - 2)]) * (q - min(int(q), len(V) - 2))
    lamp = LAMP[0] + (LAMP[1] - LAMP[0]) * sm(.10, 1.35, t) if k <= 0 else wrist(1 + k, LAMP); last = LAMP[2] if mine > 0 else lamp; w = wrist(s, WRISTS)
    yk = math.radians(YAW_K); tilt = 11 * sm(bh + .25, bh + .85, t) - 6 * sm(lg + .3, lg + 1.1, t); inv = lambda p: into(np.r_[p, np.zeros(9)], AT_K, yk, KP.SIZE)[:3]; way = lambda v: into(np.r_[np.zeros(3), v, np.zeros(6)], (0, 0, 0), yk)[3:6]; free = sm(lg - .04, lg + .30, t); off = sm(lg + .35, lg + 1.1, t)
    hd = HN.on_ring(inv(last + (0, 0, .239) + np.array([.07, .02, -.02]) * off), way((.50, -.86, 0)), way((-.74, -.43, -.50)), right=True); hd['shape'] = HN.blend(HN.RING, HN.RELAXED, free * .9)
    P, caps, m = _keeper(G, cam, AT_K, yk, look=(-12, 9 + 3 * sm(bh + .25, bh + .85, t) + 5 * chin(t - h0), tilt), hd=(0, 0, .008 * chin(t - h0)), open=say, lean=5 + 2 * min(pull, 1.) - 1.5 * mine, handr=hd, handl=dict(at=(-.20, .25, .98), f=(.6, .7, -.4), n=(.5, .2, -1), shape=HN.RELAXED), poler=(.55, -.55, -.8), breath=.3 + .3 * math.sin(t * 1.6)); put_lamp(G, cam, lamp, math.radians(-60), 0., True, 61)
    aim = np.array([.44, -1.0, 1.75]) - m[0]; aim /= np.linalg.norm(aim); u = np.array([0, 0, 1.]) - aim * aim[2]; u /= np.linalg.norm(u); lamps = [lantern(lamp, 2.1, F_, 0., .60, 61)] + ([mouth(m[0], 1.7 * say, aim, u, .85, KPR), lantern(m[0] + m[1] * .05 - m[2] * .06, 1.1 * say, E_, -1., .15, KPR, only=KPR, wrap=.1)] if say > .01 else []); rows, gate = lit_by(lamps[:2] if say == 1 else lamps[:1]); down = sm(h0 + 2.42, h0 + 2.62, t); up = sm(bh + .35, bh + .5, t); eye = (lamp + (0, 0, .05)) * (1 - up) + m[0] * up; eye = eye * (1 - down) + np.array([.62, -1.2, 1.1]) * down
    A = moves.person(cam, W, H, TAKES, s, at=AT_A, yaw=YAW_A, look=(0, 3 * up - 6 * down, 0), open=.62 * blink(t, h0 + 2.44) * blink(t, bh + .36) - .10 * down, eye_at=eye, breath=lung('L2', t), lights=rows, gate=gate, amb=.13, hands=(None, 'wrap'))
    glint(A, [(lamp, 15, 1., .9945), (m[0], 14, float(say == 1), .978), (m[0], 10, float(say == 1), .9935)])
    own_hand(G, cam, at=A.joint('handr'), f=(1, -.10, .10), n=(-.08, 0, 1), shape=CUP, right=True, fore=A.joint('elbowr') - A.joint('handr'), forelen=.13)
    return finish(G, cam, lamps, caps, .12, .9, tongue(float(say > 0)), layer=A, rays=to_face(cam, m, A.joint('head'), say) if say > .01 else ())
L2.on = 2

# ------------------------------------------------------------------ L3: one short, and no more
HELD, HELDYAW = np.array([-.025, -.440, 1.350]), math.radians(-72)                                       # the lamp in their own axes (they face -y, their left is +x), its catch on their right
def pinch(hood):
    """their right hand: thumb on the catch, first finger under it"""
    c = HELD + .100 * np.array([math.sin(HELDYAW), -math.cos(HELDYAW), 0]) + (0, 0, .125 - .132 * hood); return HN.on_sheet(c, (0, 0, 1), (.45, -.89, 0), right=True)
PALM = dict(at=HELD - np.array([-.25, -.95, .08]) * .078 - (0, 0, .118), f=(-.25, -.95, .08), n=(0, .08, 1), shape=CUP, right=False)
HALF = .52
def holds(hood): return {**cast.POSES['CATCH'], 'look': (0, -10, -3), 'wr': tuple(np.round(pinch(hood)['at'], 4)), 'wl': tuple(np.round(PALM['at'], 4)), 'poler': (-.55, .35, -1.), 'polel': (.8, .3, -.5)}
HOLDS = [holds(0.), holds(HALF), holds(1.)]
def L3(t, W, H):
    hd, hw, hs, hu, go, kd = (cue(n) for n in ('hood_down', 'half_word', 'hood_stops', 'hood_up', 'turns_away', 'keeper_dims')); u = min(max((t - kd) / .66, 0.), 1.); dim = (1 - u) ** 1.3; after = sm(kd + .15, kd + .7, t); gone = sm(go + .25, go + .85, t); high = 1.02
    f = t if hd < t < hs + .1 or go + .10 < t < 4.9 else two(t); word = greet(f - hw) if f < hw + .4 else 0.; shut = sm(hd, hd + .25, f) * (1 - sm(hu, hu + .55, f)) * (1 - word); lift = sm(hw - .10, hw + .06, f) * (1 - sm(hs - .02, hs + .20, f)); t = f    # the first short of the hello, with the lift of the chin that goes with it. The second would come at hs + .24
    c = np.array([1.985, -2.45, 1.515]); cam = Cam(c + (0, -1.95, .02), c, 36 * 1.95 / 1.30); G = room(W, H, cam, 'close', top=high).copy(); put_hook(G, cam)
    down = sm(hs + .30, hs + .48, t); turn = sm(go + .05, go + .75, t); head = sm(go, go + .28, t); w = max(t - go - .20, 0.); x = 2.15 * w * w / (w + .30); wait = max(gone, .8 * shut)
    kat = np.array([1.25, -.50, 0.]); yk = math.radians(-166); P, caps, m = _keeper(G, cam, kat, yk, look=(20 * sm(go + .4, go + 1.1, t), 3, 5), lean=7, open=sm(0., .3, dim), handr=on_counter(1.07, -.86, yk, kat, True, high), handl=on_counter(1.45, -.86, yk, kat, False, high)); lit = (.30 + .70 * wait) * dim
    lamps = [lantern((.6, -3.2, 2.3), .42 * (1 - .7 * after), 0, -1., 2.6, only=KPR, wrap=.1), lantern(kat + (-1.0, .30, 2.15), 2.6 * after, 0, -2., 1.6, only=KPR, wrap=-.05), lantern((.25, -1.0, 2.4), .25 + 1.5 * after, 0, -2., 1.6, only=-5, wrap=-.05), lantern(c + (-.63, -1.75, 1.335), .85, 0, -1., 2.4, only=FIG, wrap=.0)]; A = None; rays = ()
    if dim > .003: lamps += [mouth(m[0], .8 * dim, m[1], m[2], .7, KPR), lantern(m[0] + m[1] * .05 - m[2] * .05, (1.4 + .5 * wait) * dim, E_, -1., .17 + .05 * wait, KPR, only=KPR, wrap=.1), lantern(kat + (-.02, -.02, 1.46), .92 * lit, E_, -2., .58, only=0), lantern(kat + (.06, -.50, 1.20), 1.35 * lit, E_, -2., .24, only=0), lantern(kat + (-.10, -.22, 1.54), 2.7 * lit, E_, -2., .40, only=-5, wrap=-.12)]
    if x < 1.45:
        q = lambda y: (lambda e: np.array([[math.cos(e), -math.sin(e), 0], [math.sin(e), math.cos(e), 0], [0, 0, 1.]]))(math.radians(y) + math.pi); R0 = q(-128.); yaw = -128 + 50 * turn; R = q(yaw); piv = np.array([-.09, -.06, 0.]); at = c + (.035, 0, -1.539) - R0 @ (np.array([-.101, -.169, 0.]) - piv) - R @ piv + (x, .22 * x, -.013 * abs(math.sin(x / .74 * math.pi)))
        lamp = at + R @ HELD; put_lamp(G, cam, lamp, HELDYAW + math.radians(yaw) + math.pi, shut, True, 61); L = lantern(lamp, 1.30, F_, shut, .52, 61); lamps.append(L); rows, gate = lit_by([L, lantern(m[0], 2.6 * shut * dim, E_, -1., 1.2), lantern(at + R @ np.array([-.02, -.62, 1.74]), .55 * shut, 0, -1., .40)]); gate = palmed(gate, lamp); s = shut / HALF if shut < HALF else 1 + (shut - HALF) / (1 - HALF)
        A = moves.person(cam, W, H, HOLDS, s, at=at, yaw=yaw, look=(24 * (head - turn), 5 + 5 * lift - 9 * down, 0), open=.64 * blink(t, hs + .32) - .12 * down, gaze=(-.1 * down + .9 * head, .10 - .85 * down + .5 * head), breath=lung('L3', t), lights=rows, gate=gate, amb=.12 + .05 * shut, eyes=2.4, hands=(None, None)); glint(A, [(lamp, 15, 1 - shut, .9935)])
        for h, j, e in ((pinch(shut), 'handr', 'elbowr'), (PALM, 'handl', 'elbowl')): own_hand(G, cam, at=A.joint(j), f=R @ np.array(h['f'], float), n=R @ np.array(h['n'], float), shape=h['shape'], right=h['right'], fore=A.joint(e) - A.joint(j), forelen=.268)
    if dim > .55: o = m[0] + m[1] * .015; who = c + (.10 + .75 * min(x, 1.), 0., -.02); far = (.62 + .38 * wait) * sm(.5, .95, dim); rays = fan(cam, o, who - o, 9 + 8 * gone, 9, lambda d, k: ((1.05 if k % 2 == 0 else .62) * far, .4), m[2] * .021, 3.)
    return finish(G, cam, lamps, caps, .07, .9, tongue(dim), layer=A, ramps=HOOK_, rays=rays)

# ------------------------------------------------------------------ D8: every lamp is home but one
MOUTH = np.array([1.10, -.45])                                                                           # where the keeper's light comes from. The hook is a little more than half way from it to the wall: the shadow is 2.4 times the hook
def shadow_of(p, m): f = m[1] / (m[1] - p[1]); return m + (np.asarray(p) - m) * f                       # where a thing between that light and the wall is drawn on the wall
def to_pool(cam, m, c, r, caps, far=1., n=13):
    """the rays from that mouth to the round pool on the wall about c: they spread to its edges and end on its far side. One that meets the hook ends there, and none is drawn over the hook's shadow"""
    o = m[0] + m[1] * .015; e = cam.eye; wall = lambda x: e + (x - e) * e[1] / (e[1] - x[1]); q = wall(o); v = c - q; D = math.hypot(v[0], v[2]); w = math.atan2(v[2], v[0]); half = math.asin(min(r / D, .99)) * .96; L = []; B = np.array(caps, float); up = m[2] * .021 * (1 if m[2] @ (-math.sin(w), 0, math.cos(w)) > 0 else -1)
    for k in range(n):
        u = 2 * k / (n - 1) - 1; g = half * u; s = D * math.cos(g) + math.sqrt(max(r * r - (D * math.sin(g)) ** 2, 0.)); f = o + up * u; p = np.array([q[0] + s * math.cos(w + g), -.004, q[2] + s * math.sin(w + g)]); a = None; S = np.linspace(0, far, 141)
        for i, x in enumerate(S):
            y = f + (p - f) * x; stop = x > 0 and shaded(*f, *y, B, .001); hid = stop or i == len(S) - 1 or shaded(*o, *wall(y), B, .0125)
            if hid and a is not None: L.append((f + (p - f) * a, y, 4. - 3. * a / far, 4. - 3. * x / far)); a = None
            elif not hid and a is None: a = x
            if stop: break
    return L
def D8(t, W, H):
    t = two(t)
    if t >= cue('cut_black') - 1e-6: return np.full((H, W, 3), np.round(burin.SRGB[0] * 255).astype(np.uint8), np.uint8)
    cam = wide(); a = cue('keeper_asks'); yaw = math.radians(112)
    def full():
        G = room(W, H, cam, 'wide8', BOW).copy()
        for k in range(NLAMP): put_lamp(G, cam, at_hook(k), 1.0 + .13 * ((k * 7) % 5))
        return G
    G = once(('full', W, H), full).copy(); say = says(t - a); lean = sm(1.5, 2.3, t); up = sm(a - .55, a - .1, t); m0 = KP.mouth_of(KP.keeper(look=(0, 2, 0), lean=8), (0, 0, 0), yaw)[0]; at = np.array([MOUTH[0] - m0[0], MOUTH[1] - m0[1], 0.])
    sink = sm(6.55, 7.05, t); nod = chin(t - a); swing = math.radians(5.) * sm(6.9, 7.4, t) * math.sin(2 * math.pi * (t - 6.9) / 1.3); put_hook(G, cam, swing)
    P, caps, m = _keeper(G, cam, at, yaw, look=(14 - 4 * lean, 2 + 7 * lean + 2 * up + 7 * nod - 11 * sink, 9 * lean - 2 * sink), hd=(0, .012 * lean + .004 * sink, .004 * up + .010 * nod - .010 * sink), open=say, lean=8, handr=on_counter(1.12, -.86, yaw, at, True), handl=on_counter(1.48, -.92, yaw, at, False))
    lamps = [lantern(at_hook(k), .86, E_, 0., .235) for k in range(NLAMP)] + [far_light((.75, -1.7, 1.50), .46, 1.5, only=0), far_light((.10, -.35, 1.45), .95, .95, only=KPR, wrap=0.)] + [lantern((.75, -2.6, 1.9), 1.55, 0, -1., 2.2, only=KPR, wrap=.1)]
    rays = ()
    if say > .01: c = shadow_of(PIV * .42 + BOW * .58, m[0]); lamps += [pool(m[0], .50 * say, c, .42, holder=KPR), lantern(m[0] + m[1] * .055 - m[2] * .075, .9 * say, E_, -1., .12, KPR, only=KPR, wrap=.1)]; lamps.append(lantern(BOW + (.16, -.30, .0), 1.5 * say, E_, -2., .5, only=-5, wrap=-.1)); rays = to_pool(cam, m, c, .375, hook_caps(swing), say)
    return finish(G, cam, lamps, caps + hook_caps(swing), .17, 1.3, tongue(float(say > 0)), shoulder=False, rays=rays, ramps=HOOK_)
D8.on = 2
if __name__ == '__main__' and sys.argv[1:2] == ['bake']:
    for p in ['STAND', 'CATCH', *TAKES, *HOLDS]: cast.dressed(p)
    for f, t in ((L1, 3.), (L2, 4.), (L3, 1.), (D8, 1.)): f(t, 320, 180); print(f.__name__, 'ready', flush=True)
